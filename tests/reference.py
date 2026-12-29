#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Exact model of the arithmetic of DGEMM on the GPU, the oracle of its tests.

Pure Python, no packages. Every step works on integers or on values that are
rounded to FP32 where the shader uses FP32, and asserts that they fit.
No code was taken from other projects.

    python3 reference.py            self test (steps, rule, final results)
    python3 reference.py tables 14  constants of the shaders for s = 14

The checker (exact_product, check) shares nothing with the model but the
unpacking of a double.
"""
import math
import struct
import sys

MODULI = (256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217,
          211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149,
          139, 137, 131, 127)
S_MIN, S_MAX = 4, 28
K_MAX = 66051               # k * 255^2 < 2^32: for unsigned digits as well
ENC_BITS, ENC_LIMBS = 14, 8  # limbs of a scaled entry, |N| < 2^112
CRT_BITS = 12               # digits of P / m_t
COUNTS = 32                 # thresholds of the scan
TAU_MAX = 2.0 ** 110
TOO_LARGE = 900             # 2^900: refused by the rule, and no overflow


# ---- small helpers -------------------------------------------------------

def bits_of(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]


def from_bits(b):
    return struct.unpack('<d', struct.pack('<Q', b))[0]


def f32(x):
    """Round a double to FP32 (nearest, ties to even)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def rint(x):
    return round(x)


def exact24(x):
    """An integer that FP32 holds exactly."""
    assert abs(x) < 1 << 24, x
    return x


def smod(x, m):
    """Signed residue; for m = 256 in [-128, 127]."""
    r = x % m
    return r - m if r > (m - 1) // 2 else r


def digits(x, width, count):
    out = [(x >> (width * i)) & ((1 << width) - 1) for i in range(count)]
    assert sum(d << (width * i) for i, d in enumerate(out)) == x
    return out


class Tables:
    """Constants of the shaders for s planes."""

    def __init__(self, s):
        self.s = s
        self.m = MODULI[:s]
        self.P = math.prod(self.m)
        self.crt_limbs = -(-self.P.bit_length() // CRT_BITS)
        self.inv = [f32(1.0 / m) for m in self.m]
        self.enc = [[smod(1 << (ENC_BITS * i), m) for i in range(ENC_LIMBS)]
                    for m in self.m]
        w = [pow(self.P // m, -1, m) for m in self.m]
        self.y_hi = [smod((x << 16), m) for x, m in zip(w, self.m)]
        self.y_lo = [smod(x, m) for x, m in zip(w, self.m)]
        self.dig = [digits(self.P // m, CRT_BITS, self.crt_limbs)
                    for m in self.m]
        self.dig_p = digits(self.P, CRT_BITS, self.crt_limbs)
        self.z_max = float(self.P) * 0.5 * (1 - 2.0 ** -12)


# ---- step 1: scan of a row of A or a column of B -------------------------

def unpack(b):
    """bits -> sign, exponent field, significand M; |a| = M 2^(max(E,1)-1075)"""
    e = (b >> 52) & 0x7ff
    m = b & ((1 << 52) - 1)
    return b >> 63, e, m | (1 << 52) if e else m


def scan_upper(e, m, e_max):
    """FP32 value >= |a| / 2^(e_max-1023), made from the high word only."""
    if e_max - e > 60:
        return 2.0 ** -60
    word = ((127 + e - e_max) << 23) + ((((m >> 32) & 0xfffff) + 1) << 3)
    return struct.unpack('<f', struct.pack('<I', word))[0]


def scan(vec):
    """Statistics of one row or column. None: only zeros. 'cpu': not for us."""
    parts = [unpack(bits_of(x)) for x in vec]
    e_max = max(e for _, e, _ in parts)
    if all(m == 0 for _, _, m in parts):
        return None
    if e_max == 0x7ff or e_max == 0:
        return 'cpu'
    st = dict(e=e_max, n1=0.0, n2=0.0, nz=0, low=2000, lsb=2000,
              cnt=[0] * COUNTS)
    for _, e, m in parts:
        if m == 0:
            continue
        v = scan_upper(e, m, e_max)
        st['n1'] = f32(st['n1'] + v)
        st['n2'] = f32(st['n2'] + f32(v * v))
        st['nz'] += 1
        st['low'] = min(st['low'], e - 1023 if e else -1074)
        st['lsb'] = min(st['lsb'], max(e, 1) - 1075 + (m & -m).bit_length() - 1)
        for t in range(COUNTS):
            st['cnt'][t] += e >= e_max - t and e > 0
    grow = 1 + (len(vec) + 3) * 2.0 ** -23
    st['n1'] *= grow
    st['n2'] = math.sqrt(st['n2'] * grow) * (1 + 2.0 ** -40)
    return st


# ---- step 2: the rule ----------------------------------------------------

def floor_log2(x):
    return math.frexp(x)[1] - 1


def scale_side(rows, k, tau, half):
    """Exponents of all rows for the norm limit tau, and the tables N, D."""
    room = (tau - half) * (1 - 2.0 ** -40)
    if room <= 0 or tau > TAU_MAX:
        return None
    g = [floor_log2(room / r['n2']) for r in rows]
    p = [gi - (r['e'] - 1023) for gi, r in zip(g, rows)]
    low = min(pi + r['low'] for pi, r in zip(p, rows))
    levels = list(range(max(g), min(g) - 41, -1))
    if low < levels[-1]:
        levels.append(low)
    num, dust = [], []
    for lv in levels:
        c = [r['nz'] if lv <= pi + r['low'] else
             0 if lv > gi else r['cnt'][min(gi - lv, COUNTS - 1)]
             for gi, pi, r in zip(g, p, rows)]
        num.append(min(c))
        dust.append(max(r['nz'] - ci for ci, r in zip(c, rows)))
    return dict(p=p, levels=levels, num=num, dust=dust, tau=tau,
                nz=max(r['nz'] for r in rows),
                n1=max(math.ldexp(r['n1'], gi) for gi, r in zip(g, rows)),
                exact=all(pi + r['lsb'] >= 0 for pi, r in zip(p, rows)))


def lower_bound(a, b, k):
    """W <= (|alpha| |beta|)_ij for every nonzero row i and column j."""
    def steps(x):
        v = [math.ldexp(1.0, lv) for lv in x['levels']] + [0.0]
        return [v[i] - v[i + 1] for i in range(len(v) - 1)]
    da, db = steps(a), steps(b)
    return sum(da[u] * db[v] * max(0, nu + nv - k)
               for u, nu in enumerate(a['num'])
               for v, nv in enumerate(b['num']))


def cuts(x):
    """(relative error above the cut, number of entries below it)"""
    if x['exact']:
        return [(0.0, 0)]
    rel = [0.0 if lv >= 52 else math.ldexp(1.0, min(-lv - 1, TOO_LARGE))
           for lv in x['levels']]
    return [(0.0, x['nz'])] + list(zip(rel, x['dust']))


def certify(a, b, k, factor):
    """True only if |A'B' - alpha beta| <= factor 2^-53 (|alpha||beta|)_ij."""
    budget = factor * 2.0 ** -53 * (1 - 2.0 ** -30)
    w = lower_bound(a, b, k) * (1 - 2.0 ** -30)

    def part(d, other):
        return 0.0 if d == 0 else min(math.sqrt(d) * other['tau'], other['n1'])
    for ra, da in cuts(a):
        for rb, db in cuts(b):
            rho = budget - (ra + rb + ra * rb)
            lhs = 0.5 * (part(da, b) + part(db, a)) + 0.25 * min(da + db, k)
            if rho >= 0 and lhs * (1 + 2.0 ** -30) <= rho * w:
                return True
    return False


def splits(rows, cols, k, z_max):
    """Pairs of norm limits: balanced, A exact, B exact."""
    half = 0.5 * math.sqrt(k)
    root = math.sqrt(z_max) * (1 - 2.0 ** -40)
    yield (root, half), (root, half)
    for side in (0, 1):
        need = max(math.ldexp(r['n2'], min(r['e'] - 1023 - r['lsb'], TOO_LARGE))
                   for r in (cols if side else rows)) * (1 + 2.0 ** -30)
        if need < z_max:
            rest = (min(z_max / need * (1 - 2.0 ** -40), TAU_MAX), half)
            yield (rest, (need, 0.0)) if side else ((need, 0.0), rest)


def try_planes(rows, cols, k, s, factor, symmetric):
    pairs = list(splits(rows, cols, k, Tables(s).z_max))
    for (ta, ha), (tb, hb) in pairs[:1] if symmetric else pairs:
        a, b = scale_side(rows, k, ta, ha), scale_side(cols, k, tb, hb)
        if a is None or b is None:
            continue
        if (ha == 0 and not a['exact']) or (hb == 0 and not b['exact']):
            continue
        if certify(a, b, k, factor):
            return s, a['p'], b['p']
    return None


def select(rows, cols, k, factor, symmetric=False):
    """(s, p, q) or a string that says why the CPU does the product.

    symmetric (SYRK, cols = rows): only the balanced split, so that p = q. The
    other two give p != q, and one set of residues would be wrong.
    """
    if 'cpu' in rows or 'cpu' in cols:
        return 'nan, inf or subnormal maximum'
    if k > K_MAX:
        return 'k too large for one block'
    ra, cb = [r for r in rows if r], [c for c in cols if c]
    if not ra or not cb:
        return 0, [0] * len(rows), [0] * len(cols)
    top = max(math.log2(r['n2']) + r['e'] - 1023 for r in ra) \
        + max(math.log2(c['n2']) + c['e'] - 1023 for c in cb)
    if top > 1021:
        return 'overflow possible'
    for s in range(S_MIN, S_MAX + 1):
        hit = try_planes(ra, cb, k, s, factor, symmetric)
        if hit:
            pi, qi = iter(hit[1]), iter(hit[2])
            return (s, [next(pi) if r else 0 for r in rows],
                    [next(qi) if c else 0 for c in cols])
    return 'too many planes'


def choose(rows, cols, k, s_pay=S_MAX):
    """The library's order: c = 1, then c = 16, each with at most s_pay planes
    (more do not pay for this shape). Returns (c, plan) or (None, reason)."""
    for c in (1, 16):
        plan = select(rows, cols, k, c)
        if not isinstance(plan, str) and plan[0] <= s_pay:
            return c, plan
    return None, plan if isinstance(plan, str) else 'too many planes'


# ---- steps 3 to 6: what the shaders do -----------------------------------

class Steps:
    """The shader steps. The mutation test replaces one of them at a time."""

    def scaled(self, bits, p):
        """Magnitude N of the entry scaled by 2^p, rounded to nearest."""
        sign, e, m = unpack(bits)
        shift = max(e, 1) - 1075 + p
        if shift >= 0:
            n = m << shift if m else 0
        elif shift <= -54:
            n = 0
        else:
            n = (m + (1 << (-shift - 1))) >> -shift
        assert n < 1 << (ENC_BITS * ENC_LIMBS)
        return sign, n

    def residue(self, sign, n, t, tab):
        """INT8 residue of (-1)^sign n for plane t."""
        m = tab.m[t]
        if m == 256:
            low = (-n if sign else n) & 0xff
            return low - 256 if low > 127 else low
        limb = digits(n, ENC_BITS, ENC_LIMBS)
        acc = 0
        for x, w in zip(limb, tab.enc[t]):
            acc = exact24(acc + x * w)
        r = self.reduce(acc, t, tab)
        return -r if sign else r

    def reduce(self, acc, t, tab):
        """acc -> representative of acc mod m_t with |r| <= 127, in FP32."""
        q = rint(f32(acc * tab.inv[t]))
        r = acc - q * tab.m[t]
        assert abs(r) <= 127
        return r

    def dot(self, x, y):
        total = sum(u * v for u, v in zip(x, y))
        assert -2 ** 31 <= total < 2 ** 31
        return total

    def weigh(self, z, t, tab):
        """y_t = Z w_t mod m_t from the INT32 sum."""
        if tab.m[t] == 256:
            return smod((z & 0xff) * tab.y_lo[t], 256)
        acc = exact24((z >> 16) * tab.y_hi[t] + (z & 0xffff) * tab.y_lo[t])
        return self.reduce(acc, t, tab)

    def quotient(self, y, tab):
        f = 0.0
        for v, inv in zip(y, tab.inv):
            f = f32(f + v * inv)
        return rint(f)

    def lift(self, y, tab):
        """The integer Z as (sign, magnitude), |Z| < P/2."""
        q = self.quotient(y, tab)
        carry, out = 0, []
        for i in range(tab.crt_limbs):
            c = -q * tab.dig_p[i]
            for v, d in zip(y, tab.dig):
                c = exact24(c + v * d[i])
            c += carry
            assert -2 ** 31 <= c < 2 ** 31
            top = i == tab.crt_limbs - 1
            out.append(c if top else c & ((1 << CRT_BITS) - 1))
            carry = c >> CRT_BITS
        z = sum(d << (CRT_BITS * i) for i, d in enumerate(out))
        return int(z < 0), abs(z)

    def pack(self, sign, mag, w):
        """The double nearest to (-1)^sign mag 2^-w, ties to even."""
        if mag == 0:
            return 0
        drop = max(mag.bit_length() - 53, w - 1074)
        if drop <= 0:
            keep = mag << -drop
        elif drop > mag.bit_length() + 1:
            keep = 0
        else:
            keep, rest = mag >> drop, mag & ((1 << drop) - 1)
            half = 1 << (drop - 1)
            keep += rest > half or (rest == half and keep & 1)
        out = ((drop - w + 1074) << 52) + keep
        assert 0 <= out < 0x7ff << 52
        return (sign << 63) | out


def product(a, b, factor=1, steps=None, plan=None):
    """T = A B as the GPU makes it. a: rows, b: columns, both lists of floats.
    factor: how much more error than the default is allowed; None means k times.

    Returns (plan, T as list of rows) or (reason, None).
    """
    steps = steps or Steps()
    k = len(a[0])
    if plan is None:
        plan = select([scan(r) for r in a], [scan(c) for c in b], k,
                      k if factor is None else factor)
    if isinstance(plan, str):
        return plan, None
    s, p, q = plan
    if s == 0:
        return plan, [[0.0] * len(b) for _ in a]
    tab = Tables(s)

    def planes(vec, e):
        n = [steps.scaled(bits_of(x), e) for x in vec]
        return [[steps.residue(sg, v, t, tab) for sg, v in n] for t in range(s)]
    ra = [planes(r, e) for r, e in zip(a, p)]
    rb = [planes(c, e) for c, e in zip(b, q)]
    out = []
    for x, pi in zip(ra, p):
        row = []
        for y, qj in zip(rb, q):
            w = [steps.weigh(steps.dot(x[t], y[t]), t, tab) for t in range(s)]
            row.append(from_bits(steps.pack(*steps.lift(w, tab), pi + qj)))
        out.append(row)
    return plan, out


# ---- the checker ---------------------------------------------------------

def to_int(x):
    """x 2^1074 as an integer."""
    n, d = x.as_integer_ratio()
    return n * ((1 << 1074) // d)


def exact_product(row, col):
    """((AB)_ij, (|A||B|)_ij), both times 2^2148."""
    xs, ys = [to_int(x) for x in row], [to_int(y) for y in col]
    terms = [x * y for x, y in zip(xs, ys)]
    return sum(terms), sum(abs(t) for t in terms)


def nearest(n):
    """The double nearest to n 2^-2148, ties to even."""
    mag = abs(n)
    drop = max(mag.bit_length() - 53, 1074)
    keep, rest = mag >> drop, mag & ((1 << drop) - 1)
    keep += 2 * rest > 1 << drop or (2 * rest == 1 << drop and keep & 1)
    value = math.ldexp(keep, drop - 2148)
    return -value if n < 0 else value


def check(row, col, got, factor=1):
    """Compare one entry with the truth.

    Returns (ok, error in units of 2^-53 (|A||B|)_ij, correctly rounded).
    ok: |error| <= (factor + 1) 2^-53 (|A||B|)_ij; for factor None k + 4
    instead of factor + 1 (Mark 1); 2^-1075 more for underflow.
    """
    truth, size = exact_product(row, col)
    limit = (len(row) + 4) if factor is None else factor + 1 + 2.0 ** -20
    if not math.isfinite(got):
        return False, math.inf, False
    err = abs((to_int(got) << 1074) - truth)
    num, den = limit.as_integer_ratio()
    ok = (err - (1 << 1073)) * den << 53 <= num * size or err == 0
    unit = float((err << 53) // size) if size and err << 53 < size << 1000 \
        else (0.0 if err == 0 else math.inf)
    if size and unit < 1e6:
        unit = ((err << 73) // size) / 2.0 ** 20
    return ok, unit, got == nearest(truth)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'tables':
        t = Tables(int(sys.argv[2]))
        for name in ('s', 'm', 'crt_limbs', 'inv', 'enc', 'y_hi', 'y_lo',
                     'dig', 'dig_p'):
            print(name, '=', getattr(t, name))
    else:
        import selftest
        sys.exit(selftest.main())
