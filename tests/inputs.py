# SPDX-License-Identifier: BSD-3-Clause
"""Inputs that are difficult for the accuracy rule of DGEMM. Used by oracle.py."""
import math
from fractions import Fraction

import reference as R


# ---- nasty inputs: name, rows of A, columns of B -------------------------

def matrix(count, k, make):
    return [[make(i, h) for h in range(k)] for i in range(count)]


def attack(k, size, both):
    """Every small entry of A (and of B) sits just above the middle between
    two multiples of the grid that the plan itself uses, so that all rounding
    errors are 1/2 and add up ('midpoint' of arXiv 2611.19008, aimed)."""
    a = [1.0] + [size] * (k - 1)
    b = [1.0] + [size if both else 2 - 2.0 ** -50] * (k - 1)
    for _ in range(3):
        plan = R.select([R.scan(a)], [R.scan(b)], k, 1)
        if isinstance(plan, str):
            break

        def bad(x, p):
            grid = math.ldexp(1.0, -p)
            y = (math.floor(x / grid) + 0.5) * grid
            return y + math.ulp(y)
        a = [1.0] + [bad(size * (1 + h / k), plan[1][0]) for h in range(1, k)]
        if both:
            b = [1.0] + [bad(size * (1 + h / k), plan[2][0]) for h in range(1, k)]
    return [a], [b]


def wasted(k, gap):
    """The large entries of a row meet the small ones of the column."""
    third = 1 / 3
    a = [third * 2.0 ** (gap if h % 2 else 0) for h in range(k)]
    b = [third * 2.0 ** (0 if h % 2 else gap) for h in range(k)]
    return [a], [b]


def cancelling(count, k, rng):
    """[X X] [Y; -Y + tiny]: the exact result is far below |A||B|."""
    half = max(k // 2, 1)
    a, b = [], []
    for _ in range(count):
        x = [rng.gauss(0, 1) for _ in range(half)]
        y = [rng.gauss(0, 1) for _ in range(half)]
        a.append(x + x)
        b.append(y + [-v * (1 + 2.0 ** -30) for v in y])
    return a, b


def grading_1(n, big, small, rng):
    """Tests 1b and 1c of 'How to grade the accuracy of the BLAS' (from the
    text of arXiv 2609.12307): some entries of the result are sums of zeros.
    1c has large factors in the places that do not meet."""
    a, b = matrix(n, n, lambda *_: rng.gauss(0, 1)), matrix(n, n, lambda *_: rng.gauss(0, 1))
    pairs = list(zip(rng.sample(range(n), n // 2), rng.sample(range(n), n // 2)))
    for i, j in pairs:
        empty = set(rng.sample(range(n), rng.randint(1, n - 1)))
        a[i] = [0.0 if h in empty else x * big for h, x in enumerate(a[i])]
        b[j] = [x * big if h in empty else 0.0 for h, x in enumerate(b[j])]
    for i, j in pairs[:n // 4] if small else []:
        h = rng.randrange(n)
        a[i][h] = b[j][h] = small
    return a, b


def grading_2(kind, n, b, rng):
    """Tests 2a, 2b and 2c of the same: factors 2^e and 2^-e that meet."""
    x = [rng.uniform(1, 2) for _ in range(n)]
    e = [round(-b + 2 * b * h / (n - 1)) for h in range(n)]
    up, down = [math.ldexp(v, s) for v, s in zip(x, e)], [math.ldexp(v, -s) for v, s in zip(x, e)]
    if kind == 'a':
        return [up] * n, [down] * n
    rows, columns, inner = (rng.sample(range(n), n) for _ in range(3))
    sign = [rng.choice((1, -1)) if kind == 'c' else 1 for _ in range(n)]
    return ([[up[(h - i) % n] * sign[h] for h in inner] for i in rows],
            [[down[(h - i) % n] * sign[h] for h in inner] for i in columns])


def nasty(k, rng, count=3):
    nor = lambda *_: rng.gauss(0, 1)
    full = 2 - 2.0 ** -52
    exp = lambda w: lambda *_: math.ldexp(rng.uniform(-1, 1), rng.randint(-w, w))
    yield 'normal', matrix(count, k, nor), matrix(count, k, nor)
    yield 'uniform', matrix(count, k, lambda *_: rng.random()), matrix(count, k, lambda *_: rng.random())
    yield 'all ones', matrix(count, k, lambda *_: 1.0), matrix(count, k, lambda *_: 1.0)
    yield 'all just below 2', matrix(count, k, lambda *_: full), matrix(count, k, lambda *_: full)
    yield 'just below 2, minus', matrix(count, k, lambda *_: full), matrix(count, k, lambda *_: -full)
    yield 'integers', matrix(count, k, lambda *_: float(rng.randint(-999, 999))), matrix(count, k, lambda *_: float(rng.randint(-9, 9)))
    for w in (3, 8, 15, 25):
        yield 'exponents +-%d' % w, matrix(count, k, exp(w)), matrix(count, k, exp(w))
    yield 'permutation', matrix(count, k, lambda i, h: float(h == (7 * i + 3) % k)), matrix(count, k, nor)
    yield 'sparse', matrix(count, k, lambda *_: nor() * (rng.random() < .2)), matrix(count, k, lambda *_: nor() * (rng.random() < .2))
    yield 'zero rows', matrix(count, k, lambda i, h: nor() * (i != 1)), matrix(count, k, lambda i, h: nor() * (i != 0))
    yield 'huge', matrix(count, k, lambda *_: nor() * 2.0 ** 500), matrix(count, k, lambda *_: nor() * 2.0 ** 490)
    yield 'tiny', matrix(count, k, lambda *_: nor() * 2.0 ** -500), matrix(count, k, lambda *_: nor() * 2.0 ** -490)
    yield 'result subnormal', matrix(count, k, lambda *_: nor() * 2.0 ** -520), matrix(count, k, lambda *_: nor() * 2.0 ** (-525 - rng.randint(0, 30)))
    yield 'subnormal entries', matrix(count, k, lambda i, h: nor() * (2.0 ** -1000 if h % 3 else 2.0 ** -1040)), matrix(count, k, lambda *_: nor() * 2.0 ** 900)
    yield 'FP32 values', matrix(count, k, lambda *_: R.f32(nor())), matrix(count, k, lambda *_: R.f32(nor()))
    yield 'graded rows', matrix(count, k, lambda i, h: nor() * 10.0 ** (-9 * i)), matrix(count, k, lambda i, h: nor() * 10.0 ** (-30 * i))
    yield 'outlier', matrix(count, k, lambda i, h: nor() * (2.0 ** 40 if (i, h) == (1, 0) else 1)), matrix(count, k, nor)
    yield 'dust', matrix(count, k, lambda *_: nor() if rng.random() < .5 else 1e-17), matrix(count, k, nor)
    yield ('cancelling', *cancelling(count, k, rng))
    for gap in (10, 30, 60):
        yield ('wasted maxima 2^%d' % gap, *wasted(k, gap))
    wide = lambda big, small: lambda i, h: big if h == i % k else small
    yield 'row 1e300, 1e-300', matrix(count, k, wide(1e300, 1e-300)), matrix(count, k, lambda *_: 1 / 3)
    yield 'row 1, 5e-324', matrix(count, k, wide(1.0, 5e-324)), matrix(count, k, lambda *_: 1 / 3)
    yield 'both 1e300, 1e-300', matrix(count, k, wide(1e300, 1e-300)), matrix(count, k, wide(1e-300, 1e-10))
    yield ('subnormals below 2^-1022', matrix(count, k, wide(2.0 ** -1022, 5e-324)),
           matrix(count, k, wide(2.0 ** 600 * 2.0 ** -53 * 1.37, 2.0 ** 600)))


F = float.fromhex
FIXED = (  # found by the reviewer: they catch counts that are one exponent off
    ([(F('0x1p-50'), 1), (F('0x1p+13'), 1)], [(F('0x1p+22'), 1), (F('0x1.402e8d62e6b9fp+11'), 1)]),
    ([(F('0x1.0000000000001p-14'), 3), (F('0x1p+7'), 2)], [(F('0x1p+72'), 3), (F('0x1.ep+2'), 2)]),
    ([(F('0x1.1118f018e86a5p+14'), 5), (F('0x1p+32'), 2)], [(F('0x1p+72'), 5), (F('0x1p+1'), 2)]),
    ([(F('-0x1p+43'), 1), (F('0x1p-16'), 5)], [(F('0x1.68cea56630364p+27'), 1), (F('-0x1p+35'), 5)]),
)


def theorem1(a, b, plan):
    """|A'B' - alpha beta| <= u |alpha||beta| for one entry, before the last
    rounding. This is sharper than a test of T alone."""
    _, (p,), (q,) = plan
    steps = R.Steps()

    def ints(vec, e):
        return [-n if s else n for s, n in (steps.scaled(R.bits_of(x), e) for x in vec)]
    z = sum(x * y for x, y in zip(ints(a, p), ints(b, q)))
    truth, size = R.exact_product(a, b)
    unit = Fraction(2) ** (p + q - 2148)
    return abs(z - truth * unit) <= Fraction(1, 2 ** 53) * size * unit


def everything(rng):
    """name, rows of A, columns of B"""
    for k in (1, 2, 3, 7, 32, 100):
        for name, a, b in nasty(k, rng):
            yield name, a, b
            yield name + ', turned', b, a
    for x, y in FIXED:
        yield ('fixed', *([[v for v, n in z for _ in range(n)]] for z in (x, y)))
    for k in (2, 5, 20, 100, 400):
        for bits in range(0, 34, 3):
            for both in (False, True):
                yield ('aimed at the plan', *attack(k, 2.0 ** -bits, both))
    # Results n + 1/2, and a little more or less, in units of the smallest subnormal number
    beside = [[((2 * n << 20) + (1 << 19) + e) * 2.0 ** -540] for n in (0, 1, 77, 2 ** 31) for e in (-1, 0, 1)]
    yield 'half way between subnormal numbers', beside, [[2.0 ** -554], [-2.0 ** -554], [3 * 2.0 ** -554]]
    # A times its own transpose: the two sides still need powers of two of their own.
    for a in ([2085470600073377.0], [6620722490304960.0, 5.25, 5419462234849368.0]):
        yield 'its own transpose', [a], [a]
    for _ in range(60):
        a = [math.ldexp(round(rng.uniform(1, 2) * 2 ** rng.choice((0, 2, 4, 10, 30, 52))), rng.randint(-4, 4)) for _ in range(rng.choice((1, 2, 3)))]
        yield 'its own transpose, random', [a], [a]
    small = 5e-324
    for k in (16, 64, 1000):
        yield ('review: subnormal norm', [[2.0 ** -1022] + [small] * (k - 1)], [[1.37 * 2.0 ** 547] + [2.0 ** 600] * (k - 1)])
    third = 1 / 3
    for a, b in (([1e300, small], [1e-10, 1.0]), ([1e200 / 3, 1e-200 / 3], [third, third]), ([1e10, small], [third, third])):
        yield 'review: wide row', [a], [b]
        yield 'review: wide row, turned', [b], [a]
    for name, big, tiny in (('1b', 1.0, 0.0), ('1c, 2^+-20', 2.0 ** 20, 2.0 ** -20), ('1c, 2^+-500', 2.0 ** 500, 2.0 ** -500)):
        yield ('grading test ' + name, *grading_1(24, big, tiny, rng))
    for kind in 'abc':
        for b in (5, 15, 20, 30, 60, 500, 1000):
            yield (f'grading test 2{kind}, b = {b}', *grading_2(kind, 24, b, rng))
    yield 'review: 1e300, 1e-300', [[1e300, 1e-300]], [[1 / 3, 1 / 3]]
    yield 'review: 1e300, 1e-300, turned', [[1 / 3, 1 / 3]], [[1e300, 1e-300]]
    # Rows with the same norm and largest number, but the first one has its large numbers where the column has small ones: the rule puts
    # them into one class, and must judge it by the worst member, wherever that is.
    apart, even = [1.0] * 10 + [third * 2.0 ** -30] * 6, [1.0] * 8 + [0.5] * 8
    column = [third * 2.0 ** -30] * 10 + [1.0] * 6
    for name, rows in (('worst first', [apart, even]), ('worst last', [even, apart]), ('worst inside', [even, apart, even])):
        yield 'same norm, ' + name, rows, [column]
        yield 'same norm, turned, ' + name, [column], rows
    # The same with 4 numbers in one row and 13 in the other: how many there are must also come from the worst member.
    c = 1.2345678901234567
    few, many = [c] * 4 + [0.0] * 9, [c] + [c / 2] * 12
    for e in (5, 11):
        column = [(1 + h / 7) / 3 * 2.0 ** -e if h < 4 else (1 + (h % 5) / 7) / 3 for h in range(13)]
        for name, rows in (('few first', [few, many]), ('few last', [many, few])):
            yield f'same norm, {name}, 2^-{e}', rows, [column]
            yield f'same norm, turned, {name}, 2^-{e}', [column], rows
    ones = [[1.0, 2.0, 3.0], [0.5, 0.0, -1.0]]
    for x in (math.nan, math.inf, -math.inf):
        yield 'not finite', [[1.0, x, 3.0], [0.0, 1.0, 1.0]], ones
        yield 'not finite', ones, [[1.0, 1.0, 1.0], [0.0, 1.0, x]]
        yield 'not finite, and tiny', [[1.0, x, 3.0]], [[2.0 ** -100] * 3]
        yield 'tiny, and not finite', [[2.0 ** -100] * 3], [[1.0, x, 3.0]]
    yield 'only subnormal numbers', [[small, 0.0, 3 * small]], ones
    yield 'zero', [[0.0] * 3, [-0.0] * 3], ones
    yield 'zero, turned', ones, [[0.0] * 3]
    yield 'overflow', [[1e200, 3e199, 0.0]], [[1e200, 1e199, 1e200]]
    yield 'overflow with a wide row', [[1e200, 1.0, 0.0]], [[1e200, 1.0, 1.0]]
    yield 'close to overflow', [[1e154, 1.0, 0.0]], [[1e153, 1.0, 1.0]]
