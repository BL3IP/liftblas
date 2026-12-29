#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Prints shaders/planes.glsl: the constants of the exact FP64 product, for each number of planes that the library uses.

python3 tools/planes.py > shaders/planes.glsl

M is the product of the first PLANES moduli. An integer X with |X| < M/2 follows from its residues: with digit t = X * (M/m_t)^-1 mod m_t,
X = sum of digit t * M/m_t - q * M, where q is the sum of digit t / m_t, rounded."""
from math import ceil, gcd, log2, prod

MODULI = [256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137]
USED = list(range(4, 21)) + [22, 24, 26, 28]
assert all(gcd(a, b) == 1 for i, a in enumerate(MODULI) for b in MODULI[:i])


def rows(name, table):
    body = ",\n\t".join("uint[](" + ", ".join(f"{v}u" for v in r) + ")" for r in table)
    return f"const uint {name}[{len(table)}][{len(table[0])}] = uint[][](\n\t{body});"


def constants(s):
    m = MODULI[:s]
    big = prod(m)
    bits = 20 if s <= 18 else 19
    limbs = ceil((log2(big) + 1) / bits)
    mask = (1 << bits) - 1
    # the sums of the last step stay below 2^32, with the carry from the limb below
    assert (sum(m) - s + s) * mask + (1 << (32 - bits)) < 1 << 32

    def cut(v):
        return [v >> (bits * i) & mask for i in range(limbs)]
    factor = [pow(big // p, -1, p) for p in m]
    # a scaled entry is cut into parts of 16 bits. B takes the factor of the remainder theorem along, it costs nothing there.
    of_a = [[pow(2, 16 * i, p) for i in range(7)] for p in m]
    of_b = [[pow(2, 16 * i, p) * f % p for i in range(7)] for p, f in zip(m, factor)]
    share = ", ".join(f"{1 / p:.9g}" for p in m)
    # The quotient is right however FP32 rounds: a whole step of FP32 for each sum, and two for each product, stay below the 2^-13 that the
    # accuracy rule keeps free on both sides.
    assert s * 2.0 ** (int(log2(s + 1)) - 23) + s * 2.0**-22 < 2.0**-13
    return "\n".join([
        f"const uint LIMB_BITS = {bits}, LIMBS = {limbs}; /* M has {log2(big):.2f} bits */",
        rows("PLANE", [[p, 2**32 // p] for p in m]), rows("WEIGHT_A", of_a), rows("WEIGHT_B", of_b),
        rows("PART", [cut(big // p) for p in m]),
        f"const uint MINUS_M[{limbs}] = uint[](" + ", ".join(f"{v}u" for v in cut((1 << bits * limbs) - big)) + ");",
        f"const float SHARE[{s}] = float[]({share});"])


print("/* SPDX-License-Identifier: BSD-3-Clause */\n/* Made by tools/planes.py, don't change it here.\n"
      " * PLANE: modulus m and floor(2^32 / m). WEIGHT: 2^(16 i) mod m, for B times (M/m)^-1. PART: M/m in limbs. MINUS_M: 2^(LIMBS * LIMB_BITS) - M.\n"
      " * SHARE: 1/m. */")
for i, s in enumerate(USED):
    print(f"#{'el' if i else ''}if PLANES == {s}\n{constants(s)}")
print('#else\n#error "no constants for this number of planes"\n#endif')
