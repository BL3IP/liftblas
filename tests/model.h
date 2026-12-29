/* SPDX-License-Identifier: BSD-3-Clause */
/* One entry of the product as DGEMM on the GPU has to make it, with whole numbers of 320 bits: the scaled operands are rounded to
 * integers, halves away from zero, their product is exact, and it is rounded once, to nearest even. */
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef unsigned __int128 u128;
struct big { uint64_t w[5]; };

static u128 model_integer(double x, int scale)
{
	uint64_t bits;
	memcpy(&bits, &x, 8);
	const int field = bits >> 52 & 0x7ff, shift = (field ? field : 1) - 1075 + scale;
	const u128 digits = (bits & 0xfffffffffffff) | (field ? 1ull << 52 : 0);
	return shift >= 0 ? digits << shift : shift < -60 ? 0 : (digits + ((u128)1 << (-shift - 1))) >> -shift;
}

static void big_add(struct big *s, u128 v, int word)
{
	u128 carry = v;
	for (int i = word; i < 5; i++) {
		carry += s->w[i];
		s->w[i] = (uint64_t)carry;
		carry >>= 64;
	}
}

static double model_entry(const double *a, size_t step_a, const double *b, size_t step_b, size_t depth, int scale_a, int scale_b)
{
	struct big sum[2] = {{{0}}, {{0}}}; /* of the positive and of the negative products */
	for (size_t p = 0; p < depth; p++) {
		const u128 x = model_integer(a[p * step_a], scale_a), y = model_integer(b[p * step_b], scale_b);
		struct big *s = &sum[signbit(a[p * step_a]) != signbit(b[p * step_b])];
		const uint64_t x0 = (uint64_t)x, x1 = (uint64_t)(x >> 64), y0 = (uint64_t)y, y1 = (uint64_t)(y >> 64);
		big_add(s, (u128)x0 * y0, 0);
		big_add(s, (u128)x0 * y1, 1);
		big_add(s, (u128)x1 * y0, 1);
		big_add(s, (u128)x1 * y1, 2);
	}
	int negative = 0;
	for (int i = 4; i >= 0 && !negative; i--) {
		if (sum[0].w[i] > sum[1].w[i])
			break;
		negative = sum[0].w[i] < sum[1].w[i];
	}
	struct big z;
	uint64_t borrow = 0;
	int top = -1;
	for (int i = 0; i < 5; i++) {
		const u128 v = (u128)sum[negative].w[i] - sum[!negative].w[i] - borrow;
		z.w[i] = (uint64_t)v;
		borrow = v >> 64 ? 1 : 0;
		if (z.w[i])
			top = 64 * i + 63 - __builtin_clzll(z.w[i]);
	}
	if (top < 0)
		return 0;
	const int power = scale_a + scale_b, normal = top - 52, tiny = power - 1074, drop = normal > tiny ? normal : tiny;
	uint64_t keep = 0;
	int rest = 0, half = 0;
	for (int i = top; i >= 0; i--) {
		const int bit = z.w[i / 64] >> (i % 64) & 1;
		if (i >= drop)
			keep = keep << 1 | (uint64_t)bit;
		else if (i == drop - 1)
			half = bit;
		else
			rest |= bit;
	}
	keep += half && (rest || (keep & 1));
	return ldexp(negative ? -(double)keep : (double)keep, (drop < 0 ? 0 : drop) - power);
}
