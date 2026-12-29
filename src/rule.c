/* SPDX-License-Identifier: BSD-3-Clause */
/* The accuracy rule of DGEMM: from the facts about all rows of A and columns of B to a power of two for each of them and the number of
 * planes. It promises for every entry, whatever the data:
 *
 *     |T - A B| <= (2 + tiny) 2^-53 |A| |B|, and 2^-1075 more if T is subnormal
 *
 * or it refuses. How: A' = round(2^p A) and B' = round(2^q B) are integers, and the planes give their product without error. By the
 * inequality of Cauchy and Schwarz it stays below M / 2 if the norms of the scaled lines do. What is lost by the rounding is bounded in
 * two parts (largest_error): numbers above a cut lose a small share of themselves, numbers below it at most 1/2. The second part must be
 * small against |A'| |B'|, for which the counts of large numbers in each line give a lower bound (least_size).
 *
 * The norms of the facts are upper bounds and are used only as such. All sums here have terms >= 0, so their rounding errors are far
 * below the factors SAFE. */
#include "liftblas.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef __FAST_MATH__
#error "The proof needs infinities and the order of operations as written: no -ffast-math for this file."
#endif

const uint16_t moduli[MOST_PLANES] = {256, 253, 251, 249, 247, 241, 239, 235, 233, 229, 227, 223, 217, 211,
                                      199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137};

enum { COUNTS = 32, LEAST_PLANES = 4, FIRST_TRY = 14, MOST_LEVELS = 64, LEVELS_BELOW = 40, STEPS = 64 /* classes for each power of two */, MOST_CLASSES = 10 * STEPS };
static const double SAFE = 1 - 0x1p-30, NORM_SAFE = 1 - 0x1p-40, MOST_NORM = 0x1p110; /* a scaled number has at most 112 bits */

/* Lines whose norm is the same after rounding it up a little. They get the same scale relative to their largest number, so the worst
 * member of each kind stands for all. Exponents are relative to the largest number of the line. */
struct class {
	uint32_t members;
	int low, last;           /* exponent of the smallest number, and of the last digit of all */
	uint32_t least, most;    /* numbers that are not 0 */
	double sum;              /* 1-norm */
	uint32_t at_least[COUNTS], dust[COUNTS]; /* numbers above and below each power of two */
};
struct side { struct class *classes; int first, end; size_t lines; double top; }; /* classes that have members lie in first ... end - 1 */

static double norm_of(int class) { return exp2((double)class / STEPS) * (1 + 0x1p-40); }

static int class_of(const struct facts *f, double grow)
{
	const double norm = sqrt(f->n2 * grow) * (1 + 0x1p-40);
	return (int)ceil(STEPS * log2(norm) + 0x1p-20);
}

static uint32_t smaller(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t larger(uint32_t a, uint32_t b) { return a > b ? a : b; }

static void join_class(struct class *c, const struct facts *f, double grow)
{
	const int most = (int)larger(f->most, 1), low = (f->least ? (int)f->least : -51) - most, last = (int)f->lowest - 52 - most;
	if (!c->members++) {
		*c = (struct class){.members = 1, .low = low, .last = last, .least = f->nonzero};
		memset(c->at_least, 0xff, sizeof(c->at_least));
	}
	c->low = low < c->low ? low : c->low;
	c->last = last < c->last ? last : c->last;
	c->least = smaller(c->least, f->nonzero);
	c->most = larger(c->most, f->nonzero);
	c->sum = fmax(c->sum, f->n1 * grow);
	for (int t = 0; t < COUNTS; t++) {
		c->at_least[t] = smaller(c->at_least[t], f->at_least[t]);
		c->dust[t] = larger(c->dust[t], f->nonzero - f->at_least[t]);
	}
}

/* false: the CPU must do the product, because of NaN, infinity, or a line of subnormal numbers only */
static bool sort_lines(struct side *s, const struct facts *f, size_t lines, size_t depth)
{
	const double grow = 1 + (double)(depth + 4) * 0x1p-22; /* the sums of the scan were rounded in FP32 */
	*s = (struct side){.classes = s->classes, .first = MOST_CLASSES, .lines = lines, .top = -INFINITY};
	for (size_t i = 0; i < lines; i++) {
		if (f[i].most == 0x7ff || (f[i].most == 0 && f[i].nonzero))
			return false;
		if (!f[i].nonzero)
			continue;
		const int c = class_of(&f[i], grow);
		if (c < 0 || c >= MOST_CLASSES)
			return false;
		join_class(&s->classes[c], &f[i], grow);
		s->first = c < s->first ? c : s->first;
		s->end = c >= s->end ? c + 1 : s->end;
		s->top = fmax(s->top, (double)c / STEPS + (int)f[i].most - 1023);
	}
	return true;
}

/* One operand after scaling, with norms below limit. For each level: how many numbers of a line are at least 2^level, at the least, and
 * how many are smaller but not 0, at the most. */
struct scaled {
	double limit, half;      /* half: 1/2 sqrt(k), what rounding can add to a norm, or 0 if nothing is rounded */
	double sum, most;        /* largest 1-norm, most numbers of a line that are not 0 */
	bool exact;
	int levels, level[MOST_LEVELS];
	double above[MOST_LEVELS], below[MOST_LEVELS];
};

/* Exponent of the largest number of a line in this class after scaling */
static int height(const struct scaled *x, int class)
{
	int e;
	frexp((x->limit - x->half) * NORM_SAFE / norm_of(class), &e);
	return e - 1;
}

static bool scale(struct scaled *x, const struct side *s, double limit, double half)
{
	int high = -10000, least_high = 10000, low = 10000;
	*x = (struct scaled){.limit = limit, .half = half, .exact = true};
	if (!(limit - half > 0) || limit > MOST_NORM)
		return false;
	for (int c = s->first; c < s->end; c++) {
		const struct class *k = &s->classes[c];
		if (!k->members)
			continue;
		const int h = height(x, c);
		high = h > high ? h : high;
		least_high = h < least_high ? h : least_high;
		low = h + k->low < low ? h + k->low : low;
		x->exact = x->exact && h + k->last >= 0;
		x->sum = fmax(x->sum, ldexp(k->sum, h));
		x->most = fmax(x->most, k->most);
	}
	if (high - least_high + LEVELS_BELOW + 2 > MOST_LEVELS || (half == 0 && !x->exact))
		return false;
	for (int l = high; l >= least_high - LEVELS_BELOW; l--)
		x->level[x->levels++] = l;
	if (low < x->level[x->levels - 1])
		x->level[x->levels++] = low;
	for (int i = 0; i < x->levels; i++)
		x->above[i] = INFINITY;
	for (int c = s->first; c < s->end; c++) {
		const struct class *k = &s->classes[c];
		const int h = k->members ? height(x, c) : 0;
		for (int i = 0; k->members && i < x->levels; i++) {
			const int l = x->level[i], t = h - l < COUNTS ? h - l : COUNTS - 1;
			const bool all = l <= h + k->low;
			x->above[i] = fmin(x->above[i], all ? k->least : l > h ? 0 : k->at_least[t]);
			x->below[i] = fmax(x->below[i], all ? 0 : l > h ? k->most : k->dust[t]);
		}
	}
	return true;
}

/* 2^level - 2^(next level): a number is not smaller than the sum of these over all levels that it reaches */
static double step(const struct scaled *x, int i)
{
	return ldexp(1, x->level[i]) - (i + 1 < x->levels ? ldexp(1, x->level[i + 1]) : 0);
}

/* Not larger than any entry of |A'| |B'|: of k places, at least above_a + above_b - k have large numbers on both sides. */
static double least_size(const struct scaled *a, const struct scaled *b, double depth)
{
	double sum = 0;
	for (int i = 0; i < a->levels; i++) {
		double inner = 0;
		for (int j = 0; j < b->levels; j++)
			inner += step(b, j) * fmax(0, a->above[i] + b->above[j] - depth);
		sum += step(a, i) * inner;
	}
	return sum * SAFE;
}

/* Cut number i: 0 means that every number is below it. */
static double share_lost(const struct scaled *x, int i)
{
	return i == 0 || x->level[i - 1] >= 52 || x->exact ? 0 : ldexp(0.5, -x->level[i - 1]); /* infinite for tiny levels: refused */
}
static double below_cut(const struct scaled *x, int i) { return x->exact ? 0 : i == 0 ? x->most : x->below[i - 1]; }

/* The sum of at most count numbers of a line of the other operand */
static double partners(double count, const struct scaled *other)
{
	return count == 0 ? 0 : fmin(sqrt(count) * other->limit, other->sum);
}

static bool accurate(const struct scaled *a, const struct scaled *b, double depth)
{
	const double allowed = 0x1p-53 * SAFE, size = least_size(a, b, depth);
	for (int i = 0; i <= (a->exact ? 0 : a->levels); i++) {
		const double lost_a = share_lost(a, i), count_a = below_cut(a, i), partners_b = partners(count_a, b);
		if (!(lost_a <= allowed))
			continue;
		for (int j = 0; j <= (b->exact ? 0 : b->levels); j++) {
			const double lost_b = share_lost(b, j), count_b = below_cut(b, j), left = allowed - (lost_a + lost_b + lost_a * lost_b);
			const double error = 0.5 * (partners_b + partners(count_b, a)) + 0.25 * fmin(count_a + count_b, depth);
			if (left >= 0 && error <= left * size * SAFE)
				return true;
		}
	}
	return false;
}

/* The norm that makes every number of this operand an integer without rounding */
static double exact_norm(const struct side *s)
{
	double norm = 0;
	for (int c = s->first; c < s->end; c++)
		if (s->classes[c].members)
			norm = fmax(norm, ldexp(norm_of(c), -s->classes[c].last));
	return norm * (1 + 0x1p-30);
}

/* The room is shared equally, or one operand gets as much as it needs to stay exact. That makes integers and FP32 values cheap. */
static bool try_planes(struct scaled x[2], const struct side s[2], double depth, uint32_t planes)
{
	const double half = 0.5 * sqrt(depth);
	double room = 0.5 * (1 - 0x1p-12);
	for (uint32_t i = 0; i < planes; i++)
		room *= moduli[i];
	const double root = sqrt(room) * NORM_SAFE;
	if (scale(&x[0], &s[0], root, half) && scale(&x[1], &s[1], root, half) && accurate(&x[0], &x[1], depth))
		return true;
	for (int e = 0; e < 2; e++) {
		const double need = exact_norm(&s[e]);
		if (need < room && scale(&x[e], &s[e], need, 0) && scale(&x[!e], &s[!e], fmin(room / need * NORM_SAFE, MOST_NORM), half) &&
		    accurate(&x[0], &x[1], depth))
			return true;
	}
	return false;
}

static void write_scales(const struct scaled *x, const struct facts *f, size_t lines, size_t depth, int32_t *scales)
{
	const double grow = 1 + (double)(depth + 4) * 0x1p-22;
	for (size_t i = 0; i < lines; i++)
		scales[i] = f[i].nonzero ? height(x, class_of(&f[i], grow)) - ((int32_t)f[i].most - 1023) : 0;
}

/* The smallest number of planes that is good enough, tried from FIRST_TRY on, down or up. It depends only on the data. */
static uint32_t find_planes(struct scaled x[2], const struct side s[2], double depth, uint32_t most)
{
	uint32_t planes = smaller(FIRST_TRY, most);
	if (try_planes(x, s, depth, planes)) {
		while (planes > LEAST_PLANES && try_planes(x, s, depth, planes - 1))
			planes--;
		return try_planes(x, s, depth, planes) ? planes : 0; /* once more for x */
	}
	while (++planes <= most)
		if (try_planes(x, s, depth, planes))
			return planes;
	return 0;
}

uint32_t rule_planes(const struct facts *f, size_t rows, size_t columns, size_t depth, uint32_t most, int32_t *scales)
{
	struct side s[2] = {{.classes = calloc(MOST_CLASSES, sizeof(struct class))}, {.classes = calloc(MOST_CLASSES, sizeof(struct class))}};
	struct scaled x[2];
	uint32_t planes = 0;
	if (s[0].classes && s[1].classes && sort_lines(&s[0], f, rows, depth) && sort_lines(&s[1], f + rows, columns, depth) &&
	    !(s[0].top + s[1].top > 1021)) { /* else an entry may be too large for FP64 */
		if (s[0].end && s[1].end) {
			planes = find_planes(x, s, (double)depth, most);
			if (planes) {
				write_scales(&x[0], f, rows, depth, scales);
				write_scales(&x[1], f + rows, columns, depth, scales + rows);
			}
		} else { /* one operand is 0: any scale is good that leaves few digits */
			for (size_t i = 0; i < rows + columns; i++)
				scales[i] = f[i].nonzero ? 1023 - (int32_t)f[i].most : 0;
			planes = LEAST_PLANES;
		}
	}
	free(s[0].classes);
	free(s[1].classes);
	return planes;
}
