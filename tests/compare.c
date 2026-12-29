/* SPDX-License-Identifier: BSD-3-Clause */
/* compare [SEED]: both ways to call GEMM against a product with twice as many digits, over all options and random shapes.
 * It calls the plain symbols, so it tests whatever library is in front. The bound is the usual one for k additions. */
#include "real.h"
#include <locale.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <unistd.h>

void GEMM(const char *, const char *, const int *, const int *, const int *, const real *, const real *, const int *, const real *,
            const int *, const real *, real *, const int *);
enum { ROW = 101, COLUMN = 102, PLAIN = 111, TRANSPOSED = 112, CONJUGATED = 113 };

static uint64_t state = 88172645463325252u;
static unsigned long checks, failures, bits;
static bool special; /* A or B may hold NaN or Inf: the CPU library does such a product in DGEMM */

static uint64_t next(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }
static int between(int low, int high) { return low + (int)(next() % (uint64_t)(high - low + 1)); }
static real number(void) { return (real)((double)(next() >> 11) * 0x1p-52 - 1); }

struct call { int order, ta, tb, m, n, k, lda, ldb, ldc; real alpha, beta; const char *what; };

static void fail(const struct call *q, const char *why)
{
	if (failures++ < 20)
		printf("FAILED %s: %s, order %d ta %d tb %d m %d n %d k %d lda %d ldb %d ldc %d alpha %g beta %g\n", q->what, why, q->order,
		       q->ta, q->tb, q->m, q->n, q->k, q->lda, q->ldb, q->ldc, q->alpha, q->beta);
}

static size_t at(int by_row, int i, int j, int ld) { return by_row ? (size_t)i * ld + j : (size_t)j * ld + i; }

/* order 0 is the Fortran call */
static void run(const struct call *q, const real *a, const real *b, real *c)
{
	static const char letters[] = "NTC", small[] = "ntc";
	const char *use = next() & 1 ? letters : small;
	if (q->order)
		C_GEMM(q->order, q->ta, q->tb, q->m, q->n, q->k, q->alpha, a, q->lda, b, q->ldb, q->beta, c, q->ldc);
	else
		GEMM(&use[q->ta - PLAIN], &use[q->tb - PLAIN], &q->m, &q->n, &q->k, &q->alpha, a, &q->lda, b, &q->ldb, &q->beta, c, &q->ldc);
}

static int same_kind(double want, real got)
{
	return isnan(want) ? isnan(got) : isinf(want) ? isinf(got) && (want < 0) == (got < 0) : 0;
}

/* c: result, c0: the same memory before the call, both `size` numbers long */
static void check(const struct call *q, const real *a, const real *b, const real *c, const real *c0, size_t size)
{
	const int by_row = q->order == ROW, ta = q->ta != PLAIN, tb = q->tb != PLAIN;
	unsigned char *inside = calloc(size, 1);
	checks++;
	for (int i = 0; i < q->m; i++)
		for (int j = 0; j < q->n; j++) {
			const size_t where = at(by_row, i, j, q->ldc);
			double sum = 0, rest = 0, magnitude = 0;
			for (int p = 0; q->alpha != 0 && p < q->k; p++) {
				const double x = a[at(by_row, ta ? p : i, ta ? i : p, q->lda)], y = b[at(by_row, tb ? j : p, tb ? p : j, q->ldb)];
				const double product = x * y, before = sum;
				sum += product, magnitude += fabs(product);
				const double added = sum - before; /* rest: what these two roundings lost */
				rest += (before - (sum - added)) + (product - added) + ONLY(0, fma(x, y, -product));
			}
			sum += isfinite(sum) ? rest : 0;
			const double old = q->beta == 0 ? 0 : (double)q->beta * c0[where], want = (q->alpha == 0 ? 0 : q->alpha * sum) + old;
			const double bound = (q->k + 4) * (double)REAL_EPSILON * (fabs(q->alpha) * magnitude + fabs(old)) + (q->k + 4) * (double)REAL_MIN;
			inside[where] = 1;
			if (isfinite(want) && !special) {
				unsigned long word = 0;
				memcpy(&word, &c[where], sizeof(real));
				bits = (bits ^ word) * 0x9E3779B97F4A7C15u;
			}
			if (!(fabs(c[where] - want) <= bound) && !same_kind(want, c[where])) {
				char text[120];
				snprintf(text, sizeof(text), "C(%d,%d) = %g, want %g, bound %g", i, j, c[where], want, bound);
				fail(q, text);
				free(inside);
				return;
			}
		}
	for (size_t i = 0; i < size; i++)
		if (!inside[i] && memcmp(&c[i], &c0[i], sizeof(real))) {
			fail(q, "wrote outside C");
			break;
		}
	free(inside);
}

enum kind { NORMAL, SPECIAL, UNREAD, SAME_INPUT };
enum { MARGIN = 40 };

static real *matrix(size_t numbers, enum kind kind)
{
	real *x = malloc((numbers + 1) * sizeof(real));
	for (size_t i = 0; i < numbers; i++)
		x[i] = number();
	for (int i = 0; kind == SPECIAL && i < 3 && numbers; i++)
		x[next() % numbers] = i == 0 ? NAN : i == 1 ? INFINITY : -INFINITY;
	return x;
}

/* The time limit is looked at between two products. Do not stop this program from outside while a real GPU works for it: a killed
 * program can stop the GPU for everybody. */
static void check_time(void)
{
	static time_t begin;
	const time_t now = time(NULL);
	begin = begin ? begin : now;
	if (now - begin > 300)
		puts("stopped after 300 s"), exit(1);
}

static void one(struct call q, enum kind kind)
{
	check_time();
	const int by_row = q.order == ROW, ta = q.ta != PLAIN, tb = q.tb != PLAIN, gap = between(0, 3) ? between(0, 9) : 0;
	if (kind == SAME_INPUT)
		q.k = q.m = q.n;
	special = kind == SPECIAL;
	const int rows_a = ta ? q.k : q.m, columns_a = ta ? q.m : q.k, rows_b = tb ? q.n : q.k, columns_b = tb ? q.k : q.n;
	q.lda = (by_row ? columns_a : rows_a) + gap + 1, q.ldb = (by_row ? columns_b : rows_b) + between(1, 9);
	q.ldc = (by_row ? q.n : q.m) + between(1, 9);
	if (gap == 0)
		q.lda = q.lda > 2 ? q.lda - 1 : q.lda;
	const size_t size_a = (size_t)q.lda * (by_row ? rows_a : columns_a) + 1, size_b = (size_t)q.ldb * (by_row ? rows_b : columns_b) + 1;
	const size_t size_c = (size_t)q.ldc * (by_row ? q.m : q.n) + 2 * MARGIN + 1;
	const int shift = between(0, 3); /* pointers need not be aligned to more than a number */
	real *a = matrix(size_a + 3, kind), *b = matrix(size_b + 3, kind), *c0 = matrix(size_c, NORMAL), *c = malloc(size_c * sizeof(real));
	const real *input_b = b + shift;
	if (kind == SAME_INPUT) {
		q.lda = q.ldb = q.lda > q.ldb ? q.lda : q.ldb;
		free(a);
		a = matrix((size_t)q.lda * q.n + 4, NORMAL);
		input_b = a + shift;
	}
	if (kind == UNREAD)
		for (size_t i = 0; i < size_c; i++)
			c0[i] = NAN;
	memcpy(c, c0, size_c * sizeof(real));
	run(&q, a + shift, input_b, c + MARGIN);
	/* the margin before C is checked by moving the origin */
	for (int i = 0; i < MARGIN; i++)
		if (memcmp(&c[i], &c0[i], sizeof(real)))
			fail(&q, "wrote before C");
	check(&q, a + shift, input_b, c + MARGIN, c0 + MARGIN, size_c - MARGIN);
	free(a), free(b), free(c), free(c0);
}

static struct call random_call(const char *what, int largest)
{
	static const real alphas[] = {1, -1, 0.7f, -2.5f}, betas[] = {0, 1, -1, 0.3f};
	static const int orders[] = {0, ROW, COLUMN};
	struct call q = {.order = orders[between(0, 2)], .ta = between(PLAIN, CONJUGATED), .tb = between(PLAIN, CONJUGATED), .m = between(1, largest),
		.n = between(1, largest), .k = between(1, largest), .alpha = alphas[between(0, 3)], .beta = betas[between(0, 3)], .what = what};
	return q;
}

static void every_option(void)
{
	static const int sizes[][3] = {{1, 1, 1}, {31, 33, 17}, {64, 32, 16}, {65, 97, 129}, {0, 5, 5}, {5, 0, 5}, {5, 5, 0}};
	for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++)
		for (int order = 0; order < 3; order++)
			for (int ta = PLAIN; ta <= CONJUGATED; ta++)
				for (int tb = PLAIN; tb <= CONJUGATED; tb++)
					for (int f = 0; f < 9; f++)
						one((struct call){.order = order ? 100 + order : 0, .ta = ta, .tb = tb, .m = sizes[s][0], .n = sizes[s][1], .k = sizes[s][2],
						                  .alpha = (real[]){1, 0, -0.5f}[f % 3], .beta = (real[]){0, 1, 0.25f}[f / 3], .what = "every option"}, NORMAL);
}

static void read_only_input(void)
{
	const int n = 200;
	const size_t bytes = (size_t)n * n * sizeof(real);
	char name[] = "/tmp/liftblas-test-XXXXXX";
	const int file = mkstemp(name);
	real *data = matrix((size_t)n * n, NORMAL), *c0 = matrix((size_t)n * n, NORMAL), *c = malloc(bytes);
	if (file < 0 || write(file, data, bytes) != (ssize_t)bytes)
		exit(2);
	unlink(name);
	for (int shared = 0; shared < 2; shared++) {
		const real *a = mmap(NULL, bytes, PROT_READ, shared ? MAP_SHARED : MAP_PRIVATE, file, 0);
		struct call q = {COLUMN, PLAIN, TRANSPOSED, n, n, n, n, n, n, 1, 1, "read-only file as input"};
		memcpy(c, c0, bytes);
		run(&q, a, a, c);
		check(&q, a, a, c, c0, (size_t)n * n);
		munmap((void *)a, bytes);
	}
	close(file);
	free(data), free(c0), free(c);
}

int main(int argc, char **argv)
{
	if (argc > 1)
		state ^= strtoull(argv[1], NULL, 10) * 0x9E3779B97F4A7C15u;
	if (setlocale(LC_NUMERIC, "")) /* like a program with a user interface: numbers may now have a decimal comma */
		printf("decimal sign: %s\n", localeconv()->decimal_point);
	every_option();
	for (int i = 0; i < 300; i++)
		one(random_call("random", 150), NORMAL);
	for (int i = 0; i < 20; i++)
		one(random_call("larger", 420), NORMAL);
	for (int i = 0; i < 6; i++) { /* long in one direction. k beyond 1024 needs two rounds on the GPU */
		struct call q = random_call("long", 40);
		*(i % 3 == 0 ? &q.m : i % 3 == 1 ? &q.n : &q.k) = between(1500, 3000);
		one(q, NORMAL);
	}
	for (int i = 0; i < 60; i++)
		one(random_call("NaN and Inf", 100), SPECIAL);
	for (int i = 0; i < 40; i++) {
		struct call q = random_call("beta 0 must not read C", 100);
		q.beta = 0, q.alpha = i % 4 ? q.alpha : 0;
		one(q, UNREAD);
	}
	for (int i = 0; i < 20; i++)
		one(random_call("A is B", 100), SAME_INPUT);
	/* large enough for several threads on the CPU */
	one((struct call){.order = COLUMN, .ta = PLAIN, .tb = PLAIN, .m = 1500, .n = 1400, .k = 30, .alpha = 1, .beta = 0, .what = "many threads"}, NORMAL);
	one((struct call){.order = ROW, .ta = PLAIN, .tb = TRANSPOSED, .m = 1500, .n = 1400, .k = 20, .alpha = -0.7, .beta = 1, .what = "many threads"}, NORMAL);
	read_only_input();
	printf("bits of all finite results, without products with NaN or Inf: %016lx\n", bits);
	printf("%lu checks, %lu failed\n", checks, failures);
	return failures != 0;
}
