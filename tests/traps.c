/* SPDX-License-Identifier: BSD-3-Clause */
/* traps LIBRARY flags|on: programs may look at the floating-point exceptions, or be stopped by them (feenableexcept, gfortran -ffpe-trap).
 * flags: a product with all numbers in range raises no overflow, invalid, division by zero or underflow, and nothing at all if it is
 *        exact, unless LIBRARY does so when it is called directly. What was raised before stays, and an overflow of alpha T is reported.
 *        errno stays as it was.
 * on:    the same with these traps switched on, before Vulkan starts. A mistake ends the program: on a real GPU only after "flags". */
#define _GNU_SOURCE
#include "real.h"
#include <dlfcn.h>
#include <errno.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TINY ONLY(1.1e-30f, 1.1e-300)
#define HUGE_ONE ONLY(1.1e30f, 1.1e300)
enum { SERIOUS = FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO | FE_UNDERFLOW };

enum kind { WHOLE, ORDINARY, WITH_TINY, WITH_HUGE, WITH_BOTH, ALL_TINY, ALL_HUGE, ZERO, ONE };
struct test { const char *what; int m, n, k; enum kind a, b; real alpha, beta; int expected; }; /* expected: must be raised */

/* Every row and every column gets a special number */
static real number(enum kind kind, int i, int p)
{
	static unsigned seed = 1;
	const real x = (real)((seed = seed * 1664525 + 1013904223) >> 8) * (real)0x1p-24 + (real)0.5;
	const int place = (i + p) % 7;
	switch (kind) {
	case WHOLE: return (real)(seed >> 26) - 32;
	case WITH_TINY: return place ? x : TINY;
	case WITH_HUGE: return place ? x : HUGE_ONE / 1024;
	case WITH_BOTH: return place > 1 ? x : place ? TINY : HUGE_ONE / 1024;
	case ALL_TINY: return x * TINY;
	case ALL_HUGE: return x * HUGE_ONE / 1024;
	case ZERO: return 0;
	case ONE: return 1;
	default: return x;
	}
}

static real *matrix(enum kind kind, int rows, int columns)
{
	real *x = malloc((size_t)rows * (size_t)columns * sizeof(real));
	if (!x)
		abort();
	for (int j = 0; j < columns; j++)
		for (int i = 0; i < rows; i++)
			x[(size_t)j * (size_t)rows + (size_t)i] = number(kind, i, j);
	return x;
}

static const char *names(int raised)
{
	static char text[64];
	snprintf(text, sizeof(text), "%s%s%s%s%s", raised & FE_OVERFLOW ? " overflow" : "", raised & FE_INVALID ? " invalid" : "",
	         raised & FE_DIVBYZERO ? " division" : "", raised & FE_UNDERFLOW ? " underflow" : "", raised & FE_INEXACT ? " inexact" : "");
	return *text ? text : " nothing";
}

static int raised_by(c_gemm *f, const struct test *t, const real *a, const real *b, real *c)
{
	f(102, 111, 111, t->m, t->n, t->k, t->alpha, a, t->m, b, t->k, t->beta, c, t->m);
	return fetestexcept(FE_ALL_EXCEPT);
}

static int wrong(c_gemm *cpu, const struct test *t, int before, int traps)
{
	real *a = matrix(t->a, t->m, t->k), *b = matrix(t->b, t->k, t->n), *c = matrix(ONE, t->m, t->n);
	feclearexcept(FE_ALL_EXCEPT);
	const int allowed = before | t->expected | (t->a == WHOLE ? 0 : FE_INEXACT) | raised_by(cpu, t, a, b, c);
	for (size_t i = 0; i < (size_t)t->m * (size_t)t->n; i++)
		c[i] = 1;
	feclearexcept(FE_ALL_EXCEPT);
	feraiseexcept(before);
	feenableexcept(traps);
	errno = 0;
	const int raised = raised_by(C_GEMM, t, a, b, c), left = fegetexcept(), number = errno;
	fedisableexcept(FE_ALL_EXCEPT);
	const int bad = (raised & ~allowed) || (before | t->expected) & ~raised || left != traps || number;
	printf("%s  %-46s raised:%s%s", bad ? "WRONG" : "right", t->what, names(raised), left == traps ? "" : ", other traps than before");
	printf(number ? ", errno %d\n" : "\n", number);
	free(a), free(b), free(c);
	return bad;
}

int main(int argc, char **argv)
{
	static const struct test tests[] = {
		{"one tiny number in each row", 160, 160, 160, WITH_TINY, ORDINARY, 1, 0, 0}, /* the first product starts Vulkan */
		{"one tiny number in each column", 160, 160, 160, ORDINARY, WITH_TINY, 1, 0, 0},
		{"whole numbers: exact", 160, 160, 160, WHOLE, WHOLE, 1, 0, 0},
		{"whole numbers with alpha 2 and beta -1: exact", 160, 160, 160, WHOLE, WHOLE, 2, -1, 0},
		{"ordinary numbers", 160, 160, 160, ORDINARY, ORDINARY, (real)-0.3, (real)1.7, 0},
		{"one huge number in each row", 160, 160, 160, WITH_HUGE, ORDINARY, 1, 0, 0},
		{"a tiny and a huge number in each row", 160, 160, 160, WITH_BOTH, ORDINARY, 1, 0, 0},
		{"a tiny and a huge number in each column", 160, 160, 160, ORDINARY, WITH_BOTH, 1, 0, 0},
		{"A tiny, B huge", 160, 160, 160, ALL_TINY, ALL_HUGE, 1, 0, 0},
		{"A with a tiny number, B huge", 160, 160, 160, WITH_TINY, ALL_HUGE, 1, 0, 0},
		{"A = 0", 160, 160, 160, ZERO, WITH_BOTH, 1, 0, 0},
		{"C large enough for several threads", 1100, 1000, 40, WITH_TINY, ORDINARY, (real)0.7, (real)0.3, 0},
	};
	static const struct test overflow = {"alpha T overflows", 160, 160, 160, ONE, ONE, ONLY(FLT_MAX, DBL_MAX) / 2, 0, FE_OVERFLOW | FE_INEXACT};
	void *library = argc == 3 ? dlopen(argv[1], RTLD_NOW) : NULL;
	c_gemm *cpu = library ? (c_gemm *)dlsym(library, TEXT(C_GEMM)) : NULL;
	const int on = argc == 3 && !strcmp(argv[2], "on") ? SERIOUS : 0;
	int bad = 0;
	if (!cpu || (!on && strcmp(argv[2], "flags")))
		return puts("traps LIBRARY flags|on"), 2;
	if (on && (feenableexcept(on) == -1 || fegetexcept() != on))
		return puts("SKIPPED: this processor has no floating-point traps"), 0;
	fedisableexcept(FE_ALL_EXCEPT);
	for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++)
		bad += wrong(cpu, &tests[i], 0, on);
	if (!on)
		bad += wrong(cpu, &tests[0], FE_DIVBYZERO, 0) + wrong(cpu, &overflow, 0, 0);
	printf("%d wrong\n", bad);
	return bad != 0;
}
