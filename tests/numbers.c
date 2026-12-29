/* SPDX-License-Identifier: BSD-3-Clause */
/* numbers LIBRARY: where do results differ from the CPU library, apart from rounding? Subnormal numbers, signed zero, Inf and NaN,
 * and alpha with sums that leave the range. LIBRARY is called directly, the plain name goes through LiftBLAS (LIFTBLAS=force).
 * It only reports: the differences belong into the README, they are not errors. */
#include "real.h"
#include <dlfcn.h>
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 64 };
#define SUBNORMAL ONLY(1e-40f, 1e-310)
#define TINY ONLY(1e-20f, 1e-155)
#define LARGE ONLY(1e30f, 1e200)

struct test { const char *what; real a, b, alpha, beta, c; int rounding; real small; }; /* rounding: 0 is to nearest */

/* A = a I, B = b everywhere: each element of C is one product a * b and 63 products 0 * b.
 * With small: each row of A is a, small, -a and zeros, so the CPU library loses all of the sum. */
static real result(c_gemm *f, const struct test *t)
{
	static real a[N * N], b[N * N], c[N * N];
	for (int i = 0; i < N * N; i++)
		a[i] = i % (N + 1) ? 0 : t->a, b[i] = t->b, c[i] = t->c;
	for (int i = 0; i < N * N && t->small != 0; i++)
		a[i] = i < N ? t->a : i < 2 * N ? t->small : i < 3 * N ? -t->a : 0;
	fesetround(t->rounding);
	f(102, 111, 111, N, N, N, t->alpha, a, N, b, N, t->beta, c, N);
	fesetround(FE_TONEAREST);
	for (int i = 1; i < N * N; i++)
		if (memcmp(&c[i], &c[0], sizeof(real)))
			printf("  (elements of one result differ: %g %g)\n", c[0], c[i]), i = N * N;
	return c[0];
}

int main(int argc, char **argv)
{
	static const struct test tests[] = {
		{"subnormal input, result subnormal", SUBNORMAL, 1, 1, 0, 0, 0, 0},
		{"subnormal input, result normal", SUBNORMAL, 1e10f, 1, 0, 0, 0, 0},
		{"subnormal B, result normal", 1e10f, SUBNORMAL, 1, 0, 0, 0, 0},
		{"normal input, result subnormal", TINY, TINY, 1, 0, 0, 0, 0},
		{"subnormal product, alpha makes it normal", TINY, TINY, 1e10f, 0, 0, 0, 0},
		{"smallest normal result", REAL_MIN, 1, 1, 0, 0, 0, 0},
		{"subnormal C kept by beta 1", 0, 1, 1, 1, SUBNORMAL, 0, 0},
		{"minus zero times one", -0.0f, 1, 1, 0, 0, 0, 0},
		{"minus zero in C, beta 1", 0, 1, 1, 1, -0.0f, 0, 0},
		{"minus zero from alpha", 0, 1, -1, 0, 0, 0, 0},
		{"minus zero from alpha and a product", -1, 0, 1, 0, 0, 0, 0},
		{"zero from a negative alpha, beta 1", 0, 1, -1, 1, 1, 0, 0},
		{"Inf as alpha", 1, 1, INFINITY, 0, 0, 0, 0},
		{"Inf as alpha, product 0", 0, 1, INFINITY, 0, 0, 0, 0},
		{"Inf as alpha, sum lost by rounding", 1, 1, INFINITY, 0, 0, 0, ONLY(0x1p-24f, 0x1p-53)},
		{"NaN as alpha", 1, 1, NAN, 0, 0, 0, 0},
		{"overflow before a small alpha", LARGE, LARGE, 1 / LARGE, 0, 0, 0, 0},
		{"underflow before a large alpha", 1 / LARGE, 1 / LARGE, LARGE, 0, 0, 0, 0},
		{"largest finite result", ONLY(FLT_MAX, DBL_MAX), 1, 1, 0, 0, 0, 0},
		{"overflow", LARGE, LARGE, 1, 0, 0, 0, 0},
		{"zero times Inf", 1, INFINITY, 1, 0, 0, 0, 0},
		{"NaN in A", NAN, 1, 1, 0, 0, 0, 0},
		{"NaN in C, beta 0", 1, 1, 1, 0, NAN, 0, 0},
		{"NaN in C, beta 1", 1, 1, 1, 1, NAN, 0, 0},
		{"Inf in C, beta 1", 1, 1, 1, 1, INFINITY, 0, 0},
		{"rounding upward", (real)1 / 3, (real)1 / 3, 1, 0, 0, FE_UPWARD, 0},
		{"rounding downward", (real)1 / 3, (real)1 / 3, 1, 0, 0, FE_DOWNWARD, 0},
		{"rounding toward zero", (real)1 / 3, (real)1 / 3, 1, 0, 0, FE_TOWARDZERO, 0},
	};
	void *library = argc == 2 ? dlopen(argv[1], RTLD_NOW) : NULL;
	c_gemm *cpu = library ? (c_gemm *)dlsym(library, TEXT(C_GEMM)) : NULL;
	if (!cpu)
		return puts("numbers LIBRARY"), 2;
	printf("%-42s %15s %15s\n", "", "CPU library", "LiftBLAS");
	for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
		const real x = result(cpu, &tests[i]), y = result(C_GEMM, &tests[i]);
		printf("%-42s %15.8g %15.8g%s\n", tests[i].what, x, y, !memcmp(&x, &y, sizeof(real)) || (isnan(x) && isnan(y)) ? "" : "  differs");
	}
	return 0;
}
