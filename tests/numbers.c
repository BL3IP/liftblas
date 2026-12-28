/* SPDX-License-Identifier: BSD-3-Clause */
/* numbers LIBRARY: where do results differ from the CPU library, apart from rounding? Subnormal numbers, signed zero, Inf and NaN,
 * and alpha with sums that leave the range of FP32. LIBRARY is called directly, cblas_sgemm goes through LiftBLAS (LIFTBLAS=force).
 * It only reports: the differences belong into the README, they are not errors. */
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void c_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
c_sgemm cblas_sgemm;
enum { N = 64 };

struct test { const char *what; float a, b, alpha, beta, c; };

/* A = a I, B = b everywhere: each element of C is one product a * b and 63 products 0 * b */
static float result(c_sgemm *f, const struct test *t)
{
	static float a[N * N], b[N * N], c[N * N];
	for (int i = 0; i < N * N; i++)
		a[i] = i % (N + 1) ? 0 : t->a, b[i] = t->b, c[i] = t->c;
	f(102, 111, 111, N, N, N, t->alpha, a, N, b, N, t->beta, c, N);
	for (int i = 1; i < N * N; i++)
		if (memcmp(&c[i], &c[0], 4))
			printf("  (elements of one result differ: %g %g)\n", c[0], c[i]), i = N * N;
	return c[0];
}

int main(int argc, char **argv)
{
	static const struct test tests[] = {
		{"subnormal input, result subnormal", 1e-40f, 1, 1, 0, 0},
		{"subnormal input, result normal", 1e-40f, 1e10f, 1, 0, 0},
		{"subnormal B, result normal", 1e10f, 1e-40f, 1, 0, 0},
		{"normal input, result subnormal", 1e-20f, 1e-20f, 1, 0, 0},
		{"subnormal product, alpha makes it normal", 1e-20f, 1e-20f, 1e10f, 0, 0},
		{"smallest normal result", 0x1p-126f, 1, 1, 0, 0},
		{"subnormal C kept by beta 1", 0, 1, 1, 1, 1e-40f},
		{"minus zero times one", -0.0f, 1, 1, 0, 0},
		{"minus zero in C, beta 1", 0, 1, 1, 1, -0.0f},
		{"minus zero from alpha", 0, 1, -1, 0, 0},
		{"overflow before a small alpha", 1e30f, 1e30f, 1e-30f, 0, 0},
		{"underflow before a large alpha", 1e-30f, 1e-30f, 1e30f, 0, 0},
		{"largest finite result", 0x1.fffffep127f, 1, 1, 0, 0},
		{"overflow", 1e30f, 1e30f, 1, 0, 0},
		{"zero times Inf", 1, INFINITY, 1, 0, 0},
		{"NaN in A", NAN, 1, 1, 0, 0},
		{"NaN in C, beta 0", 1, 1, 1, 0, NAN},
		{"NaN in C, beta 1", 1, 1, 1, 1, NAN},
		{"Inf in C, beta 1", 1, 1, 1, 1, INFINITY},
	};
	void *library = argc == 2 ? dlopen(argv[1], RTLD_NOW) : NULL;
	c_sgemm *cpu = library ? (c_sgemm *)dlsym(library, "cblas_sgemm") : NULL;
	if (!cpu)
		return puts("numbers LIBRARY"), 2;
	printf("%-42s %15s %15s\n", "", "CPU library", "LiftBLAS");
	for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
		const float x = result(cpu, &tests[i]), y = result(cblas_sgemm, &tests[i]);
		printf("%-42s %15.8g %15.8g%s\n", tests[i].what, x, y, !memcmp(&x, &y, 4) || (isnan(x) && isnan(y)) ? "" : "  differs");
	}
	return 0;
}
