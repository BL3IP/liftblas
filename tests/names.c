/* SPDX-License-Identifier: BSD-3-Clause */
/* names STUB: all names of GEMM for one precision, with stub.c as the CPU library. Needs LIFTBLAS=force.
 * The GPU must do a product through each of them. Where integers have 64 bits, the distances between columns are 2^32: whoever reads only
 * the lower half finds a 0 there and gives the product to the CPU. Where they have 32 bits, the upper half is rubbish.
 * With alpha = 0 the CPU library must be called, under the same name. */
#define _GNU_SOURCE
#include "real.h"
#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { ROWS = 250, DEPTH = 190, COLUMN_MAJOR = 102, PLAIN = 111 };
typedef void fortran(const char *, const char *, const int64_t *, const int64_t *, const int64_t *, const real *, const real *, const int64_t *,
                     const real *, const int64_t *, const real *, real *, const int64_t *, size_t, size_t);
typedef void c_call(int, int, int, int64_t, int64_t, int64_t, real, const real *, int64_t, const real *, int64_t, real, real *, int64_t);
#define S ONLY("s", "d")
static const struct { const char *name; bool c, wide; } names[] = {
	{S "gemm_", false, false}, {"cblas_" S "gemm", true, false}, {S "gemm_64_", false, true}, {"cblas_" S "gemm64_", true, true},
	{"scipy_" S "gemm_", false, false}, {"scipy_cblas_" S "gemm", true, false}, {"scipy_" S "gemm_64_", false, true}, {"scipy_cblas_" S "gemm64_", true, true},
};

static int64_t in_register(int64_t value, bool wide) { return wide ? value : (int64_t)((uint64_t)value | 0xdeadbeef00000000u); }

int main(int argc, char **argv)
{
	static real a[ROWS * DEPTH], b[DEPTH], c[ROWS], want[ROWS];
	void *stub = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL) : NULL;
	const char **called = stub ? (const char **)dlsym(stub, "stub_called") : NULL;
	int bad = 0;
	if (!called)
		return puts("names STUB"), 1;
	for (int i = 0; i < ROWS * DEPTH; i++)
		a[i] = (real)(i * 7 % 11 - 5);
	for (int p = 0; p < DEPTH; p++)
		b[p] = (real)(p * 5 % 13 - 6);
	for (int i = 0; i < ROWS; i++) {
		want[i] = 3;
		for (int p = 0; p < DEPTH; p++)
			want[i] += 2 * a[i + p * ROWS] * b[p];
	}
	for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
		for (int on_cpu = 0; on_cpu < 2; on_cpu++) {
			const bool wide = names[i].wide;
			const int64_t far = wide ? (int64_t)1 << 32 : ROWS;
			const int64_t m = in_register(ROWS, wide), n = in_register(1, wide), k = in_register(DEPTH, wide), ld = in_register(far, wide);
			const real alpha = on_cpu ? 0 : 2, beta = 3;
			void *function = dlsym(RTLD_DEFAULT, names[i].name);
			for (int j = 0; j < ROWS; j++)
				c[j] = 1;
			*called = "";
			if (names[i].c)
				((c_call *)function)(COLUMN_MAJOR, PLAIN, PLAIN, m, n, k, alpha, a, in_register(ROWS, wide), b, ld, beta, c, ld);
			else
				((fortran *)function)("N", "N", &m, &n, &k, &alpha, a, &m, b, &ld, &beta, c, &ld, 1, 1);
			const bool good = on_cpu ? !strcmp(*called, names[i].name) : !**called && !memcmp(c, want, sizeof(c));
			if (!good)
				printf("WRONG   %s%s: the CPU library got %s\n", names[i].name, on_cpu ? " with alpha = 0" : "", **called ? *called : "nothing");
			bad += !good;
		}
	printf("%zu names, %d wrong\n", sizeof(names) / sizeof(names[0]), bad);
	return bad != 0;
}
