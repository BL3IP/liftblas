/* SPDX-License-Identifier: BSD-3-Clause */
/* first: what the first products of a program cost on the GPU, beside later ones of the same kind. Each kind needs other shaders. tools/first.sh
 * runs it several times. */
#include "liftblas.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SIDE = 200, DEEP = 7000, LATER = 5 };
static const struct kind { const char *name; int k; enum { NORMAL, WHOLE, SINGLE } numbers; } kinds[] = {
	{"normal numbers", SIDE, NORMAL}, {"whole numbers from 0 to 6", SIDE, WHOLE}, {"FP32 values", SIDE, SINGLE}, {"normal numbers, k = 7000", DEEP, NORMAL}};

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}

static double number(int numbers, uint64_t *state)
{
	double u[2];
	for (int p = 0; p < 2; p++) {
		*state ^= *state << 13, *state ^= *state >> 7, *state ^= *state << 17;
		u[p] = (double)((*state >> 11) + 1) * 0x1p-53;
	}
	const double value = sqrt(-2 * log(u[0])) * cos(2 * M_PI * u[1]);
	return numbers == WHOLE ? floor(u[0] * 6.99) : numbers == SINGLE ? (double)(float)value : value;
}

int main(void)
{
	static double a[SIDE * DEEP], b[SIDE * DEEP], c[SIDE * SIDE];
	uint64_t state = 1;
	setenv("LIFTBLAS", "force", 1); /* whatever the profile in use says */
	const double begin = now();
	if (!gpu_start())
		return fputs("no usable GPU\n", stderr), 1;
	printf("start of Vulkan: %.2f ms\n", now() - begin);
	for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++) {
		const struct kind *kind = &kinds[i];
		const size_t k = (size_t)kind->k;
		for (size_t p = 0; p < SIDE * k; p++)
			a[p] = number(kind->numbers, &state), b[p] = number(kind->numbers, &state);
		const struct gemm g = {.bytes = sizeof(double), .m = SIDE, .n = SIDE, .k = k, .lda = SIDE, .ldb = k, .ldc = SIDE, .alpha = 1, .a = a, .b = b, .c = c};
		double first = 0, later = INFINITY;
		for (int turn = 0; turn <= LATER; turn++) {
			const double start = now();
			if (gemm_run(&g) != SIDE)
				return fputs("a product came back from the GPU. LIFTBLAS_VERBOSE=2 tells why.\n", stderr), 1;
			const double spent = now() - start;
			if (turn)
				later = fmin(later, spent);
			else
				first = spent;
		}
		printf("DGEMM, %s: first %.2f ms, later %.2f ms\n", kind->name, first, later);
	}
	return 0;
}
