/* SPDX-License-Identifier: BSD-3-Clause */
/* A product of small whole numbers: every correct SGEMM gives exactly the same bits, on the CPU and on the GPU. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void cblas_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);

struct exact { int m, n, k; float *a, *b, *before, *want, *at, *bt; /* the last two: a and b transposed */ };

static float *turned(const float *x, int rows, int columns)
{
	float *y = malloc(4ul * rows * columns);
	for (int j = 0; j < columns; j++)
		for (int i = 0; i < rows; i++)
			y[j + i * columns] = x[i + j * rows];
	return y;
}

__attribute__((unused)) static struct exact exact_new(int m, int n, int k)
{
	struct exact e = {m, n, k, malloc(4ul * m * k), malloc(4ul * k * n), malloc(4ul * m * n), malloc(4ul * m * n), NULL, NULL};
	unsigned seed = (unsigned)(m + n + k);
	for (int i = 0; i < m * k; i++)
		e.a[i] = (float)((seed = seed * 1103515245 + 12345) >> 16 & 7) - 3;
	for (int i = 0; i < k * n; i++)
		e.b[i] = (float)((seed = seed * 1103515245 + 12345) >> 16 & 7) - 4;
	for (int j = 0; j < n; j++)
		for (int i = 0; i < m; i++)
			e.want[i + j * m] = 3 * (e.before[i + j * m] = (float)(i % 11 - j % 7));
	for (int j = 0; j < n; j++)
		for (int p = 0; p < k; p++)
			for (int i = 0; i < m; i++)
				e.want[i + j * m] -= 2 * e.a[i + p * m] * e.b[p + j * k];
	e.at = turned(e.a, m, k), e.bt = turned(e.b, k, n);
	return e;
}

/* Has this process loaded Vulkan? */
__attribute__((unused)) static bool vulkan_loaded(void)
{
	FILE *maps = fopen("/proc/self/maps", "r");
	char line[4096];
	bool found = false;
	while (maps && fgets(line, sizeof(line), maps))
		found = found || strstr(line, "/libvulkan.so");
	if (maps)
		fclose(maps);
	return found;
}

enum { BY_ROW = 1, TURNED_A = 2, TURNED_B = 4 };

/* C = 3 C - 2 A B, by columns or by rows (as the transposed product), with A and B as they are or transposed */
__attribute__((unused)) static bool exact_run(const struct exact *e, int how)
{
	const int ta = how & TURNED_A ? 112 : 111, tb = how & TURNED_B ? 112 : 111, lda = how & TURNED_A ? e->k : e->m, ldb = how & TURNED_B ? e->n : e->k;
	const float *a = how & TURNED_A ? e->at : e->a, *b = how & TURNED_B ? e->bt : e->b;
	float *c = malloc(4ul * e->m * e->n);
	memcpy(c, e->before, 4ul * e->m * e->n);
	if (how & BY_ROW)
		cblas_sgemm(101, tb, ta, e->n, e->m, e->k, -2, b, ldb, a, lda, 3, c, e->m);
	else
		cblas_sgemm(102, ta, tb, e->m, e->n, e->k, -2, a, lda, b, ldb, 3, c, e->m);
	const bool same = !memcmp(c, e->want, 4ul * e->m * e->n);
	free(c);
	return same;
}
