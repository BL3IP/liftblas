/* A product of small whole numbers: every correct SGEMM gives exactly the same bits, on the CPU and on the GPU. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void cblas_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);

struct exact { int m, n, k; float *a, *b, *before, *want; };

static struct exact exact_new(int m, int n, int k)
{
	struct exact e = {m, n, k, malloc(4ul * m * k), malloc(4ul * k * n), malloc(4ul * m * n), malloc(4ul * m * n)};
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
	return e;
}

/* C = 3 C - 2 A B, by columns or by rows (as the transposed product) */
__attribute__((unused)) static bool exact_run(const struct exact *e, bool by_row)
{
	float *c = malloc(4ul * e->m * e->n);
	memcpy(c, e->before, 4ul * e->m * e->n);
	if (by_row)
		cblas_sgemm(101, 111, 111, e->n, e->m, e->k, -2, e->b, e->k, e->a, e->m, 3, c, e->m);
	else
		cblas_sgemm(102, 111, 111, e->m, e->n, e->k, -2, e->a, e->m, e->b, e->k, 3, c, e->m);
	const bool same = !memcmp(c, e->want, 4ul * e->m * e->n);
	free(c);
	return same;
}
