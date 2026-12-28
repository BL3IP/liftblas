/* SPDX-License-Identifier: BSD-3-Clause */
/* A BLAS with 64-bit integers under the plain name, for tests. Slow and simple. */
#include <stdint.h>

__attribute__((visibility("default"))) void sgemm_(const char *ta, const char *tb, const int64_t *m, const int64_t *n, const int64_t *k, const float *alpha,
	const float *a, const int64_t *lda, const float *b, const int64_t *ldb, const float *beta, float *c, const int64_t *ldc)
{
	for (int64_t j = 0; j < *n; j++)
		for (int64_t i = 0; i < *m; i++) {
			float sum = 0;
			for (int64_t p = 0; p < *k; p++)
				sum += a[*ta == 'N' ? i + p * *lda : p + i * *lda] * b[*tb == 'N' ? p + j * *ldb : j + p * *ldb];
			c[i + j * *ldc] = *alpha * sum + (*beta == 0 ? 0 : *beta * c[i + j * *ldc]);
		}
}
