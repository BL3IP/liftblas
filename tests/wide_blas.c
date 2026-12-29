/* SPDX-License-Identifier: BSD-3-Clause */
/* A BLAS with 64-bit integers under the plain name, for tests. Slow and simple. */
#include "real.h"
#include <stdint.h>

__attribute__((visibility("default"))) void GEMM(const char *ta, const char *tb, const int64_t *m, const int64_t *n, const int64_t *k, const real *alpha,
	const real *a, const int64_t *lda, const real *b, const int64_t *ldb, const real *beta, real *c, const int64_t *ldc)
{
	for (int64_t j = 0; j < *n; j++)
		for (int64_t i = 0; i < *m; i++) {
			real sum = 0;
			for (int64_t p = 0; p < *k; p++)
				sum += a[*ta == 'N' ? i + p * *lda : p + i * *lda] * b[*tb == 'N' ? p + j * *ldb : j + p * *ldb];
			c[i + j * *ldc] = *alpha * sum + (*beta == 0 ? 0 : *beta * c[i + j * *ldc]);
		}
}
