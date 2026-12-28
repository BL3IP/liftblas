/* SPDX-License-Identifier: BSD-3-Clause */
/* errors: wrong arguments and empty products. The output with and without LiftBLAS must be the same, see run.sh. */
#include <stdio.h>
#include <string.h>

void cblas_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
void sgemm_(const char *, const char *, const int *, const int *, const int *, const float *, const float *, const int *, const float *,
            const int *, const float *, float *, const int *);
enum { N = 200 };
static float a[N * N], b[N * N], c[N * N];

static void show(const char *what)
{
	unsigned long sum = 0;
	for (int i = 0; i < N * N; i++) {
		unsigned bits;
		memcpy(&bits, &c[i], 4);
		sum = sum * 31 + bits;
		c[i] = 1;
	}
	printf("%s: %lx\n", what, sum);
	fflush(stdout);
}

int main(void)
{
	/* trans A, trans B, m, n, k, lda, ldb, ldc */
	static const struct { const char *t; int v[6]; } f[] = {{"XN", {N, N, N, N, N, N}}, {"NX", {N, N, N, N, N, N}}, {"NN", {-1, N, N, N, N, N}},
		{"NN", {N, -1, N, N, N, N}}, {"NN", {N, N, -1, N, N, N}}, {"NN", {N, N, N, N - 1, N, N}}, {"NN", {N, N, N, N, N - 1, N}},
		{"NN", {N, N, N, N, N, N - 1}}, {"TN", {N, N, N, 0, N, N}}, {"NN", {0, N, N, N, N, N}}, {"NN", {N, 0, N, N, N, N}}, {"NN", {N, N, 0, N, N, N}}};
	static const int g[][9] = {{0, 111, 111, N, N, N, N, N, N}, {102, 0, 111, N, N, N, N, N, N}, {102, 111, 999, N, N, N, N, N, N},
		{101, 111, 111, -1, N, N, N, N, N}, {101, 111, 111, N, 100, N, N, 99, N}, {101, 111, 111, N, N, 100, 99, N, N}, {101, 111, 111, 100, N, N, N, N, 100},
		{102, 112, 111, N, N, N, N - 1, N, N}, {102, 111, 111, N, N, 0, N, N, N}, {101, 112, 112, 0, N, N, N, N, N}};
	const float alpha = 1, beta = 0.5f;
	show("start");
	for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); i++) {
		const int *v = f[i].v;
		sgemm_(&f[i].t[0], &f[i].t[1], &v[0], &v[1], &v[2], &alpha, a, &v[3], b, &v[4], &beta, c, &v[5]);
		show("sgemm_");
	}
	for (size_t i = 0; i < sizeof(g) / sizeof(g[0]); i++) {
		const int *v = g[i];
		cblas_sgemm(v[0], v[1], v[2], v[3], v[4], v[5], alpha, a, v[6], b, v[7], beta, c, v[8]);
		show("cblas_sgemm");
	}
	cblas_sgemm(102, 111, 111, N, N, N, 0, NULL, N, NULL, N, beta, c, N);
	show("alpha 0 without A and B");
	return 0;
}
