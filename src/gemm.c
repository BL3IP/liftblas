/* SPDX-License-Identifier: BSD-3-Clause */
#include "liftblas.h"
#include <math.h>
#include <stdatomic.h>
#include <string.h>

static atomic_ulong offloaded, failed;
static atomic_ullong waited_ns; /* what the GPU would have saved so far, had it been started */

/* Starting Vulkan takes longer than many products. So the first calls stay on the CPU until they would have paid for the start. */
static bool worth_starting(double saving)
{
	const unsigned long long ns = saving < 1e6 ? (unsigned long long)(saving * 1e9) : (unsigned long long)1e15;
	return (double)(atomic_fetch_add(&waited_ns, ns) + ns) >= profile()->start_cost * 1e9;
}

bool gemm_wanted(const struct gemm *g)
{
	static _Atomic int fits; /* 0: not known, 1: yes, -1: no */
	const struct config *c = config();
	if (c->mode == MODE_OFF || atomic_load(&fits) < 0)
		return false;
	if (c->min_size > 0 && cbrt((double)g->m * (double)g->n * (double)g->k) < c->min_size)
		return false;
	if (c->mode == MODE_FORCE)
		return gpu_start();
	const double saving = profile_saving(profile(), (double)g->m, (double)g->n, (double)g->k);
	if (!(saving > 0) || (!atomic_load(&fits) && !worth_starting(saving)) || !gpu_start())
		return false;
	if (!atomic_load(&fits))
		atomic_store(&fits, profile_fits(gpu_name()) ? 1 : -1);
	return atomic_load(&fits) > 0;
}

struct finish {
	const float *t;
	float *c;
	size_t rows, ldt, ldc;
	float alpha, beta;
};

/* C = beta C + alpha T. With beta 0, C is not read: it may hold NaN or nothing at all. */
static void finish_columns(void *context, size_t begin, size_t end)
{
	const struct finish *f = context;
	for (size_t j = begin; j < end; j++) {
		const float *restrict t = f->t + j * f->ldt;
		float *restrict c = f->c + j * f->ldc;
		if (f->beta == 0 && f->alpha == 1)
			memcpy(c, t, f->rows * sizeof(float));
		else if (f->beta == 0)
			for (size_t i = 0; i < f->rows; i++)
				c[i] = f->alpha * t[i];
		else
			for (size_t i = 0; i < f->rows; i++)
				c[i] = f->beta * c[i] + f->alpha * t[i];
	}
}

/* C is written only after the GPU has finished a block of whole columns. If a later block fails, the CPU does the
 * columns that are left: A and B are unchanged, and so is every column that is not finished. */
size_t gemm_run(const struct gemm *g)
{
	struct product q = {
		.a = {g->a, g->m, g->transposed_a ? g->lda : 1, g->transposed_a ? 1 : g->lda},
		.b = {g->b, g->n, g->transposed_b ? 1 : g->ldb, g->transposed_b ? g->ldb : 1},
		.depth = g->k, .bytes = sizeof(float)};
	size_t done = 0, ld;
	if (!gpu_begin(&q)) {
		atomic_fetch_add(&failed, 1);
		return 0;
	}
	const size_t block = gpu_columns(&q);
	while (block && done < g->n) {
		const size_t columns = g->n - done < block ? g->n - done : block;
		const float *t = gpu_multiply(&q, done, columns, &ld);
		if (!t)
			break;
		struct finish f = {t, g->c + done * g->ldc, g->m, ld, g->ldc, g->alpha, g->beta};
		parallel(columns, columns * g->m * sizeof(float), finish_columns, &f);
		done += columns;
	}
	gpu_end();
	atomic_fetch_add(done == g->n ? &offloaded : &failed, 1);
	say(2, "%zu x %zu x %zu: %zu of %zu columns on the GPU", g->m, g->n, g->k, done, g->n);
	return done;
}

void gemm_summary(void)
{
	say(1, "%lu products on the GPU, %lu came back to the CPU, longest job %.1f ms", atomic_load(&offloaded), atomic_load(&failed),
	    gpu_longest_job() * 1e3);
}
