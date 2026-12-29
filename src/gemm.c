/* SPDX-License-Identifier: BSD-3-Clause */
#include "liftblas.h"
#include <fenv.h>
#include <math.h>
#include <stdatomic.h>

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
	const struct rates *r = g->bytes == sizeof(double) ? &profile()->twice : &profile()->single;
	const double saving = profile_saving(r, (double)g->bytes, (double)g->m, (double)g->n, (double)g->k);
	if (!(saving > 0) || (!atomic_load(&fits) && !worth_starting(saving)) || !gpu_start())
		return false;
	if (!atomic_load(&fits))
		atomic_store(&fits, profile_fits(gpu_name()) ? 1 : -1);
	return atomic_load(&fits) > 0;
}

struct finish { const struct gemm *g; const void *t; size_t ldt, first; int raised; };

/* C = beta C + alpha T. With beta 0, C is not read: it may hold NaN or nothing at all. DGEMM adds to 0 then, so that a result of 0 never
 * has a minus sign: CPU libraries differ in that. SGEMM keeps the sign that the GPU gave it. Do not just copy T when alpha is 1: some
 * drivers keep subnormal numbers, and only arithmetic flushes them to zero if the program wants that. */
#define FINISH(name, real) \
	static void name(void *context, size_t begin, size_t end) \
	{ \
		const struct finish *f = context; \
		const real alpha = (real)f->g->alpha, beta = (real)f->g->beta; \
		for (size_t j = begin; j < end; j++) { \
			const real *restrict t = (const real *)f->t + j * f->ldt; \
			real *restrict c = (real *)f->g->c + (f->first + j) * f->g->ldc; \
			if (beta == 0) \
				for (size_t i = 0; i < f->g->m; i++) \
					c[i] = sizeof(real) == sizeof(float) ? alpha * t[i] : alpha * t[i] + 0; \
			else \
				for (size_t i = 0; i < f->g->m; i++) \
					c[i] = beta * c[i] + alpha * t[i]; \
		} \
	}
FINISH(finish_single, float)
FINISH(finish_double, double)

/* This step alone raises floating-point exceptions that belong to the result. As with CPU libraries, those of helper threads are lost. */
static void finish_block(struct finish *f, const void *t, size_t ld, size_t first, size_t columns)
{
	const struct gemm *g = f->g;
	fenv_t ours;
	f->t = t, f->ldt = ld, f->first = first;
	fegetenv(&ours);
	if (g->environment)
		fesetenv(g->environment);
	feclearexcept(FE_ALL_EXCEPT);
	parallel(columns, columns * g->m * g->bytes, g->bytes == sizeof(double) ? finish_double : finish_single, f);
	f->raised |= fetestexcept(FE_ALL_EXCEPT);
	fesetenv(&ours);
}

/* C is written only after the GPU has finished a block of whole columns. If a later block fails, the CPU does the
 * columns that are left: A and B are unchanged, and so is every column that is not finished. */
static size_t run_single(struct finish *f, const struct product *q)
{
	const size_t block = gpu_columns(q), n = f->g->n;
	size_t done = 0, ld;
	while (block && done < n) {
		const size_t columns = n - done < block ? n - done : block;
		const float *t = gpu_multiply(q, done, columns, &ld);
		if (!t)
			break;
		finish_block(f, t, ld, done, columns);
		done += columns;
	}
	return done;
}

static void finish_exact(void *f, const double *t, size_t ld, size_t first, size_t columns) { finish_block(f, t, ld, first, columns); }

/* Nothing is written before the rule has accepted the scales and the planes with which the GPU then works. They depend only on the
 * operands: not on the memory limit, other threads, or earlier calls. */
static size_t run_double(struct finish *f, const struct product *q)
{
	const struct gemm *g = f->g;
	const uint32_t most = config()->mode == MODE_FORCE ? MOST_PLANES : profile_planes(&profile()->twice, (double)g->m, (double)g->n, (double)g->k);
	if (!most)
		return say(2, "DGEMM does not pay with this profile, or the profile has no numbers for it: see liftblas-calibrate"), 0;
	const struct facts *facts = gpu64_scan(q);
	if (!facts)
		return say(2, "the GPU did not finish its look at A and B"), 0;
	const uint32_t planes = rule_planes(facts, g->m, g->n, g->k, most, gpu64_scales());
	if (!planes)
		return say(2, "NaN, infinity, a possible overflow, or numbers of so different size that %u planes are not enough", most), 0;
	say(2, "%u planes", planes);
	return gpu64_multiply(q, planes, finish_exact, f);
}

struct gemm gemm_columns(const struct gemm *g, size_t first, size_t count)
{
	struct gemm part = *g;
	part.b = (const char *)g->b + first * (g->transposed_b ? 1 : g->ldb) * g->bytes;
	part.c = (char *)g->c + first * g->ldc * g->bytes;
	part.n = count;
	return part;
}

size_t gemm_run(const struct gemm *call)
{
	const struct gemm g = *call;
	struct finish f = {.g = &g};
	struct product q = {
		.a = {g.a, g.m, g.transposed_a ? g.lda : 1, g.transposed_a ? 1 : g.lda},
		.b = {g.b, g.n, g.transposed_b ? 1 : g.ldb, g.transposed_b ? g.ldb : 1},
		.depth = g.k, .bytes = g.bytes};
	const bool twice = g.bytes == sizeof(double);
	size_t done = 0;
	if (twice ? gpu64_begin(&q) : gpu_begin(&q)) {
		done = twice ? run_double(&f, &q) : run_single(&f, &q);
		gpu_end();
	}
	atomic_fetch_add(done == g.n ? &offloaded : &failed, 1);
	say(2, "%zu x %zu x %zu: %zu of %zu columns on the GPU", g.m, g.n, g.k, done, g.n);
	feclearexcept(FE_ALL_EXCEPT);
	feraiseexcept(f.raised);
	return done;
}

void gemm_summary(void)
{
	say(1, "%lu products on the GPU, %lu came back to the CPU, longest job %.1f ms", atomic_load(&offloaded), atomic_load(&failed),
	    gpu_longest_job() * 1e3);
}
