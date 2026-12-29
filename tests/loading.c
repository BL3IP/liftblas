/* SPDX-License-Identifier: BSD-3-Clause */
/* loading LIBRARY: the BLAS is a library with 64-bit integers that only this program knows about, opened with dlopen().
 * 1. LiftBLAS must find it, and must not call dlopen() while the loader holds its list (deadlock with another thread that loads).
 * 2. Every submission fails once: the CPU gets the rest of the columns, for all transposes, with a count that is 64 bits wide.
 * Needs fault_vulkan.c as the Vulkan loader, LIFTBLAS=force and LIFTBLAS_MAX_MEMORY=1. */
#define _GNU_SOURCE
#include "exact.h"
#include "software.h"
#include <link.h>
#include <stdint.h>

void GEMM(const char *, const char *, const int64_t *, const int64_t *, const int64_t *, const real *, const real *, const int64_t *,
            const real *, const int64_t *, const real *, real *, const int64_t *);

static __thread bool listing;
static bool nested;

/* These two stand in front of the ones of the C library. */
__attribute__((visibility("default"))) int dl_iterate_phdr(int (*f)(struct dl_phdr_info *, size_t, void *), void *context)
{
	int (*real)(int (*)(struct dl_phdr_info *, size_t, void *), void *) = dlsym(RTLD_NEXT, "dl_iterate_phdr");
	listing = true;
	const int r = real(f, context);
	listing = false;
	return r;
}
__attribute__((visibility("default"))) void *dlopen(const char *name, int flags)
{
	void *(*real)(const char *, int) = dlsym(RTLD_NEXT, "dlopen");
	nested = nested || listing;
	return real(name, flags);
}

enum { RIGHT, WRONG, NOT_REACHED, NESTED };

static int child(const struct exact *e, int transposes, int fail)
{
	void *loader = dlopen("libvulkan.so.1", RTLD_NOW);
	((void (*)(const char *, int, int))dlsym(loader, "fault_arm"))("vkQueueSubmit", fail, -2);
	const bool ta = transposes & 1, tb = transposes & 2;
	const int64_t m = e->m, n = e->n, k = e->k, lda = ta ? k : m, ldb = tb ? n : k;
	const real alpha = -2, beta = 3;
	real *c = malloc(sizeof(real) * m * n);
	memcpy(c, e->before, sizeof(real) * m * n);
	GEMM(ta ? "T" : "N", tb ? "T" : "N", &m, &n, &k, &alpha, ta ? e->at : e->a, &lda, tb ? e->bt : e->b, &ldb, &beta, c, &m);
	if (memcmp(c, e->want, sizeof(real) * m * n))
		return WRONG;
	if (nested)
		return NESTED;
	return ((int (*)(void))dlsym(loader, "fault_calls"))() < fail ? NOT_REACHED : RIGHT;
}

int main(int argc, char **argv)
{
	if (argc != 2 || !software_only())
		return puts("REFUSED: only with a software driver, never on a real GPU"), 1;
	if (!dlopen(argv[1], RTLD_NOW | RTLD_LOCAL))
		return puts(dlerror()), 1;
	const struct exact e = exact_new(420, 1100, 100);
	int count[4] = {0}, lost = 0;
	for (int transposes = 0; transposes < 4; transposes++)
		for (int fail = 1; fail <= 40; fail++) {
			int status = 0;
			fflush(stdout);
			const pid_t pid = fork();
			if (pid == 0)
				_exit(child(&e, transposes, fail));
			waitpid(pid, &status, 0);
			if (WIFEXITED(status))
				count[WEXITSTATUS(status) & 3]++;
			else
				lost++;
			if (WIFEXITED(status) && WEXITSTATUS(status) == NOT_REACHED)
				break;
		}
	printf("%d failed submissions right, %d wrong, %d crashed, %d with dlopen() inside dl_iterate_phdr()\n", count[RIGHT], count[WRONG], lost, count[NESTED]);
	return !count[RIGHT] || count[WRONG] || lost || count[NESTED];
}
