/* SPDX-License-Identifier: BSD-3-Clause */
/* worker LIBRARY: LiftBLAS is loaded with dlopen() by a thread that is not the main thread. That must not make it the one that may
 * start Vulkan. Needs LIFTBLAS=force, and no LD_PRELOAD. */
#include "exact.h"
#include <dlfcn.h>
#include <pthread.h>

typedef void c_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
static c_sgemm *lifted;
static struct exact e;

static bool run(void)
{
	float *c = malloc(4ul * e.m * e.n);
	memcpy(c, e.before, 4ul * e.m * e.n);
	lifted(102, 111, 111, e.m, e.n, e.k, -2, e.a, e.m, e.b, e.k, 3, c, e.m);
	const bool same = !memcmp(c, e.want, 4ul * e.m * e.n);
	free(c);
	return same;
}

static void *work(void *name)
{
	void *library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
	lifted = library ? (c_sgemm *)dlsym(library, "cblas_sgemm") : NULL;
	return lifted && run() && !vulkan_loaded() ? name : NULL;
}

int main(int argc, char **argv)
{
	pthread_t t;
	void *right = NULL;
	if (argc != 2)
		return puts("worker LIBRARY"), 2;
	e = exact_new(300, 310, 320);
	if (!exact_run(&e, 0)) /* the CPU library itself, so that the program is linked with it */
		return 1;
	pthread_create(&t, NULL, work, argv[1]);
	pthread_join(t, &right);
	if (!right)
		return puts("the thread that loaded the library: wrong, or it started Vulkan"), 1;
	if (!run() || !vulkan_loaded())
		return puts("the main thread: wrong, or it did not start Vulkan"), 1;
	return 0;
}
