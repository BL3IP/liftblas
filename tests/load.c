/* SPDX-License-Identifier: BSD-3-Clause */
/* load PLUGIN DELAY [busy]: a thread loads a library whose constructor makes a large product, DELAY ms after it began. The main thread
 * makes its first product meanwhile, so it starts Vulkan, which needs the loader lock that the other thread holds. Neither may wait
 * for the other. With "busy" Vulkan runs already, and the driver loads something during each product (FAULT_LOADS of fault_vulkan.c).
 * If this hangs, the caller has to kill it. So it only runs with a software driver. */
#include "exact.h"
#include "software.h"
#include <pthread.h>
#include <stdatomic.h>

struct exact product;
atomic_int inside;
int delay_ms, rounds = 1, plugin_right;

static void *load(void *name)
{
	void *library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
	if (!library)
		puts(dlerror());
	atomic_store(&inside, 2); /* the constructor did that already, if there was one */
	return library;
}

/* one place that calls: LiftBLAS remembers the CPU library for each. noipa: the compiler must not make copies */
__attribute__((noipa)) static bool run(const struct exact *e) { return exact_run(e, 0); }

int main(int argc, char **argv)
{
	pthread_t t;
	void *library = NULL;
	if (argc < 3 || !software_only())
		return puts("REFUSED: load PLUGIN DELAY [busy], only with a software driver"), 2;
	const bool busy = argc > 3;
	product = exact_new(300, 310, 320);
	delay_ms = atoi(argv[2]), rounds = busy ? 5 : 1;
	const struct exact empty = exact_new(8, 0, 8);
	volatile bool found = run(&empty); /* no product, but now LiftBLAS knows the CPU library and needs the loader only for Vulkan */
	(void)found;
	bool right = !busy || run(&product);
	pthread_create(&t, NULL, load, argv[1]);
	while (!atomic_load(&inside))
		usleep(100);
	do
		right = run(&product) && right;
	while (busy && atomic_load(&inside) != 2);
	pthread_join(t, &library);
	if (!library)
		return 1;
	if (!vulkan_loaded())
		return puts("the main thread did not start Vulkan"), 1;
	printf("main thread %s, constructor %s\n", right ? "right" : "WRONG", plugin_right ? "right" : "WRONG");
	return !right || !plugin_right;
}
