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

static void *load(void *name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }

int main(int argc, char **argv)
{
	pthread_t t;
	void *library = NULL;
	if (argc < 3 || !software_only())
		return puts("REFUSED: load PLUGIN DELAY [busy], only with a software driver"), 2;
	const bool busy = argc > 3;
	product = exact_new(300, 310, 320);
	delay_ms = atoi(argv[2]), rounds = busy ? 5 : 1;
	bool right = !busy || exact_run(&product, 0);
	pthread_create(&t, NULL, load, argv[1]);
	while (!atomic_load(&inside))
		usleep(100);
	do
		right = exact_run(&product, 0) && right;
	while (busy && atomic_load(&inside) != 2);
	pthread_join(t, &library);
	if (!library)
		return puts(dlerror()), 1;
	if (!vulkan_loaded())
		return puts("the main thread did not start Vulkan"), 1;
	printf("main thread %s, constructor %s\n", right ? "right" : "WRONG", plugin_right ? "right" : "WRONG");
	return !right || !plugin_right;
}
