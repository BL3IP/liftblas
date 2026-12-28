/* SPDX-License-Identifier: BSD-3-Clause */
/* plugin.so: a library whose constructor makes large products. glibc holds its loader lock meanwhile. See load.c. */
#include "exact.h"
#include <stdatomic.h>
#include <unistd.h>

extern struct exact product;
extern atomic_int inside;
extern int delay_ms, rounds, plugin_right;

__attribute__((constructor)) static void products(void)
{
	atomic_store(&inside, 1);
	usleep((useconds_t)delay_ms * 1000);
	plugin_right = 1;
	for (int i = 0; i < rounds; i++)
		plugin_right = exact_run(&product, 0) && plugin_right;
	atomic_store(&inside, 2);
}
