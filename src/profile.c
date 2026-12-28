/* SPDX-License-Identifier: BSD-3-Clause */
/* Time on the CPU: flops / cpu_rate. Time on the GPU: call_cost + bytes of A and B * in_cost + bytes of C * out_cost + flops / gpu_rate.
 * The GPU gets a product if it wins by the factor `margin`, which is chosen so that it wins by 1.1 in the measurement.
 * The numbers come from liftblas-calibrate on this computer, or from the table below for GPUs that were measured before. */
#define _GNU_SOURCE
#include "liftblas.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Measured against the fastest CPU library that we had. The start is the slowest one seen, 9 to 68 ms. */
static const struct profile measured[] = {
	{.device = "Apple M5 Max", .cpu_rate = 2.825e12, .gpu_rate = 13.98e12, .call_cost = 181e-6, .in_cost = 12.55e-12, .out_cost = 12.02e-12, .start_cost = 0.07, .margin = 1.56},
};
static struct profile active;
static bool from_file;
static pthread_once_t once = PTHREAD_ONCE_INIT;

bool profile_path(char *path, size_t size)
{
	const char *cache = secure_getenv("XDG_CACHE_HOME"), *home = secure_getenv("HOME");
	if (config()->profile)
		return (size_t)snprintf(path, size, "%s", config()->profile) < size;
	if (cache && *cache == '/')
		return (size_t)snprintf(path, size, "%s/liftblas/profile", cache) < size;
	return home && (size_t)snprintf(path, size, "%s/.cache/liftblas/profile", home) < size;
}

static bool sensible(const struct profile *p)
{
	return p->device[0] && p->cpu_rate > 1e6 && p->cpu_rate < 1e18 && p->gpu_rate > 1e6 && p->gpu_rate < 1e18 && p->call_cost >= 0 &&
	       p->in_cost >= 0 && p->out_cost >= 0 && p->start_cost >= 0 && p->margin >= 1;
}

static bool read_file(struct profile *p)
{
	char path[4096], line[512], name[32], value[256];
	FILE *file = profile_path(path, sizeof(path)) ? fopen(path, "re") : NULL;
	if (!file)
		return false;
	*p = (struct profile){0};
	const struct { const char *name; double *to; } numbers[] = {{"cpu_rate", &p->cpu_rate}, {"gpu_rate", &p->gpu_rate},
		{"call_cost", &p->call_cost}, {"in_cost", &p->in_cost}, {"out_cost", &p->out_cost}, {"start_cost", &p->start_cost}, {"margin", &p->margin}};
	while (fgets(line, sizeof(line), file)) {
		if (line[0] == '#' || sscanf(line, " %31[a-z_] = %255[^\n]", name, value) != 2)
			continue;
		if (!strcmp(name, "device"))
			snprintf(p->device, sizeof(p->device), "%s", value);
		for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++)
			if (!strcmp(name, numbers[i].name))
				*numbers[i].to = read_number(value, NULL);
	}
	fclose(file);
	if (!sensible(p))
		say(1, "%s is not a usable profile", path);
	return sensible(p);
}

static void load(void)
{
	from_file = read_file(&active);
	if (!from_file)
		active = measured[0]; /* until the GPU is known */
}

const struct profile *profile(void)
{
	pthread_once(&once, load);
	return &active;
}

bool profile_fits(const char *device)
{
	const struct profile *p = profile();
	const bool fits = from_file ? !strcmp(p->device, device) : !strncmp(p->device, device, strlen(p->device));
	if (!fits)
		say(1, "%s was not measured. Run liftblas-calibrate, until then everything stays on the CPU.", device);
	return fits;
}

double profile_gpu_time(const struct profile *p, double m, double n, double k)
{
	return p->call_cost + 4 * (m + n) * k * p->in_cost + 4 * m * n * p->out_cost + 2 * m * n * k / p->gpu_rate;
}

double profile_saving(const struct profile *p, double m, double n, double k)
{
	return 2 * m * n * k / p->cpu_rate - p->margin * profile_gpu_time(p, m, n, k);
}
