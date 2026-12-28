/* Time on the CPU: flops / cpu_rate. Time on the GPU: call_cost + bytes of A and B * in_cost + bytes of C * out_cost + flops / gpu_rate.
 * The numbers come from liftblas-calibrate on this computer, or from the table below for GPUs that were measured before. */
#include "liftblas.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double MARGIN = 1.15; /* the GPU must win by this factor in the model, so that it wins by 1.1 in reality */

static const struct profile measured[] = {
	{.device = "Apple M5 Max", .cpu_rate = 2.9e12, .gpu_rate = 11e12, .call_cost = 200e-6, .in_cost = 12e-12, .out_cost = 25e-12, .start_cost = 0.1},
};
static struct profile active;
static bool from_file;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static bool find_file(char *path, size_t size)
{
	const char *cache = getenv("XDG_CACHE_HOME"), *home = getenv("HOME");
	if (config()->profile)
		return (size_t)snprintf(path, size, "%s", config()->profile) < size;
	if (cache && *cache == '/')
		return (size_t)snprintf(path, size, "%s/liftblas/profile", cache) < size;
	return home && (size_t)snprintf(path, size, "%s/.cache/liftblas/profile", home) < size;
}

static bool sensible(const struct profile *p)
{
	return p->device[0] && p->cpu_rate > 1e6 && p->cpu_rate < 1e18 && p->gpu_rate > 1e6 && p->gpu_rate < 1e18 && p->call_cost >= 0 &&
	       p->in_cost >= 0 && p->out_cost >= 0 && p->start_cost >= 0;
}

static bool read_file(struct profile *p)
{
	char path[4096], line[512], name[32], value[256];
	FILE *file = find_file(path, sizeof(path)) ? fopen(path, "re") : NULL;
	if (!file)
		return false;
	*p = (struct profile){0};
	const struct { const char *name; double *to; } numbers[] = {{"cpu_rate", &p->cpu_rate}, {"gpu_rate", &p->gpu_rate},
		{"call_cost", &p->call_cost}, {"in_cost", &p->in_cost}, {"out_cost", &p->out_cost}, {"start_cost", &p->start_cost}};
	while (fgets(line, sizeof(line), file)) {
		if (line[0] == '#' || sscanf(line, " %31[a-z_] = %255[^\n]", name, value) != 2)
			continue;
		if (!strcmp(name, "device"))
			snprintf(p->device, sizeof(p->device), "%s", value);
		for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++)
			if (!strcmp(name, numbers[i].name))
				*numbers[i].to = strtod(value, NULL);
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

double profile_saving(const struct profile *p, double m, double n, double k)
{
	const double flops = 2 * m * n * k;
	return flops / p->cpu_rate - MARGIN * (p->call_cost + 4 * (m + n) * k * p->in_cost + 4 * m * n * p->out_cost + flops / p->gpu_rate);
}
