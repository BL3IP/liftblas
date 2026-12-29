/* SPDX-License-Identifier: BSD-3-Clause */
/* Time on the CPU: flops / cpu_rate. Time on the GPU: call_cost + bytes of A and B * in_cost + bytes of C * out_cost + flops / gpu_rate.
 * The GPU gets a product if it wins by the factor `margin`, which is chosen so that it wins by 1.1 in the measurement.
 * The numbers come from liftblas-calibrate on this computer, or from the table below for GPUs that were measured before. */
#define _GNU_SOURCE
#include "liftblas.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* SGEMM: measured against the fastest CPU library that we had. DGEMM: with CPU cores that this library does not use by default, 1.15 TFLOPS
 * were reached, so the GPU has to beat that. The measured shapes need a margin of 1.16. With 1.5 the size 1024 stays on the CPU too: the GPU
 * wins there back to back, but after a break of 8 ms or more it took 2.5 to 3.6 ms, and 1.15 TFLOPS are 1.9 ms.
 * The start is the slowest one seen, 9 to 68 ms. */
static const struct profile measured[] = {
	{.device = "Apple M5 Max", .start_cost = 0.07,
	 .single = {.cpu_rate = 2.825e12, .gpu_rate = 13.98e12, .call_cost = 181e-6, .in_cost = 12.55e-12, .out_cost = 12.02e-12, .margin = 1.56},
	 .twice = {.cpu_rate = 1.15e12, .gpu_rate = 6.96e12, .call_cost = 503e-6, .in_cost = 20.2e-12, .out_cost = 14.6e-12, .margin = 1.5}},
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

static bool sensible(const struct rates *r)
{
	return r->cpu_rate > 1e6 && r->cpu_rate < 1e18 && r->gpu_rate > 1e6 && r->gpu_rate < 1e18 && r->call_cost >= 0 && r->in_cost >= 0 &&
	       r->out_cost >= 0 && r->margin >= 1;
}

/* A line "name = value". The numbers for DGEMM have the same names as those for SGEMM, with double_ in front. */
static void read_line(struct profile *p, const char *name, const char *value)
{
	const bool twice = !strncmp(name, "double_", 7);
	struct rates *r = twice ? &p->twice : &p->single;
	const struct { const char *name; double *to; } numbers[] = {{"cpu_rate", &r->cpu_rate}, {"gpu_rate", &r->gpu_rate}, {"call_cost", &r->call_cost},
		{"in_cost", &r->in_cost}, {"out_cost", &r->out_cost}, {"margin", &r->margin}};
	if (!strcmp(name, "device"))
		snprintf(p->device, sizeof(p->device), "%s", value);
	if (!strcmp(name, "start_cost"))
		p->start_cost = read_number(value, NULL);
	for (size_t i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++)
		if (!strcmp(name + (twice ? 7 : 0), numbers[i].name))
			*numbers[i].to = read_number(value, NULL);
}

static bool read_file(struct profile *p)
{
	char path[4096], line[512], name[32], value[256];
	FILE *file = profile_path(path, sizeof(path)) ? fopen(path, "re") : NULL;
	if (!file)
		return false;
	*p = (struct profile){0};
	while (fgets(line, sizeof(line), file))
		if (line[0] != '#' && sscanf(line, " %31[a-z_] = %255[^\n]", name, value) == 2)
			read_line(p, name, value);
	fclose(file);
	if (!sensible(&p->twice))
		p->twice = (struct rates){0}; /* such as a file from version 0.1 */
	const bool usable = p->device[0] && p->start_cost >= 0 && sensible(&p->single);
	if (!usable)
		say(1, "%s is not a usable profile", path);
	return usable;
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

double profile_gpu_time(const struct rates *r, double bytes, double m, double n, double k)
{
	return r->call_cost + bytes * (m + n) * k * r->in_cost + bytes * m * n * r->out_cost + 2 * m * n * k / r->gpu_rate;
}

double profile_saving(const struct rates *r, double bytes, double m, double n, double k)
{
	return r->cpu_rate > 0 ? 2 * m * n * k / r->cpu_rate - r->margin * profile_gpu_time(r, bytes, m, n, k) : -1;
}

/* Each step of DGEMM on the GPU takes as much time as there are planes. */
uint32_t profile_planes(const struct rates *r, double m, double n, double k)
{
	const double allowed = 2 * m * n * k / r->cpu_rate / r->margin - r->call_cost, usual = profile_gpu_time(r, 8, m, n, k) - r->call_cost;
	const double planes = floor(USUAL_PLANES * allowed / usual);
	return planes > MOST_PLANES ? MOST_PLANES : planes > 0 ? (uint32_t)planes : 0;
}
