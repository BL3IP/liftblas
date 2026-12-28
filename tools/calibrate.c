/* SPDX-License-Identifier: BSD-3-Clause */
/* liftblas-calibrate: measures the CPU library and the GPU on this computer and writes the profile that decides who gets a product. */
#include "liftblas.h"
#include <dlfcn.h>
#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef void c_sgemm(int, int, int, int, int, int, float, const float *, int, const float *, int, float, float *, int);
enum { COLUMN_MAJOR = 102, PLAIN = 111, RUNS = 9, COSTS = 4, MOST_SHAPES = 32, MOST_SECONDS = 300 };
static const double RULE = 1.1; /* the GPU gets nothing that it does not do faster by this factor */

struct shape { int m, n, k; double cpu, gpu; /* s, median */ };
static struct shape shapes[MOST_SHAPES] = {
	{256, 256, 256, 0, 0}, {512, 512, 512, 0, 0}, {768, 768, 768, 0, 0}, {1024, 1024, 1024, 0, 0}, {1536, 1536, 1536, 0, 0},
	{2048, 2048, 2048, 0, 0}, {3000, 3000, 3000, 0, 0}, {4096, 4096, 4096, 0, 0}, {6000, 6000, 6000, 0, 0}, {8192, 8192, 8192, 0, 0},
	{4096, 4096, 128, 0, 0}, {4096, 4096, 256, 0, 0}, {4096, 4096, 512, 0, 0}, {8192, 8192, 256, 0, 0}, {4096, 128, 4096, 0, 0},
	{4096, 256, 4096, 0, 0}, {4096, 512, 4096, 0, 0}, {128, 4096, 4096, 0, 0}, {256, 4096, 4096, 0, 0}, {512, 4096, 4096, 0, 0},
	{16384, 512, 512, 0, 0}, {512, 512, 16384, 0, 0},
};

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static float *matrix(int rows, int columns)
{
	const size_t count = (size_t)rows * (size_t)columns;
	float *x = malloc(count * sizeof(float));
	uint32_t seed = 1;
	for (size_t i = 0; x && i < count; i++)
		x[i] = (float)((seed = seed * 1664525 + 1013904223) >> 8) * 0x1p-23f - 1;
	return x;
}

static int ascending(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

/* CPU and GPU take turns, so that heat and other programs hit both. The first turn of each does not count. */
static bool measure(struct shape *s, c_sgemm *cpu)
{
	float *a = matrix(s->m, s->k), *b = matrix(s->k, s->n), *c = matrix(s->m, s->n);
	const struct gemm g = {.m = (size_t)s->m, .n = (size_t)s->n, .k = (size_t)s->k, .lda = (size_t)s->m, .ldb = (size_t)s->k,
		.ldc = (size_t)s->m, .alpha = 1, .beta = 0, .a = a, .b = b, .c = c};
	double t[2][RUNS + 1];
	bool good = a && b && c;
	for (int i = 0; good && i <= RUNS; i++) {
		const double begin = now();
		cpu(COLUMN_MAJOR, PLAIN, PLAIN, s->m, s->n, s->k, 1, a, s->m, b, s->k, 0, c, s->m);
		const double middle = now();
		good = gemm_run(&g) == g.n;
		t[0][i] = middle - begin, t[1][i] = now() - middle;
	}
	for (int i = 0; i < 2; i++)
		qsort(t[i] + 1, RUNS, sizeof(double), ascending);
	s->cpu = t[0][1 + RUNS / 2], s->gpu = t[1][1 + RUNS / 2];
	free(a), free(b), free(c);
	return good;
}

/* Least squares of the relative error for the four costs of the GPU, none below zero. */
static void fit(struct profile *p, const struct shape *list, int count)
{
	double x[MOST_SHAPES][COSTS], cost[COSTS] = {0};
	for (int i = 0; i < count; i++) {
		const double m = list[i].m, n = list[i].n, k = list[i].k, t = list[i].gpu;
		const double row[COSTS] = {1 / t, 4 * (m + n) * k / t, 4 * m * n / t, 2 * m * n * k / t};
		memcpy(x[i], row, sizeof(row));
	}
	for (int round = 0; round < 100000; round++)
		for (int c = 0; c < COSTS; c++) {
			double above = 0, below = 0;
			for (int i = 0; i < count; i++) {
				double rest = 1;
				for (int o = 0; o < COSTS; o++)
					rest -= o == c ? 0 : x[i][o] * cost[o];
				above += x[i][c] * rest, below += x[i][c] * x[i][c];
			}
			cost[c] = fmax(above / below, 0);
		}
	p->call_cost = cost[0], p->in_cost = cost[1], p->out_cost = cost[2], p->gpu_rate = 1 / fmax(cost[3], 1e-17);
}

/* The CPU counts with its best rate. The margin grows until every measured shape that goes to the GPU keeps the rule. */
static void choose(struct profile *p, const struct shape *list, int count)
{
	p->cpu_rate = 0;
	for (int i = 0; i < count; i++)
		p->cpu_rate = fmax(p->cpu_rate, 2.0 * list[i].m * list[i].n * list[i].k / list[i].cpu);
	for (p->margin = RULE; p->margin < 100; p->margin += 0.01) {
		bool kept = true;
		for (int i = 0; i < count; i++)
			kept = kept && (profile_saving(p, list[i].m, list[i].n, list[i].k) <= 0 || list[i].cpu >= RULE * list[i].gpu);
		if (kept)
			return;
	}
}

static bool write_profile(const struct profile *p)
{
	char path[4096], folder[4096];
	if (!profile_path(path, sizeof(path)))
		return false;
	strcpy(folder, path);
	for (char *slash = strchr(folder + 1, '/'); slash; slash = strchr(slash + 1, '/')) {
		*slash = 0;
		if (mkdir(folder, 0755) && errno != EEXIST)
			return perror(folder), false;
		*slash = '/';
	}
	FILE *f = fopen(path, "w");
	if (!f)
		return perror(path), false;
	fprintf(f, "# written by liftblas-calibrate, rates in flop/s, costs in s and s per byte\ndevice = %s\ncpu_rate = %.4g\ngpu_rate = %.4g\n"
	        "call_cost = %.4g\nin_cost = %.4g\nout_cost = %.4g\nstart_cost = %.4g\nmargin = %.2f\n",
	        p->device, p->cpu_rate, p->gpu_rate, p->call_cost, p->in_cost, p->out_cost, p->start_cost, p->margin);
	return fclose(f) == 0 && printf("# written to %s\n", path) > 0;
}

static c_sgemm *open_cpu_library(const char *name)
{
	static const char *const usual[] = {"libflexiblas.so.3", "libopenblas.so.0", "libopenblaso.so.0", "libopenblasp.so.0", "libblas.so.3"};
	void *library = name ? dlopen(name, RTLD_NOW) : NULL;
	for (size_t i = 0; !name && !library && i < sizeof(usual) / sizeof(usual[0]); i++)
		library = dlopen(name = usual[i], RTLD_NOW), name = library ? name : NULL;
	c_sgemm *f = library ? (c_sgemm *)dlsym(library, "cblas_sgemm") : NULL;
	if (!f)
		fprintf(stderr, "no cblas_sgemm in %s\n", name ? name : "any usual CPU library");
	return f;
}

static int usage(void)
{
	puts("liftblas-calibrate [-l LIBRARY] [-n] [-m LARGEST]\n"
	     "Measures the CPU library and the GPU and writes the profile for this computer.\n"
	     "  -l  the CPU library, by default the first of FlexiBLAS, OpenBLAS and libblas\n"
	     "  -n  measure and print only, with the decisions of the profile in use\n"
	     "  -m  leave out shapes with a side above this");
	return 2;
}

int main(int argc, char **argv)
{
	const char *library = NULL;
	bool only_print = false;
	int largest = 1 << 20, count = 0;
	for (int option; (option = getopt(argc, argv, "l:nm:")) != -1;) {
		if (option == 'l')
			library = optarg;
		else if (option == 'n')
			only_print = true;
		else if (option != 'm' || (largest = atoi(optarg)) < 256)
			return usage();
	}
	c_sgemm *cpu = open_cpu_library(library);
	if (!cpu || optind != argc)
		return cpu ? usage() : 1;
	struct profile p = *profile();
	const double begin = now();
	if (!gpu_start())
		return fputs("no usable GPU. LIFTBLAS_VERBOSE=1 tells why.\n", stderr), 1;
	const double start = now() - begin;
	for (int i = 0; i < MOST_SHAPES && shapes[i].m; i++)
		if (shapes[i].m <= largest && shapes[i].n <= largest && shapes[i].k <= largest)
			shapes[count++] = shapes[i];
	for (int i = 0; i < count; i++) {
		if (now() - begin > MOST_SECONDS)
			return fputs("too slow, stopped after 300 s. Try -m with a smaller side.\n", stderr), 1;
		if (!measure(&shapes[i], cpu))
			return fputs("a product failed on the GPU. LIFTBLAS_VERBOSE=1 tells why.\n", stderr), 1;
	}
	if (!only_print) {
		p.start_cost = start;
		snprintf(p.device, sizeof(p.device), "%s", gpu_name());
		fit(&p, shapes, count);
		choose(&p, shapes, count);
	}
	printf("# %s\n# start %.0f ms, median of %d turns\n%7s %7s %7s %10s %10s %10s %10s %7s %9s  %s\n", gpu_name(), start * 1e3, RUNS, "m", "n", "k",
	       "cpu ms", "gpu ms", "cpu GF/s", "gpu GF/s", "factor", "model ms", "goes to");
	bool kept = true;
	for (int i = 0; i < count; i++) {
		const struct shape *s = &shapes[i];
		const double gigaflop = 2e-9 * s->m * s->n * s->k;
		const bool gpu = profile_saving(&p, s->m, s->n, s->k) > 0;
		kept = kept && (!gpu || s->cpu >= RULE * s->gpu);
		printf("%7d %7d %7d %10.3f %10.3f %10.0f %10.0f %7.2f %9.3f  %s\n", s->m, s->n, s->k, s->cpu * 1e3, s->gpu * 1e3, gigaflop / s->cpu,
		       gigaflop / s->gpu, s->cpu / s->gpu, profile_gpu_time(&p, s->m, s->n, s->k) * 1e3, gpu ? "GPU" : "CPU");
	}
	printf("# longest job on the GPU: %.1f ms\n", gpu_longest_job() * 1e3);
	printf("# rule (at least %.1f times faster on the GPU, or it stays on the CPU): %s\n", RULE, kept ? "kept" : "BROKEN");
	return only_print ? !kept : !write_profile(&p);
}
