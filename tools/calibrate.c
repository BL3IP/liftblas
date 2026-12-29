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

typedef void c_sgemm(int, int, int, int, int, int, float, const void *, int, const void *, int, float, void *, int);
typedef void c_dgemm(int, int, int, int, int, int, double, const void *, int, const void *, int, double, void *, int);
enum { COLUMN_MAJOR = 102, PLAIN = 111, RUNS = 9, COSTS = 4, MOST_SHAPES = 32, MOST_SECONDS = 300,
       STRIDE = 37 }; /* a prime above MOST_SHAPES reaches every shape once */
static const double RULE = 1.1; /* the GPU gets nothing that it does not do faster by this factor */

struct shape { int m, n, k; double cpu, gpu; /* s, median */ };
static const struct shape shapes[MOST_SHAPES] = {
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

struct matrix { void *data; size_t rows, bytes; };

/* Random numbers with normal distribution and all digits that their type has: the work of DGEMM on the GPU depends on the data. */
static void fill(void *context, size_t begin, size_t end)
{
	const struct matrix *x = context;
	for (size_t j = begin; j < end; j++) {
		uint64_t state = (j + 1) * 0x9e3779b97f4a7c15u;
		for (size_t i = j * x->rows; i < (j + 1) * x->rows; i++) {
			double u[2];
			for (int p = 0; p < 2; p++) {
				state ^= state << 13, state ^= state >> 7, state ^= state << 17;
				u[p] = (double)((state >> 11) + 1) * 0x1p-53;
			}
			const double value = sqrt(-2 * log(u[0])) * cos(2 * M_PI * u[1]);
			if (x->bytes == sizeof(double))
				((double *)x->data)[i] = value;
			else
				((float *)x->data)[i] = (float)value;
		}
	}
}

static void *matrix(int rows, int columns, size_t bytes)
{
	struct matrix x = {malloc((size_t)rows * (size_t)columns * bytes), (size_t)rows, bytes};
	if (x.data)
		parallel((size_t)columns, (size_t)rows * (size_t)columns * bytes, fill, &x);
	return x.data;
}

static int ascending(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

/* CPU and GPU take turns, so that heat and other programs hit both. The first turn of each does not count. */
static bool measure(struct shape *s, size_t bytes, void *cpu)
{
	void *a = matrix(s->m, s->k, bytes), *b = matrix(s->k, s->n, bytes), *c = matrix(s->m, s->n, bytes);
	const struct gemm g = {.m = (size_t)s->m, .n = (size_t)s->n, .k = (size_t)s->k, .lda = (size_t)s->m, .ldb = (size_t)s->k,
		.ldc = (size_t)s->m, .bytes = bytes, .alpha = 1, .beta = 0, .a = a, .b = b, .c = c};
	double t[2][RUNS + 1];
	bool good = a && b && c;
	for (int i = 0; good && i <= RUNS; i++) {
		const double begin = now();
		if (bytes == sizeof(double))
			((c_dgemm *)cpu)(COLUMN_MAJOR, PLAIN, PLAIN, s->m, s->n, s->k, 1, a, s->m, b, s->k, 0, c, s->m);
		else
			((c_sgemm *)cpu)(COLUMN_MAJOR, PLAIN, PLAIN, s->m, s->n, s->k, 1, a, s->m, b, s->k, 0, c, s->m);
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
static void fit(struct rates *p, size_t bytes, const struct shape *list, int count)
{
	double x[MOST_SHAPES][COSTS], cost[COSTS] = {0};
	for (int i = 0; i < count; i++) {
		const double m = list[i].m, n = list[i].n, k = list[i].k, t = list[i].gpu;
		const double row[COSTS] = {1 / t, (double)bytes * (m + n) * k / t, (double)bytes * m * n / t, 2 * m * n * k / t};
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
static void choose(struct rates *p, size_t bytes, const struct shape *list, int count)
{
	p->cpu_rate = 0;
	for (int i = 0; i < count; i++)
		p->cpu_rate = fmax(p->cpu_rate, 2.0 * list[i].m * list[i].n * list[i].k / list[i].cpu);
	for (p->margin = RULE; p->margin < 100; p->margin += 0.01) {
		bool kept = true;
		for (int i = 0; i < count; i++)
			kept = kept && (profile_saving(p, (double)bytes, list[i].m, list[i].n, list[i].k) <= 0 || list[i].cpu >= RULE * list[i].gpu);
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
	fprintf(f, "# written by liftblas-calibrate, rates in flop/s, costs in s and s per byte\ndevice = %s\nstart_cost = %.4g\n", p->device, p->start_cost);
	const struct { const char *prefix; const struct rates *r; } parts[] = {{"", &p->single}, {"double_", &p->twice}};
	for (int i = 0; i < 2 && parts[i].r->cpu_rate > 0; i++) {
		const char *t = parts[i].prefix;
		const struct rates *r = parts[i].r;
		fprintf(f, "%scpu_rate = %.4g\n%sgpu_rate = %.4g\n%scall_cost = %.4g\n%sin_cost = %.4g\n%sout_cost = %.4g\n%smargin = %.2f\n", t, r->cpu_rate, t,
		        r->gpu_rate, t, r->call_cost, t, r->in_cost, t, r->out_cost, t, r->margin);
	}
	return fclose(f) == 0 && printf("# written to %s\n", path) > 0;
}

static void *open_cpu_library(const char *name)
{
	static const char *const usual[] = {"libflexiblas.so.3", "libopenblas.so.0", "libopenblaso.so.0", "libopenblasp.so.0", "libblas.so.3"};
	void *library = name ? dlopen(name, RTLD_NOW) : NULL;
	for (size_t i = 0; !name && !library && i < sizeof(usual) / sizeof(usual[0]); i++)
		library = dlopen(usual[i], RTLD_NOW);
	return library;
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

/* Measures the shapes for one precision, finds the rates unless they are only to be looked at, and prints both. false: the rule is
 * broken, or it did not work. */
static bool calibrate(struct rates *r, size_t bytes, void *cpu, int largest, bool only_print, double begin)
{
	struct shape list[MOST_SHAPES];
	int count = 0;
	for (int i = 0; i < MOST_SHAPES && shapes[i].m; i++)
		if (shapes[i].m <= largest && shapes[i].n <= largest && shapes[i].k <= largest)
			list[count++] = shapes[i];
	for (int i = 0; i < count; i++) { /* large and small ones mixed: the GPU gets slower while it warms up */
		if (now() - begin > MOST_SECONDS)
			return fputs("too slow, stopped after 300 s. Try -m with a smaller side.\n", stderr), false;
		if (!measure(&list[i * STRIDE % count], bytes, cpu))
			return fputs("a product failed on the GPU. LIFTBLAS_VERBOSE=1 tells why.\n", stderr), false;
	}
	if (!only_print) {
		fit(r, bytes, list, count);
		choose(r, bytes, list, count);
	}
	printf("# %cGEMM, median of %d turns\n%7s %7s %7s %10s %10s %10s %10s %7s %9s  %s\n", bytes == sizeof(double) ? 'D' : 'S', RUNS, "m", "n", "k", "cpu ms",
	       "gpu ms", "cpu GF/s", "gpu GF/s", "factor", "model ms", "goes to");
	const bool known = r->cpu_rate > 0;
	bool kept = true;
	for (int i = 0; i < count; i++) {
		const struct shape *s = &list[i];
		char model[32] = "-";
		const double gigaflop = 2e-9 * s->m * s->n * s->k;
		const bool gpu = profile_saving(r, (double)bytes, s->m, s->n, s->k) > 0;
		kept = kept && (!gpu || s->cpu >= RULE * s->gpu);
		if (known)
			snprintf(model, sizeof(model), "%.3f", profile_gpu_time(r, (double)bytes, s->m, s->n, s->k) * 1e3);
		printf("%7d %7d %7d %10.3f %10.3f %10.0f %10.0f %7.2f %9s  %s\n", s->m, s->n, s->k, s->cpu * 1e3, s->gpu * 1e3, gigaflop / s->cpu,
		       gigaflop / s->gpu, s->cpu / s->gpu, model, gpu ? "GPU" : "CPU");
	}
	if (!known)
		puts("# the profile in use has no numbers for these products, so all of them stay on the CPU");
	printf("# rule (at least %.1f times faster on the GPU, or it stays on the CPU): %s\n", RULE, kept ? "kept" : "BROKEN");
	return kept || !only_print;
}

int main(int argc, char **argv)
{
	const char *library = NULL;
	bool only_print = false;
	int largest = 1 << 20;
	for (int option; (option = getopt(argc, argv, "l:nm:")) != -1;) {
		if (option == 'l')
			library = optarg;
		else if (option == 'n')
			only_print = true;
		else if (option != 'm' || (largest = atoi(optarg)) < 256)
			return usage();
	}
	void *cpu = open_cpu_library(library), *single = cpu ? dlsym(cpu, "cblas_sgemm") : NULL, *twice = cpu ? dlsym(cpu, "cblas_dgemm") : NULL;
	if (optind != argc)
		return usage();
	if (!single || !twice)
		return fprintf(stderr, "no cblas_sgemm and cblas_dgemm in %s\n", library ? library : "any usual CPU library"), 1;
	setenv("LIFTBLAS", "force", 1); /* measure also what the profile in use keeps on the CPU */
	struct profile p = *profile();
	const double begin = now();
	if (!gpu_start())
		return fputs("no usable GPU. LIFTBLAS_VERBOSE=1 tells why.\n", stderr), 1;
	const double start = now() - begin;
	printf("# %s\n# start %.0f ms\n", gpu_name(), start * 1e3);
	if (!only_print) {
		p.start_cost = start;
		snprintf(p.device, sizeof(p.device), "%s", gpu_name());
	}
	if (!calibrate(&p.single, sizeof(float), single, largest, only_print, begin))
		return 1;
	struct shape first = {256, 256, 256, 0, 0};
	const bool works = measure(&first, sizeof(double), twice), good = !works || calibrate(&p.twice, sizeof(double), twice, largest, only_print, begin);
	if (!works)
		puts("# DGEMM does not work on this GPU, it stays on the CPU");
	else if (!good && !only_print)
		puts("# DGEMM could not be measured, it stays on the CPU. The numbers of SGEMM are kept.");
	if (!works || (!good && !only_print))
		p.twice = (struct rates){0};
	printf("# longest job on the GPU: %.1f ms\n", gpu_longest_job() * 1e3);
	const bool written = only_print || write_profile(&p);
	return !good || !written;
}
