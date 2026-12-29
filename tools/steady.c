/* SPDX-License-Identifier: BSD-3-Clause */
/* steady LIBRARY single|double gpu|cpu N SECONDS: the same product of N x N normal numbers again and again, on the GPU or by the cblas_?gemm of
 * LIBRARY. Prints the rate of the products that began in the first 5 seconds and of those that ended in the last 20, and on Apple
 * computers the power of the whole computer. It ends by itself between two products. */
#include "liftblas.h"
#include <dlfcn.h>
#include <glob.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef void c_sgemm(int, int, int, int, int, int, float, const void *, int, const void *, int, float, void *, int);
typedef void c_dgemm(int, int, int, int, int, int, double, const void *, int, const void *, int, double, void *, int);
enum { COLUMN_MAJOR = 102, PLAIN = 111, BEGINNING = 5, END = 20 }; /* s */

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* A thread adds up the power that the kernel shows for the whole computer, four times a second in the last seconds of the run. */
struct power { double from, sum; int samples; atomic_bool stop; };

static bool power_file(char *path, size_t size)
{
	glob_t found;
	char label[128] = "";
	bool good = false;
	if (glob("/sys/class/hwmon/hwmon*/power*_label", 0, NULL, &found))
		return false;
	for (size_t i = 0; i < found.gl_pathc && !good; i++) {
		FILE *f = fopen(found.gl_pathv[i], "r");
		good = f && fgets(label, sizeof(label), f) && strstr(label, "Total System Power");
		if (good)
			snprintf(path, size, "%.*sinput", (int)(strlen(found.gl_pathv[i]) - strlen("label")), found.gl_pathv[i]);
		if (f)
			fclose(f);
	}
	globfree(&found);
	return good;
}

static void *watch(void *context)
{
	struct power *p = context;
	char path[512];
	long microwatts;
	if (!power_file(path, sizeof(path)))
		return NULL;
	for (; !atomic_load(&p->stop); usleep(250000)) {
		FILE *f = now() >= p->from ? fopen(path, "r") : NULL;
		if (f && fscanf(f, "%ld", &microwatts) == 1)
			p->sum += (double)microwatts * 1e-6, p->samples++;
		if (f)
			fclose(f);
	}
	return NULL;
}

struct matrix { void *data; size_t rows, bytes; uint64_t seed; };

static void fill(void *context, size_t begin, size_t end)
{
	const struct matrix *x = context;
	for (size_t j = begin; j < end; j++) {
		uint64_t state = (j + x->seed) * 0x9e3779b97f4a7c15u;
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

int main(int argc, char **argv)
{
	const bool twice = argc == 6 && !strcmp(argv[2], "double"), gpu = argc == 6 && !strcmp(argv[3], "gpu");
	const int n = argc == 6 ? atoi(argv[4]) : 0;
	const double seconds = argc == 6 ? atof(argv[5]) : 0;
	void *library = argc == 6 ? dlopen(argv[1], RTLD_NOW) : NULL, *cpu = library ? dlsym(library, twice ? "cblas_dgemm" : "cblas_sgemm") : NULL;
	if (n < 1 || n > 32768 || !(seconds >= BEGINNING + END) || !cpu)
		return fputs("steady LIBRARY single|double gpu|cpu N SECONDS, at least 25 of them\n", stderr), 2;
	setenv("LIFTBLAS", "force", 1); /* whatever the profile in use says */
	const size_t side = (size_t)n, bytes = twice ? sizeof(double) : sizeof(float), size = side * side * bytes;
	void *a = malloc(size), *b = malloc(size), *c = calloc(side * side, bytes);
	if (!a || !b || !c || (gpu && !gpu_start()))
		return fputs("no memory or no usable GPU\n", stderr), 1;
	parallel(side, size, fill, &(struct matrix){a, side, bytes, 1});
	parallel(side, size, fill, &(struct matrix){b, side, bytes, side + 1});
	const struct gemm g = {.bytes = bytes, .m = side, .n = side, .k = side, .lda = side, .ldb = side, .ldc = side, .alpha = 1, .a = a, .b = b, .c = c};
	const double begin = now(), flops = 2.0 * n * n * n;
	struct power power = {.from = begin + seconds - END};
	pthread_t watcher;
	const bool watched = pthread_create(&watcher, NULL, watch, &power) == 0;
	double done = begin, first = 0, last = 0, spent = 0;
	int products = 0, in_last = 0;
	bool good = true;
	while (good && done - begin < seconds) {
		if (gpu)
			good = gemm_run(&g) == side;
		else if (twice)
			((c_dgemm *)cpu)(COLUMN_MAJOR, PLAIN, PLAIN, n, n, n, 1, a, n, b, n, 0, c, n);
		else
			((c_sgemm *)cpu)(COLUMN_MAJOR, PLAIN, PLAIN, n, n, n, 1, a, n, b, n, 0, c, n);
		const bool early = done - begin < BEGINNING;
		spent = now() - done, done += spent, products++;
		if (early)
			first = products * flops / (done - begin);
		if (done - begin >= seconds - END)
			last += spent, in_last++;
	}
	atomic_store(&power.stop, true);
	if (watched)
		pthread_join(watcher, NULL);
	if (!good)
		return fputs("a product came back from the GPU. LIFTBLAS_VERBOSE=2 tells why.\n", stderr), 1;
	const double rate = in_last * flops / last, watts = power.samples ? power.sum / power.samples : 0;
	printf("%cGEMM, n = %d, %s, %d products in %.0f s: first %d s %.2f TFLOPS, last %d s %.2f TFLOPS", twice ? 'D' : 'S', n, gpu ? "GPU" : "CPU", products,
	       done - begin, BEGINNING, first * 1e-12, END, rate * 1e-12);
	if (watts > 0)
		printf(" with %.1f W for the whole computer, %.1f GFLOPS per watt", watts, rate * 1e-9 / watts);
	puts("");
	return 0;
}
