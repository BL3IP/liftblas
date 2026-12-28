/* SPDX-License-Identifier: BSD-3-Clause */
/* Internal interface. Nothing here is exported from the library. */
#ifndef __linux__
#error "LiftBLAS is for Linux only. Its tests must not run on the GPU of a Mac under macOS: they are suspected of a kernel panic there."
#endif
#ifndef LIFTBLAS_H
#define LIFTBLAS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* config.c: environment variables, read once */
enum mode { MODE_OFF, MODE_AUTO, MODE_FORCE };
struct config {
	enum mode mode;
	int verbose;          /* 0: silent, 1: summary at exit and reasons, 2: every offloaded call */
	size_t max_memory;    /* bytes of GPU memory that this library may own */
	unsigned timeout_ms;  /* longest wait for one submission */
	double min_size;      /* cube root of m * n * k: smaller calls stay on the CPU */
	const char *profile;  /* file written by liftblas-calibrate, or NULL */
};
const struct config *config(void);
double read_number(const char *text, char **end); /* with a decimal point, whatever the locale of the program */
void say(int level, const char *format, ...) __attribute__((format(printf, 2, 3)));

/* profile.c: what the CPU and the GPU need for a product, and so which one gets it */
struct profile {
	char device[256];     /* name and driver version of the GPU it was measured on */
	double cpu_rate;      /* flop/s of the CPU library */
	double gpu_rate;      /* flop/s of the GPU on packed operands */
	double call_cost;     /* s per call */
	double in_cost;       /* s per byte of A and B */
	double out_cost;      /* s per byte of C */
	double start_cost;    /* s for the first use of the GPU in a process */
	double margin;        /* by this factor the GPU must win */
};
const struct profile *profile(void);
bool profile_fits(const char *device);      /* called once the GPU is known */
bool profile_path(char *path, size_t size); /* where the file is or should be */
double profile_gpu_time(const struct profile *, double m, double n, double k); /* s */
double profile_saving(const struct profile *, double m, double n, double k); /* s, negative if the CPU is the better place */

/* threads.c: work on the caller's thread and helpers that live only for this call */
void parallel(size_t count, size_t bytes, void (*work)(void *context, size_t begin, size_t end), void *context);

/* gpu.c, jobs.c: T = A * B. Element (i, p) of A is at a.data[i * a.row_step + p * a.depth_step].
 * Element (p, j) of B is at b.data[j * b.row_step + p * b.depth_step]. */
struct operand { const void *data; size_t rows, row_step, depth_step; };
struct product { struct operand a, b; size_t depth, bytes; /* of one number */ };
bool gpu_start(void);                       /* false: no usable GPU in this process, or not yet: only the main thread starts it */
bool gpu_begin(struct product *);           /* takes the GPU and makes A and B visible to it. false: use the CPU, nothing to end */
size_t gpu_columns(const struct product *); /* how many columns of T fit into memory at once, 0: none */
const float *gpu_multiply(const struct product *, size_t first_column, size_t columns, size_t *ld); /* NULL: failed */
void gpu_end(void);
const char *gpu_name(void);
double gpu_longest_job(void);               /* s */

/* gemm.c: C = alpha op(A) op(B) + beta C, column-major */
struct gemm {
	bool transposed_a, transposed_b;
	size_t m, n, k, lda, ldb, ldc;
	float alpha, beta;
	const float *a, *b;
	float *c;
};
bool gemm_wanted(const struct gemm *);      /* is the GPU the better place? */
size_t gemm_run(const struct gemm *);       /* number of finished columns of C, from the left. The others are untouched. */
void gemm_summary(void);
#endif
