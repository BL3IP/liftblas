/* SPDX-License-Identifier: BSD-3-Clause */
/* Internal interface. Nothing here is exported from the library. */
#ifndef __linux__
#error "LiftBLAS is for Linux only. Its tests must not run on the GPU of a Mac under macOS: they are suspected of a kernel panic there."
#endif
#ifndef LIFTBLAS_H
#define LIFTBLAS_H
#include <fenv.h>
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
struct rates {
	double cpu_rate;      /* flop/s of the CPU library */
	double gpu_rate;      /* flop/s of the GPU on packed operands */
	double call_cost;     /* s per call */
	double in_cost;       /* s per byte of A and B */
	double out_cost;      /* s per byte of C */
	double margin;        /* by this factor the GPU must win */
};
struct profile {
	char device[256];     /* name and driver version of the GPU it was measured on */
	double start_cost;    /* s for the first use of the GPU in a process */
	struct rates single, twice; /* SGEMM, and DGEMM with USUAL_PLANES planes. cpu_rate 0: not measured, the CPU does them all */
};
enum { USUAL_PLANES = 16 };
const struct profile *profile(void);
bool profile_fits(const char *device);      /* called once the GPU is known */
bool profile_path(char *path, size_t size); /* where the file is or should be */
double profile_gpu_time(const struct rates *, double bytes, double m, double n, double k); /* s, for numbers of so many bytes */
double profile_saving(const struct rates *, double bytes, double m, double n, double k);   /* s, negative if the CPU is the better place */
uint32_t profile_planes(const struct rates *, double m, double n, double k);               /* the most with which DGEMM still wins */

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

/* gpu64.c: the same for FP64. Each line, a row of A or a column of B, gets a power of two of its own. */
struct facts {                              /* about a line, from the scan. Norms are in units of 2^(most - 1023) and never too small */
	uint32_t most;                      /* largest exponent field */
	float n1, n2;                       /* sum of the sizes and of their squares */
	uint32_t nonzero;                   /* how many numbers are not 0 */
	uint32_t least;                     /* smallest exponent field of these */
	uint32_t lowest;                    /* the last digits of all these are multiples of 2^(lowest - 1075) */
	uint32_t unused[2];
	uint32_t at_least[32];              /* numbers with an exponent field of at least most - t, without subnormal ones */
};
enum { MOST_PLANES = 28 };
extern const uint16_t moduli[MOST_PLANES];
typedef void finish_function(void *context, const double *t, size_t ld, size_t first_column, size_t columns);
bool gpu64_begin(struct product *);         /* as gpu_begin() */
const struct facts *gpu64_scan(const struct product *);  /* the rows of A, then the columns of B. NULL: failed */
int32_t *gpu64_scales(void);                /* where the exponents of the powers of two go, in the same order */
size_t gpu64_multiply(const struct product *, uint32_t planes, finish_function *, void *context); /* number of columns that finish() got */

/* rule.c: scales and the smallest number of planes, at most most, so that no entry of T is further from A * B than
 * 2 * 2^-53 |A| |B|. 0: the CPU must do the product. */
uint32_t rule_planes(const struct facts *, size_t rows, size_t columns, size_t depth, uint32_t most, int32_t *scales);

/* gemm.c: C = alpha op(A) op(B) + beta C, column-major. bytes: of one number, 4 for SGEMM and 8 for DGEMM. */
struct gemm {
	bool transposed_a, transposed_b;
	size_t bytes, m, n, k, lda, ldb, ldc;
	double alpha, beta;
	const void *a, *b;
	void *c;
	const fenv_t *environment; /* rounding and treatment of subnormal numbers for C = beta C + alpha T. NULL: as they are */
};
struct gemm gemm_columns(const struct gemm *, size_t first, size_t count); /* the same product for some columns of op(B) and C only */
bool gemm_wanted(const struct gemm *);      /* is the GPU the better place? */
size_t gemm_run(const struct gemm *);       /* number of finished columns of C, from the left. The others are untouched. It clears the
                                             * flags of floating-point exceptions and leaves only those of C = beta C + alpha T. */
void gemm_summary(void);
#endif
