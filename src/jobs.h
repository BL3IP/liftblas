/* SPDX-License-Identifier: BSD-3-Clause */
/* What the products of both precisions share. All of it needs the lock that jobs_begin() takes. */
#ifndef LIFTBLAS_JOBS_H
#define LIFTBLAS_JOBS_H
#include "device.h"

/* Behind each working buffer. Lavapipe does the loads of a loop once more when the loop has already ended, so it reads one step
 * beyond the panel, and other compilers may do the same. A step is at most 32 x 32 numbers. */
#define RESERVE ((size_t)4096)

enum { PACKED_A, PACKED_B, DIGITS, SEGMENTS, RESULT, TABLES, WORK_BUFFERS, FIRST_SHARED = RESULT }; /* the CPU sees those from FIRST_SHARED on */
extern struct buffer work[WORK_BUFFERS];
extern struct buffer source_a, source_b;
extern struct device device;

typedef bool fits_function(const struct product *); /* is there enough memory for this product? */

bool jobs_start(bool (*self_test)(void));
bool jobs_begin(struct product *, fits_function *); /* q gets new steps if its data had to be copied */
void jobs_end(void);
bool open_operands(struct product *, fits_function *);
void close_operands(void);

size_t memory_left(void);                           /* of the limit, without copies of operands */
bool reserve(const size_t need[WORK_BUFFERS]);      /* bytes */

double budget_left(void);                           /* flop that still fit into the open job. Opens one. */
bool dispatch(VkPipeline, const void *push, uint32_t size, size_t x, size_t y, double flops);
bool barrier_between_shaders(void);
bool barrier_to_cpu(void);
bool submit(void);
bool wait_for_all(void);
unsigned long last_job(void);                       /* number of the last submitted job */
bool wait_for_job(unsigned long);                   /* and for all before it */
void drop_work(void);
#endif
