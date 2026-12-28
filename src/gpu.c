/* SPDX-License-Identifier: BSD-3-Clause */
/* FP32 products on the GPU. */
#include "jobs.h"
#include <math.h>

static const size_t DEPTH = 1024;              /* values of k that are packed at once */
static const size_t LEAST_DEPTH = 64, LEAST_COLUMNS = 256; /* with less memory than this the GPU is no use */
static const double PACK_FLOPS = 100;          /* packing one number takes about as long as this many operations */

struct pack_push { uint64_t src, dst, row_step, depth_step; uint32_t rows, used, depth, zero; };
struct multiply_push { uint64_t a, b, t; uint32_t depth, ld, first_column, start; };
_Static_assert(sizeof(struct pack_push) <= PUSH_BYTES && sizeof(struct multiply_push) <= PUSH_BYTES, "push constants");

static size_t round_up(size_t value, size_t step) { return (value + step - 1) / step * step; }
static size_t least(size_t a, size_t b) { return a < b ? a : b; }

struct plan { size_t rows, columns, depth; }; /* of one block, rounded up to whole tiles */

static size_t bytes_a(struct plan p) { return p.rows * p.depth * 4 + RESERVE; }
static size_t bytes_b(struct plan p) { return p.columns * p.depth * 4 + RESERVE; }
static size_t bytes_t(struct plan p) { return p.rows * p.columns * 4 + RESERVE; }

/* Fits a block into the memory limit. columns is 0 if there is no useful way. */
static struct plan make_plan(const struct product *q)
{
	const size_t taken = 3 * RESERVE, limit = memory_left() > taken ? memory_left() - taken : 0;
	const size_t step = device.k > 16 ? device.k : 16;
	struct plan p = {.rows = round_up(q->a.rows, device.height)};
	const size_t blocks = (q->depth + DEPTH - 1) / DEPTH;
	const size_t affordable = limit / 4 / (p.rows * 4) / step * step;
	p.depth = least(round_up((q->depth + blocks - 1) / blocks, step), affordable);
	if (p.depth < least(LEAST_DEPTH, round_up(q->depth, step)) || p.rows / device.height > device.most_groups)
		return p;
	const size_t whole = round_up(q->b.rows, device.width);
	const size_t most = least((limit - p.rows * p.depth * 4) / ((p.rows + p.depth) * 4), (size_t)device.most_groups * device.width);
	p.columns = least(whole, most / device.width * device.width);
	if (p.columns < whole && p.columns < LEAST_COLUMNS)
		p.columns = 0;
	return p;
}

static bool pack(VkPipeline pipeline, const struct buffer *from, const struct operand *o, size_t first_row, size_t rows,
                 size_t first, size_t used, size_t depth, const struct buffer *to, size_t width)
{
	const struct pack_push push = {
		.src = from->address + (first_row * o->row_step + first * o->depth_step) * 4, .dst = to->address,
		.row_step = o->row_step * 4, .depth_step = o->depth_step * 4,
		.rows = (uint32_t)rows, .used = (uint32_t)used, .depth = (uint32_t)depth};
	return dispatch(pipeline, &push, sizeof(push), (rows + width - 1) / width, (depth + 15) / 16, PACK_FLOPS * (double)rows * (double)used);
}

static bool multiply_block(size_t rows, size_t columns, size_t depth, bool start)
{
	const size_t tiles = columns / device.width;
	const double cost = 2.0 * (double)rows * (double)device.width * (double)depth;
	for (size_t first = 0; first < tiles;) {
		const double left = budget_left();
		const size_t fitting = left > cost ? (size_t)(left / cost) : 1, count = least(fitting, tiles - first);
		const struct multiply_push push = {.a = work[PACKED_A].address, .b = work[PACKED_B].address, .t = work[RESULT].address,
			.depth = (uint32_t)depth, .ld = (uint32_t)rows, .first_column = (uint32_t)first, .start = start};
		if (!dispatch(device.multiply, &push, sizeof(push), rows / device.height, count, cost * (double)count))
			return false;
		first += count;
	}
	return true;
}

static bool record_all(const struct product *q, struct plan p, size_t first_column, size_t columns)
{
	const size_t step = device.k > 16 ? device.k : 16, wide = round_up(columns, device.width);
	for (size_t first = 0; first < q->depth; first += p.depth) {
		const size_t used = least(p.depth, q->depth - first), depth = round_up(used, step);
		if (!pack(device.pack_rows, &source_a, &q->a, 0, q->a.rows, first, used, depth, &work[PACKED_A], device.height) ||
		    !pack(device.pack_columns, &source_b, &q->b, first_column, columns, first, used, depth, &work[PACKED_B], device.width) ||
		    !barrier_between_shaders() || !multiply_block(p.rows, wide, depth, first == 0) || !barrier_between_shaders())
			return false;
	}
	return barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT) && submit();
}

const float *gpu_multiply(const struct product *q, size_t first_column, size_t columns, size_t *ld)
{
	const struct plan p = make_plan(q);
	if (!p.columns || columns > p.columns)
		return NULL;
	const size_t need[WORK_BUFFERS] = {[PACKED_A] = bytes_a(p), [PACKED_B] = bytes_b(p), [RESULT] = bytes_t(p)};
	if (!reserve(need))
		return NULL;
	if (record_all(q, p, first_column, columns) && wait_for_all()) {
		*ld = p.rows;
		return work[RESULT].mapped;
	}
	drop_work();
	return NULL;
}

size_t gpu_columns(const struct product *q) { return make_plan(q).columns; }

static bool fits(const struct product *q) { return gpu_columns(q) != 0; }

/* One product with known result. A driver that computes nonsense must not reach the caller's data. */
static bool self_test(void)
{
	enum { ROWS = 97, COLUMNS = 67, INNER = 75 };
	static float a[INNER * ROWS], b[INNER * COLUMNS];
	uint32_t seed = 1;
	for (size_t i = 0; i < INNER * ROWS; i++)
		a[i] = (float)((seed = seed * 1664525 + 1013904223) >> 8) * 0x1p-23f - 1;
	for (size_t i = 0; i < INNER * COLUMNS; i++)
		b[i] = (float)((seed = seed * 1664525 + 1013904223) >> 8) * 0x1p-23f - 1;
	struct product q = {{a, ROWS, 1, ROWS}, {b, COLUMNS, INNER, 1}, INNER, sizeof(float)};
	size_t ld;
	bool good = open_operands(&q, fits);
	const float *t = good ? gpu_multiply(&q, 0, COLUMNS, &ld) : NULL;
	for (size_t j = 0; t && j < COLUMNS; j++)
		for (size_t i = 0; i < ROWS; i++) {
			double sum = 0, size = 0;
			for (size_t p = 0; p < INNER; p++) {
				const double x = (double)a[i + p * ROWS] * (double)b[p + j * INNER];
				sum += x, size += fabs(x);
			}
			good = good && fabs((double)t[i + j * ld] - sum) <= INNER * 0x1p-23 * size;
		}
	close_operands();
	if (!t || !good)
		say(1, "%s: %s, everything stays on the CPU", device.name, t ? "wrong result in the self test" : "the self test did not finish");
	return t && good;
}

bool gpu_start(void) { return jobs_start(self_test); }
bool gpu_begin(struct product *q) { return jobs_begin(q, fits); }
void gpu_end(void) { jobs_end(); }
