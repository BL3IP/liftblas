/* SPDX-License-Identifier: BSD-3-Clause */
/* Products on the GPU. The GPU reads A and B and writes only into memory that belongs to this file. So whatever goes wrong,
 * the caller's C is as it was, and buffers that a lost or late job may still use are simply never freed. */
#define _GNU_SOURCE
#include "device.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const size_t DEPTH = 1024;              /* values of k that are packed at once */
static const size_t LEAST_DEPTH = 64, LEAST_COLUMNS = 256; /* with less memory than this the GPU is no use */
static const double SUBMISSION_SECONDS = 0.010; /* other programs, the desktop above all, use the same GPU */
static const double FIRST_RATE = 5e10;         /* flop/s, a low guess for the first submission of a process */
static const double PACK_FLOPS = 100;          /* packing one number takes about as long as this many operations */

/* Behind each working buffer. Lavapipe does the loads of a loop once more when the loop has already ended, so it reads one step
 * beyond the panel, and other compilers may do the same. A step is at most 32 x 32 numbers. */
static const size_t RESERVE = 4096;

enum state { UNTOUCHED, STARTING, READY, DEAD };
static _Atomic int state = UNTOUCHED;
static atomic_bool closing; /* the process ends: no new work, but what is running is still waited for */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER; /* for everything below */
static struct device device;
static struct buffer packed_a, packed_b, result;   /* kept from call to call */
static struct buffer source_a, source_b;           /* of the running call: imported, or a copy */
static size_t copied;                              /* bytes of these copies, they count for the memory limit */
static double rate, last_done, longest;
static int open_slot = -1;

struct pack_push { uint64_t src, dst, row_step, depth_step; uint32_t rows, used, depth, zero; };
struct multiply_push { uint64_t a, b, t; uint32_t depth, ld, first_column, start; };
_Static_assert(sizeof(struct pack_push) <= PUSH_BYTES && sizeof(struct multiply_push) <= PUSH_BYTES, "push constants");

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static size_t round_up(size_t value, size_t step) { return (value + step - 1) / step * step; }
static size_t least(size_t a, size_t b) { return a < b ? a : b; }

/* ---- fork and exit ---- */

/* Vulkan does not survive fork(). A child that inherits a started GPU uses the CPU. One that does not may start its own. */
static void after_fork(void)
{
	pthread_mutex_init(&lock, NULL);
	if (atomic_load(&state) != UNTOUCHED)
		atomic_store(&state, DEAD);
}

__attribute__((constructor)) static void watch_fork(void) { pthread_atfork(NULL, NULL, after_fork); }

/* Runs before the driver's own clean-up. Later calls, from destructors for example, use the CPU. Another thread may be in a
 * product: it stops after the jobs that it has submitted. The lock is given back, because threads that wait for it must go on.
 * The wait has an end, because exit() may have been called by a signal handler of the very thread that holds the lock. */
static void before_exit(void)
{
	const struct timespec pause = {0, 1000000};
	atomic_store(&closing, true);
	for (unsigned ms = 0; ms < config()->timeout_ms + 1000; ms++) {
		if (pthread_mutex_trylock(&lock) == 0) {
			pthread_mutex_unlock(&lock);
			return;
		}
		nanosleep(&pause, NULL);
	}
}

/* ---- submissions ---- */

static bool lost(VkResult r, const char *what)
{
	say(1, "%s failed (%d), the GPU is not used any more by this process", what, r);
	atomic_store(&state, DEAD);
	return false;
}

static bool wait_for(struct slot *s)
{
	if (!s->busy)
		return true;
	const bool early = vkGetFenceStatus(device.handle, s->fence) == VK_NOT_READY;
	const VkResult r = vkWaitForFences(device.handle, 1, &s->fence, VK_TRUE, (uint64_t)config()->timeout_ms * 1000000);
	if (r != VK_SUCCESS)
		return lost(r, r == VK_TIMEOUT ? "waiting in time" : "waiting");
	const double done = now(), begin = s->submitted > last_done ? s->submitted : last_done;
	if (early && done > begin) { /* else it finished long ago and the time says nothing */
		const double seen = s->flops / (done - begin);
		longest = fmax(longest, done - begin);
		rate = fmin(fmax(seen, rate / 2), rate * 2);
	}
	last_done = done;
	s->busy = false;
	return true;
}

static struct slot *oldest_slot(void)
{
	struct slot *oldest = &device.slots[0];
	for (int i = 1; i < SLOTS; i++)
		if (device.slots[i].submitted < oldest->submitted)
			oldest = &device.slots[i];
	return oldest;
}

/* In the order of submission. Otherwise a wait takes the time of older jobs for its own, and the next jobs get the wrong length. */
static bool wait_for_all(void)
{
	bool good = true;
	const long oldest = oldest_slot() - device.slots;
	for (int i = 0; i < SLOTS; i++)
		good = good && wait_for(&device.slots[(oldest + i) % SLOTS]);
	return good;
}

static VkCommandBuffer commands(void)
{
	if (atomic_load(&closing))
		return NULL;
	if (open_slot >= 0)
		return device.slots[open_slot].commands;
	struct slot *s = oldest_slot();
	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
	if (!wait_for(s) || vkResetFences(device.handle, 1, &s->fence) != VK_SUCCESS || vkBeginCommandBuffer(s->commands, &begin) != VK_SUCCESS)
		return NULL;
	s->flops = 0;
	open_slot = (int)(s - device.slots);
	return s->commands;
}

static bool submit(void)
{
	if (open_slot < 0)
		return true;
	struct slot *s = &device.slots[open_slot];
	open_slot = -1;
	const VkSubmitInfo info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &s->commands};
	if (vkEndCommandBuffer(s->commands) != VK_SUCCESS)
		return false;
	s->submitted = now();
	const VkResult r = vkQueueSubmit(device.queue, 1, &info, s->fence);
	if (r == VK_ERROR_DEVICE_LOST)
		return lost(r, "submitting");
	s->busy = r == VK_SUCCESS;
	return s->busy;
}

static double budget(void) { return rate * SUBMISSION_SECONDS; }

static bool dispatch(VkPipeline pipeline, const void *push, uint32_t size, size_t x, size_t y, double flops)
{
	VkCommandBuffer c = commands();
	if (!c)
		return false;
	vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
	vkCmdPushConstants(c, device.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, push);
	vkCmdDispatch(c, (uint32_t)x, (uint32_t)y, 1);
	device.slots[open_slot].flops += flops;
	return device.slots[open_slot].flops < budget() || submit();
}

static bool barrier(VkPipelineStageFlags stage, VkAccessFlags access)
{
	const VkMemoryBarrier all = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
	VkCommandBuffer c = commands();
	if (c)
		vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, stage, 0, 1, &all, 0, NULL, 0, NULL);
	return c != NULL;
}

static bool barrier_between_shaders(void)
{
	return barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

/* ---- one product ---- */

struct plan { size_t rows, columns, depth; }; /* of one block, rounded up to whole tiles */

static size_t bytes_a(struct plan p) { return p.rows * p.depth * 4 + RESERVE; }
static size_t bytes_b(struct plan p) { return p.columns * p.depth * 4 + RESERVE; }
static size_t bytes_t(struct plan p) { return p.rows * p.columns * 4 + RESERVE; }

/* Fits a block into the memory limit. columns is 0 if there is no useful way. */
static struct plan make_plan(const struct product *q)
{
	const size_t taken = copied + 3 * RESERVE, limit = config()->max_memory > taken ? config()->max_memory - taken : 0;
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

static bool reserve(struct buffer *b, size_t size, enum place place)
{
	if (b->size >= size)
		return true;
	buffer_destroy(&device, b);
	return buffer_create(&device, b, size, place);
}

static size_t larger(size_t a, size_t b) { return a > b ? a : b; }

/* Gives back what earlier calls of another shape left behind, if it does not fit beside the new need. */
static void make_room(size_t a, size_t b, size_t t)
{
	if (larger(packed_a.size, a) + larger(packed_b.size, b) + larger(result.size, t) + copied <= config()->max_memory)
		return;
	buffer_destroy(&device, &packed_a);
	buffer_destroy(&device, &packed_b);
	buffer_destroy(&device, &result);
}

static bool reserve_all(struct plan p)
{
	make_room(bytes_a(p), bytes_b(p), bytes_t(p));
	return reserve(&packed_a, bytes_a(p), PLACE_GPU) && reserve(&packed_b, bytes_b(p), PLACE_GPU) &&
	       reserve(&result, bytes_t(p), PLACE_SHARED);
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
		if (!commands())
			return false;
		const double left = budget() - device.slots[open_slot].flops;
		const size_t fitting = left > cost ? (size_t)(left / cost) : 1, count = least(fitting, tiles - first);
		const struct multiply_push push = {.a = packed_a.address, .b = packed_b.address, .t = result.address,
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
		if (!pack(device.pack_rows, &source_a, &q->a, 0, q->a.rows, first, used, depth, &packed_a, device.height) ||
		    !pack(device.pack_columns, &source_b, &q->b, first_column, columns, first, used, depth, &packed_b, device.width) ||
		    !barrier_between_shaders() || !multiply_block(p.rows, wide, depth, first == 0) || !barrier_between_shaders())
			return false;
	}
	return barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT) && submit();
}

/* After an error: a command buffer that is still open is dropped, the submitted ones are waited for. */
static void drop_work(void)
{
	if (open_slot >= 0)
		vkEndCommandBuffer(device.slots[open_slot].commands);
	open_slot = -1;
	if (atomic_load(&state) != DEAD)
		wait_for_all();
}

const float *gpu_multiply(const struct product *q, size_t first_column, size_t columns, size_t *ld)
{
	const struct plan p = make_plan(q);
	if (!p.columns || columns > p.columns)
		return NULL;
	if (!reserve_all(p)) {
		say(1, "not enough GPU memory");
		return NULL;
	}
	if (record_all(q, p, first_column, columns) && wait_for_all()) {
		*ld = p.rows;
		return result.mapped;
	}
	drop_work();
	return NULL;
}

size_t gpu_columns(const struct product *q) { return make_plan(q).columns; }

/* ---- operands ---- */

struct copy { const float *from; float *to; size_t step, length; };

static void copy_lines(void *context, size_t begin, size_t end)
{
	const struct copy *c = context;
	for (size_t i = begin; i < end; i++)
		memcpy(c->to + i * c->length, c->from + i * c->step, c->length * 4);
}

/* Memory that the GPU cannot see, such as a file opened for reading only, is copied without its gaps. Not if the memory limit
 * then leaves too little for the product itself. */
static bool copy_operand(struct buffer *b, struct operand *o, const struct product *q)
{
	const size_t depth = q->depth;
	const bool by_row = o->row_step == 1;
	const size_t lines = by_row ? depth : o->rows, length = by_row ? o->rows : depth;
	if (lines > (config()->max_memory - copied) / 4 / length)
		return false;
	copied += lines * length * 4;
	if (!gpu_columns(q))
		return false;
	make_room(0, 0, 0);
	if (!buffer_create(&device, b, lines * length * 4, PLACE_SHARED))
		return false;
	struct copy c = {o->data, b->mapped, by_row ? o->depth_step : o->row_step, length};
	parallel(lines, lines * length * 4, copy_lines, &c);
	*(by_row ? &o->depth_step : &o->row_step) = length;
	return true;
}

static bool open_operand(struct buffer *b, struct operand *o, const struct product *q)
{
	const size_t numbers = (o->rows - 1) * o->row_step + (q->depth - 1) * o->depth_step + 1;
	return buffer_import(&device, b, o->data, numbers * 4) || copy_operand(b, o, q);
}

static void close_operands(void)
{
	if (atomic_load(&state) == DEAD)
		return; /* a job may still read them */
	buffer_destroy(&device, &source_a);
	buffer_destroy(&device, &source_b);
	copied = 0;
}

/* ---- start ---- */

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
	struct product q = {{a, ROWS, 1, ROWS}, {b, COLUMNS, INNER, 1}, INNER};
	size_t ld;
	bool good = open_operand(&source_a, &q.a, &q) && open_operand(&source_b, &q.b, &q);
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

/* Only the main thread starts Vulkan. The driver registers exit handlers until the very end of its start, and they run before any of
 * ours that is older. So if main() returned while another thread is starting Vulkan, the driver would be taken down in the middle, and
 * the program would crash. In the main thread that cannot happen. Until then other threads use the CPU.
 * They never wait for the start: it needs the lock of the dynamic loader, and a thread that runs the constructor of a library holds that
 * one. So the start does not take our lock either. Nobody else touches the GPU before the state is READY. */
static bool may_start(void) { return gettid() == getpid(); }

bool gpu_start(void)
{
	const int seen = atomic_load(&state);
	if (seen != UNTOUCHED || atomic_load(&closing) || !may_start())
		return seen == READY && !atomic_load(&closing);
	atomic_store(&state, STARTING);
	const double begin = now();
	rate = FIRST_RATE;
	const bool good = device_open(&device) && self_test() && atexit(before_exit) == 0; /* runs before the driver's own handlers */
	int expected = STARTING; /* or DEAD after an error in the self test */
	atomic_compare_exchange_strong(&state, &expected, good ? READY : DEAD);
	if (good)
		say(1, "%s, started in %.0f ms", device.name, (now() - begin) * 1e3);
	return atomic_load(&state) == READY;
}

double gpu_longest_job(void) { return longest; }
const char *gpu_name(void) { return device.name; }

/* Waits for its turn, but not for ever: the driver may load a part of itself during the other thread's product, and wait for the
 * loader lock that this thread holds, because it runs the constructor of a library. */
static bool take_turn(void)
{
	struct timespec until;
	clock_gettime(CLOCK_MONOTONIC, &until);
	until.tv_sec += config()->timeout_ms / 1000;
	until.tv_nsec += (long)(config()->timeout_ms % 1000) * 1000000;
	until.tv_sec += until.tv_nsec / 1000000000;
	until.tv_nsec %= 1000000000;
	return pthread_mutex_clocklock(&lock, CLOCK_MONOTONIC, &until) == 0;
}

/* q gets new steps if its data had to be copied. */
bool gpu_begin(struct product *q)
{
	if (!take_turn()) {
		say(1, "the GPU was busy for too long, the CPU does this product");
		return false;
	}
	if (atomic_load(&state) == READY && !atomic_load(&closing) && gpu_columns(q)) {
		if (open_operand(&source_a, &q->a, q) && open_operand(&source_b, &q->b, q))
			return true;
		say(1, "A or B can neither be seen by the GPU nor be copied");
		close_operands();
	}
	pthread_mutex_unlock(&lock);
	return false;
}

void gpu_end(void)
{
	close_operands();
	pthread_mutex_unlock(&lock);
}
