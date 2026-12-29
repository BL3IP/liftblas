/* SPDX-License-Identifier: BSD-3-Clause */
/* The jobs of the GPU, one after the other, and the memory that they use. The GPU reads A and B and writes only into memory that
 * belongs to this file. So whatever goes wrong, the caller's C is as it was, and buffers that a lost or late job may still use are
 * simply never freed. */
#define _GNU_SOURCE
#include "jobs.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const double SUBMISSION_SECONDS = 0.010; /* other programs, the desktop above all, use the same GPU */
static const double FIRST_RATE = 5e10;         /* flop/s, a low guess for the first submission of a process */

enum state { UNTOUCHED, STARTING, READY, DEAD };
static _Atomic int state = UNTOUCHED;
static atomic_bool closing; /* the process ends: no new work, but what is running is still waited for */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER; /* for everything below */
struct device device;
struct buffer work[WORK_BUFFERS];                  /* kept from call to call */
struct buffer source_a, source_b;                  /* of the running call: imported, or a copy */
static size_t copied;                              /* bytes of these copies, they count for the memory limit */
static double rate, last_done, longest;
static int open_slot = -1;
static unsigned long jobs;                         /* submitted so far */

static double now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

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
bool wait_for_job(unsigned long number)
{
	bool good = true;
	const long oldest = oldest_slot() - device.slots;
	for (int i = 0; i < SLOTS && good; i++) {
		struct slot *s = &device.slots[(oldest + i) % SLOTS];
		good = s->number > number || wait_for(s);
	}
	return good;
}

unsigned long last_job(void) { return jobs; }
bool wait_for_all(void) { return wait_for_job(jobs); }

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

bool submit(void)
{
	if (open_slot < 0)
		return true;
	struct slot *s = &device.slots[open_slot];
	open_slot = -1;
	const VkSubmitInfo info = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &s->commands};
	if (vkEndCommandBuffer(s->commands) != VK_SUCCESS)
		return false;
	s->submitted = now();
	s->number = ++jobs;
	const VkResult r = vkQueueSubmit(device.queue, 1, &info, s->fence);
	if (r == VK_ERROR_DEVICE_LOST)
		return lost(r, "submitting");
	s->busy = r == VK_SUCCESS;
	return s->busy;
}

static double budget(void) { return rate * SUBMISSION_SECONDS; }
double budget_left(void) { return commands() ? budget() - device.slots[open_slot].flops : 0; }

bool dispatch(VkPipeline pipeline, const void *push, uint32_t size, size_t x, size_t y, double flops)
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

bool barrier_between_shaders(void)
{
	return barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

bool barrier_to_cpu(void) { return barrier(VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT); }

/* After an error: a command buffer that is still open is dropped, the submitted ones are waited for. */
void drop_work(void)
{
	if (open_slot >= 0)
		vkEndCommandBuffer(device.slots[open_slot].commands);
	open_slot = -1;
	if (atomic_load(&state) != DEAD)
		wait_for_all();
}

/* ---- memory ---- */

size_t memory_left(void) { return config()->max_memory > copied ? config()->max_memory - copied : 0; }

/* What earlier calls of another shape left behind is given back, if it does not fit beside the new need. What is not larger than
 * the need stays: it may hold something. */
static void make_room(const size_t need[WORK_BUFFERS])
{
	size_t sum = 0;
	for (int i = 0; i < WORK_BUFFERS; i++)
		sum += work[i].size > need[i] ? work[i].size : need[i];
	for (int i = 0; i < WORK_BUFFERS && sum > memory_left(); i++)
		if (work[i].size > need[i])
			buffer_destroy(&device, &work[i]);
}

bool reserve(const size_t need[WORK_BUFFERS])
{
	make_room(need);
	for (int i = 0; i < WORK_BUFFERS; i++) {
		if (work[i].size >= need[i])
			continue;
		buffer_destroy(&device, &work[i]);
		if (!buffer_create(&device, &work[i], need[i], i < FIRST_SHARED ? PLACE_GPU : PLACE_SHARED))
			return say(1, "not enough GPU memory"), false;
	}
	return true;
}

/* ---- operands ---- */

struct copy { const char *from; char *to; size_t step, length; }; /* in bytes */

static void copy_lines(void *context, size_t begin, size_t end)
{
	const struct copy *c = context;
	for (size_t i = begin; i < end; i++)
		memcpy(c->to + i * c->length, c->from + i * c->step, c->length);
}

/* Memory that the GPU cannot see, such as a file opened for reading only, is copied without its gaps. Not if the memory limit
 * then leaves too little for the product itself. */
static bool copy_operand(struct buffer *b, struct operand *o, const struct product *q, fits_function *fits)
{
	const size_t depth = q->depth, nothing[WORK_BUFFERS] = {0};
	const bool by_row = o->row_step == 1;
	const size_t lines = by_row ? depth : o->rows, length = by_row ? o->rows : depth;
	if (lines > memory_left() / q->bytes / length)
		return false;
	copied += lines * length * q->bytes;
	if (!fits(q))
		return false;
	make_room(nothing);
	if (!buffer_create(&device, b, lines * length * q->bytes, PLACE_SHARED))
		return false;
	struct copy c = {o->data, b->mapped, (by_row ? o->depth_step : o->row_step) * q->bytes, length * q->bytes};
	parallel(lines, lines * length * q->bytes, copy_lines, &c);
	*(by_row ? &o->depth_step : &o->row_step) = length;
	return true;
}

static bool open_operand(struct buffer *b, struct operand *o, const struct product *q, fits_function *fits)
{
	const size_t numbers = (o->rows - 1) * o->row_step + (q->depth - 1) * o->depth_step + 1;
	return buffer_import(&device, b, o->data, numbers * q->bytes) || copy_operand(b, o, q, fits);
}

bool open_operands(struct product *q, fits_function *fits)
{
	return open_operand(&source_a, &q->a, q, fits) && open_operand(&source_b, &q->b, q, fits);
}

void close_operands(void)
{
	if (atomic_load(&state) == DEAD)
		return; /* a job may still read them */
	buffer_destroy(&device, &source_a);
	buffer_destroy(&device, &source_b);
	copied = 0;
}

/* ---- start and turns ---- */

/* Only the main thread starts Vulkan. The driver registers exit handlers until the very end of its start, and they run before any of
 * ours that is older. So if main() returned while another thread is starting Vulkan, the driver would be taken down in the middle, and
 * the program would crash. In the main thread that cannot happen. Until then other threads use the CPU.
 * They never wait for the start: it needs the lock of the dynamic loader, and a thread that runs the constructor of a library holds that
 * one. So the start does not take our lock either. Nobody else touches the GPU before the state is READY. */
static bool may_start(void) { return gettid() == getpid(); }

bool jobs_start(bool (*self_test)(void))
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

bool jobs_begin(struct product *q, fits_function *fits)
{
	if (!take_turn()) {
		say(1, "the GPU was busy for too long, the CPU does this product");
		return false;
	}
	if (atomic_load(&state) == READY && !atomic_load(&closing) && fits(q)) {
		if (open_operands(q, fits))
			return true;
		say(1, "A or B can neither be seen by the GPU nor be copied");
		close_operands();
	}
	pthread_mutex_unlock(&lock);
	return false;
}

void jobs_end(void)
{
	close_operands();
	pthread_mutex_unlock(&lock);
}
