/* SPDX-License-Identifier: BSD-3-Clause */
/* process: several threads, fork() before, after and during the first use, and calls while the process ends.
 * Each case runs in a process of its own. Run it with LIFTBLAS=force and OPENBLAS_NUM_THREADS=1: OpenBLAS with OpenMP hangs in a
 * child of fork(), with or without this library. The risky cases need a software driver, or no LiftBLAS at all.
 * Not here: threads that still calculate while the process ends. OpenBLAS crashes then, with or without this library. */
#include "exact.h"
#include "software.h"
#include <pthread.h>
#include <stdint.h>
#include <sys/wait.h>
#include <unistd.h>

static struct exact small, large;
static volatile bool stop;

static void *work(void *right)
{
	for (int i = 0; i < 20; i++)
		if (!exact_run(i & 2 ? &small : &large, i & 1))
			*(bool *)right = false;
	return NULL;
}

static void *work_until_stopped(void *right)
{
	while (!stop)
		if (!exact_run(&large, false))
			*(bool *)right = false;
	return NULL;
}

static int threads(void)
{
	pthread_t t[8];
	bool right[8];
	int bad = !exact_run(&large, false); /* only the main thread starts Vulkan */
	for (int i = 0; i < 8; i++)
		right[i] = true, pthread_create(&t[i], NULL, work, &right[i]);
	for (int i = 0; i < 8; i++)
		pthread_join(t[i], NULL), bad += !right[i];
	return bad != 0;
}

/* After the use of the GPU a child has to end with _exit(): in exit() the driver of Mesa waits for threads that it does not have. */
static int in_child(bool gpu_used)
{
	int status;
	fflush(NULL);
	const pid_t pid = fork();
	if (pid == 0) {
		const int bad = !exact_run(&small, false) || !exact_run(&large, true);
		gpu_used ? _exit(bad) : exit(bad);
	}
	if (waitpid(pid, &status, 0) != pid || status)
		return printf("  child: %s %d\n", WIFSIGNALED(status) ? "signal" : "exit code", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
	return 0;
}

static int fork_before(void) { return in_child(false) || !exact_run(&large, false); }
static int fork_after(void) { return !exact_run(&large, false) || in_child(true) || !exact_run(&large, false); }

/* The thread that calls fork() is the main thread of the child. So the child may start Vulkan, if its parent has not. */
static void *fork_in_thread(void *bad)
{
	int status;
	fflush(NULL);
	const pid_t pid = fork();
	if (pid == 0) {
		const bool right = !vulkan_loaded() && exact_run(&large, false) && (vulkan_loaded() || !getenv("LD_PRELOAD"));
		exit(!right);
	}
	*(bool *)bad = waitpid(pid, &status, 0) != pid || status;
	return NULL;
}
static int fork_from_thread(void)
{
	pthread_t t;
	bool bad = true;
	pthread_create(&t, NULL, fork_in_thread, &bad);
	pthread_join(t, NULL);
	return bad || vulkan_loaded() || !exact_run(&large, false);
}

static int fork_during(void)
{
	pthread_t t;
	bool right = true;
	int bad = !exact_run(&large, false);
	pthread_create(&t, NULL, work_until_stopped, &right);
	for (int i = 0; i < 30; i++)
		usleep(i * 1000), bad += in_child(true);
	stop = true;
	pthread_join(t, NULL);
	return bad || !right;
}

static void late(void)
{
	if (!exact_run(&large, false))
		_exit(1);
}

static int at_exit(void)
{
	atexit(late); /* registered before Vulkan starts, so it runs after everything of Vulkan is gone */
	return !exact_run(&large, false);
}

/* Threads that calculate until an exit handler stops them and waits for them, as thread pools do. The handler is older than Vulkan,
 * so it runs after the library has said goodbye to the GPU: no thread may hang there. */
enum { POOL = 16 };
static pthread_t pool[POOL];
static bool pool_right = true;
static void join_pool(void)
{
	stop = true;
	for (int i = 0; i < POOL; i++)
		pthread_join(pool[i], NULL);
	if (!pool_right)
		_exit(1);
}

/* Small products: most threads are then on the way to the GPU, not in a product, at any moment. */
static void *small_work_until_stopped(void *right)
{
	while (!stop)
		if (!exact_run(&small, false))
			*(bool *)right = false;
	return NULL;
}

static int exit_with_pool(int microseconds, bool start)
{
	atexit(join_pool);
	if (start && !exact_run(&small, false))
		return 1;
	for (int i = 0; i < POOL; i++)
		pthread_create(&pool[i], NULL, small_work_until_stopped, &pool_right);
	usleep(microseconds);
	return 0;
}
/* The moment of the exit decides, so there are many. */
static int exits(int first, int step, int count, bool start)
{
	int status;
	for (int i = 0; i < count; i++) {
		fflush(NULL);
		const pid_t pid = fork();
		if (pid == 0) {
			alarm(20);
			exit(exit_with_pool(first + i * step, start));
		}
		if (waitpid(pid, &status, 0) != pid || status)
			return printf("  exit after %d us: %s\n", first + i * step, WIFSIGNALED(status) ? "hung or crashed" : "wrong"), 1;
	}
	return 0;
}
static int pool_at_exit(void) { return exits(50000, 1370 * share(), 60 / share(), true); }

/* The products come from other threads only, and main() returns after 0 to 96 ms. If one of them started Vulkan, that would be in the
 * middle of the start. */
static int exit_while_starting(void)
{
	for (int round = 0; round < 30; round += share())
		if (exits(0, 4000, 25, false))
			return 1;
	return 0;
}

/* Working buffers that end with a page: does a shader read beyond the end? It crashes if the next page is free. That depends on the
 * layout of the memory, so each try is a new program: children of fork() all have the same layout. */
static int whole_pages(void)
{
	for (int i = 0; i < 200; i += share()) {
		int status;
		fflush(NULL);
		const pid_t pid = fork();
		if (pid == 0) {
			execl("/proc/self/exe", "process", "one", (char *)NULL);
			_exit(3);
		}
		if (waitpid(pid, &status, 0) != pid || status)
			return printf("  process %d: %s\n", i, WIFSIGNALED(status) ? "crashed" : "wrong"), 1;
	}
	return 0;
}

static void *work_until_cancelled(void *unused)
{
	(void)unused;
	while (!stop) {
		exact_run(&large, false);
		pthread_testcancel();
	}
	return NULL;
}

/* A cancelled thread must not take the GPU with it. */
static int cancelled(void)
{
	if (!exact_run(&large, false))
		return 1;
	for (int i = 0; i < 10; i++) {
		pthread_t t;
		pthread_create(&t, NULL, work_until_cancelled, NULL);
		usleep(100000 + i * 3000);
		pthread_cancel(t);
		pthread_join(t, NULL);
		if (!exact_run(&large, false))
			return 1;
	}
	return 0;
}

/* The library reads A and B more than once. If another thread changes them meanwhile, the result is wrong, whatever library does it. But
 * no call may hang, crash, or write outside of C, and the next product must be right. */
static void *scribble(void *unused)
{
	uint64_t state = 88172645463325252u;
	while (!stop) {
		state ^= state << 13, state ^= state >> 7, state ^= state << 17;
		volatile real *place = &large.a[state % ((size_t)large.m * large.k)];
		real any;
		memcpy(&any, &state, sizeof(real)); /* also NaN, infinity and subnormal numbers */
		*place = state >> 60 < 12 ? (real)(state >> 40 & 7) : any;
	}
	return unused;
}

static int changed_operand(void)
{
	enum { MARGIN = 4096 };
	const size_t count = (size_t)large.m * large.n;
	real *c = malloc((count + 2 * MARGIN) * sizeof(real)), *a = malloc((size_t)large.m * large.k * sizeof(real));
	memcpy(a, large.a, (size_t)large.m * large.k * sizeof(real));
	int bad = !exact_run(&large, 0);
	pthread_t t;
	pthread_create(&t, NULL, scribble, NULL);
	for (int i = 0; i < 300; i++) {
		for (size_t p = 0; p < count + 2 * MARGIN; p++)
			c[p] = 7;
		C_GEMM(102, 111, 111, large.m, large.n, large.k, 1, large.a, large.m, large.b, large.k, 0, c + MARGIN, large.m);
		for (size_t p = 0; p < MARGIN; p++)
			bad += c[p] != 7 || c[MARGIN + count + p] != 7;
	}
	stop = true;
	pthread_join(t, NULL);
	memcpy(large.a, a, (size_t)large.m * large.k * sizeof(real));
	return bad || !exact_run(&large, 0);
}

static bool armed;
__attribute__((destructor)) static void in_destructor(void)
{
	if (armed && !exact_run(&large, false))
		_exit(1);
}
static int destructor(void) { return armed = true, !exact_run(&large, false); }

/* process [CASE]: all cases, or the one with this number */
int main(int argc, char **argv)
{
	static const struct { const char *name; int (*run)(void); bool risky; } cases[] = {{"8 threads", threads, false},
		{"fork before the first use", fork_before, false}, {"fork in a thread before that", fork_from_thread, false},
		{"fork after the first use", fork_after, true},
		{"fork during products", fork_during, true}, {"call from atexit", at_exit, false}, {"call from a destructor", destructor, false},
		{"pool that ends at exit", pool_at_exit, true},
		{"A changes during products", changed_operand, true}, {"cancelled thread", cancelled, true}, {"buffers of whole pages", whole_pages, true},
		{"exit while threads begin", exit_while_starting, true}};
	int bad = 0, status;
	small = exact_new(90, 80, 70), large = exact_new(300, 310, 320);
	if (argc > 1 && !strcmp(argv[1], "one"))
		return !exact_run(&large, false);
	const size_t count = sizeof(cases) / sizeof(cases[0]);
	const size_t first = argc > 1 ? strtoul(argv[1], NULL, 10) : 0, end = argc > 1 ? first + 1 : count;
	const bool risk = !getenv("LD_PRELOAD") || software_only();
	for (size_t i = first; i < end; i++) {
		if (i >= count || (cases[i].risky && !risk)) {
			printf("%-28s SKIPPED: only with a software driver\n", i < count ? cases[i].name : "?");
			continue;
		}
		fflush(NULL);
		const pid_t pid = fork();
		if (pid == 0) {
			if (cases[i].risky)
				alarm(300); /* never on a real GPU: a killed program can stop it for everybody */
			exit(cases[i].run());
		}
		if (waitpid(pid, &status, 0) != pid)
			return 1;
		printf("%-28s %s", cases[i].name, status ? "FAILED" : "right\n");
		if (status)
			printf(", %s %d\n", WIFSIGNALED(status) ? "signal" : "exit code", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
		bad += status != 0;
	}
	return bad != 0;
}
