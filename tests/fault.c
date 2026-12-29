/* SPDX-License-Identifier: BSD-3-Clause */
/* fault: lets the Vulkan calls listed below fail once, one after the other, each in a process of its own,
 * and checks that all products are still exactly right. Needs fault_vulkan.c as the Vulkan loader and LIFTBLAS=force. */
#include "exact.h"
#include "software.h"
#include <pthread.h>

static const char LOADER[] = "libvulkan.so.1";
enum { TIMEOUT = 2, NO_HOST_MEMORY = -1, NO_DEVICE_MEMORY = -2, LOST = -4 };
static const struct { const char *function; int result; } faults[] = {
	{"vkCreateInstance", -9}, {"vkEnumeratePhysicalDevices", -3}, {"vkEnumerateDeviceExtensionProperties", NO_HOST_MEMORY},
	{"vkCreateDevice", -3}, {"vkCreateShaderModule", NO_HOST_MEMORY}, {"vkCreatePipelineLayout", NO_HOST_MEMORY},
	{"vkCreateComputePipelines", NO_DEVICE_MEMORY}, {"vkCreateCommandPool", NO_HOST_MEMORY}, {"vkAllocateCommandBuffers", NO_HOST_MEMORY},
	{"vkCreateFence", NO_HOST_MEMORY}, {"vkResetFences", NO_DEVICE_MEMORY}, {"vkWaitForFences", TIMEOUT}, {"vkWaitForFences", LOST},
	{"vkWaitForFences", NO_HOST_MEMORY}, {"vkBeginCommandBuffer", NO_DEVICE_MEMORY}, {"vkEndCommandBuffer", NO_DEVICE_MEMORY},
	{"vkQueueSubmit", NO_DEVICE_MEMORY}, {"vkQueueSubmit", LOST}, {"vkCreateBuffer", NO_DEVICE_MEMORY}, {"vkAllocateMemory", NO_DEVICE_MEMORY},
	{"vkMapMemory", -5}, {"vkBindBufferMemory", NO_DEVICE_MEMORY}, {"vkGetMemoryHostPointerPropertiesEXT", -1000072003},
};
enum { RIGHT = 0, WRONG = 1, NOT_REACHED = 2 };

enum { PRODUCTS = 8 };
static const int ways[PRODUCTS] = {0, 0, 0, 0, BY_ROW, TURNED_B, BY_ROW | TURNED_A, TURNED_A | TURNED_B};

static int child(const struct exact *list, int count, const char *function, int n, int result)
{
	void *loader = dlopen(LOADER, RTLD_NOW);
	void (*arm)(const char *, int, int) = loader ? (void (*)(const char *, int, int))dlsym(loader, "fault_arm") : NULL;
	int (*calls)(void) = loader ? (int (*)(void))dlsym(loader, "fault_calls") : NULL;
	if (!arm || !calls)
		return puts("the Vulkan loader for tests is not in front"), WRONG;
	arm(function, n, result);
	for (int i = 0; i < count; i++)
		if (!exact_run(&list[i], ways[i]))
			return WRONG;
	int (*freed_late)(void) = (int (*)(void))dlsym(loader, "fault_freed_late");
	if (freed_late())
		return puts("memory freed although a job may still use it"), fflush(stdout), WRONG;
	return calls() < n ? NOT_REACHED : RIGHT;
}

/* Import always refused, so A and B are copied: the copies count for LIFTBLAS_MAX_MEMORY too. And no product may ask for A and B
 * if the limit leaves no room for it. */
static int limited(const struct exact *list, int count)
{
	const struct exact hopeless = exact_new(4096, 90, 100);
	void *loader = dlopen(LOADER, RTLD_NOW);
	void (*arm)(const char *, int, int) = (void (*)(const char *, int, int))dlsym(loader, "fault_arm");
	int (*calls)(void) = (int (*)(void))dlsym(loader, "fault_calls");
	size_t (*peak)(void) = (size_t (*)(void))dlsym(loader, "fault_peak");
	/* Each leaves something large behind, and with that the next one is more than the limit: a large A, a large B, and for DGEMM the
	 * facts about 9000 rows and columns before a product that needs several blocks. */
	const struct exact tall = exact_new(512, 64, 128), flat = exact_new(32, 2000, 100), thin = exact_new(8, 9000, 40);
	int bad = !exact_run(&tall, 0) + !exact_run(&flat, 0) + !exact_run(&thin, 0) + !exact_run(&list[1], 0);
	/* Many shapes, so that some fill the limit almost to the last byte. Each has fewer rows and columns than the one before and needs its
	 * memory in other places: the tables, a little too large, hold its scales and must stay. The second time each comes after a product
	 * with many segments, and nobody needs those any more. */
	for (int after = 0; after < 2; after++)
		for (int side = 2600, wide = 0; side >= 800; side -= 100, wide = !wide) {
			const struct exact filling = wide ? exact_new(60, side, 120) : exact_new(side, 60, 120);
			bad += (after && !exact_run(&thin, 0)) + !exact_run(&filling, 0);
		}
	arm("vkGetMemoryHostPointerPropertiesEXT", 0, -1000072003);
	for (int i = 0; i < count; i++)
		bad += !exact_run(&list[i], false);
	const int before = calls();
	bad += !exact_run(&hopeless, false);
	const size_t limit = strtoul(getenv("LIFTBLAS_MAX_MEMORY"), NULL, 10); /* MiB */
	printf("limit %zu KiB, copies included: at most %zu KiB used; %d useless look at A or B\n", limit * 1024, peak() / 1024, calls() - before);
	fflush(stdout);
	return bad || before == 0 || calls() != before || peak() > (limit * 1024 + 64) * 1024; /* 64: the driver's rounding */
}

/* Once exit() has begun, nothing may go to the GPU any more: the driver takes itself down. */
static struct exact last;
static void after_exit(void)
{
	void *loader = dlopen(LOADER, RTLD_NOW);
	int (*calls)(void) = (int (*)(void))dlsym(loader, "fault_calls");
	const int before = calls();
	if (!exact_run(&last, 0) || before == 0 || calls() != before)
		_exit(1);
}

static int submits_after_exit(void)
{
	void *loader = dlopen(LOADER, RTLD_NOW);
	((void (*)(const char *, int, int))dlsym(loader, "fault_arm"))("vkQueueSubmit", 1 << 30, 0);
	last = exact_new(100, 90, 80);
	atexit(after_exit); /* older than Vulkan, so it runs after the handler of the library */
	return !exact_run(&last, 0);
}

/* A product that needs several jobs. In DGEMM lines of 6000 numbers do not fit into the small limit of memory. */
enum { LONG_SIDE = ONLY(200, 700), LONG_DEPTH = ONLY(6000, 600) };

/* exit() while another thread is in a long product: it must wait until no job runs, and no new one may begin. The CPU then does
 * the product. The first handler is older than Vulkan, so it runs after the one of the library. The second one runs before that. */
static struct exact long_one;
static pthread_t worker;
static int (*submissions)(void), (*running)(void), submitted;
static volatile bool finished;
static void *long_product(void *unused)
{
	const bool right = exact_run(&long_one, 0);
	finished = true;
	return right ? &long_one : unused;
}
static void exit_begins(void) { submitted = submissions(); }
static void exit_goes_on(void)
{
	void *right = NULL;
	const int left = running(), more = submissions() - submitted;
	pthread_join(worker, &right);
	const int later = submissions() - submitted - more;
	printf("exit() during a product: %d jobs still running, %d submitted after it began, %d after the wait, result %s\n", left, more, later, right ? "right" : "WRONG");
	fflush(stdout);
	_exit(left != 0 || more > 2 || later != 0 || !right); /* two may be under way when exit() begins */
}

static int exit_during_a_product(void)
{
	void *loader = dlopen(LOADER, RTLD_NOW);
	submissions = (int (*)(void))dlsym(loader, "fault_calls"), running = (int (*)(void))dlsym(loader, "fault_running");
	((void (*)(const char *, int, int))dlsym(loader, "fault_arm"))("vkQueueSubmit", 1 << 30, 0);
	long_one = exact_new(LONG_SIDE, LONG_SIDE, LONG_DEPTH), last = exact_new(100, 90, 80);
	atexit(exit_goes_on);
	if (!exact_run(&last, 0))
		_exit(1);
	atexit(exit_begins);
	setenv("FAULT_SLOW", "30", 1);
	const int before = submissions();
	pthread_create(&worker, NULL, long_product, NULL);
	while (submissions() < before + 3 && !finished)
		usleep(1000);
	if (submissions() < before + 3)
		return puts("the long product needs too few jobs for this test"), fflush(stdout), _exit(1), 1;
	return 0;
}

/* Long products, so that several jobs wait at the same time. The length of the next job depends on how long they took. */
static int waits_out_of_order(void)
{
	const struct exact deep = exact_new(LONG_SIDE, LONG_SIDE, LONG_DEPTH);
	void *loader = dlopen(LOADER, RTLD_NOW);
	int (*most)(void) = (int (*)(void))dlsym(loader, "fault_most_jobs"), (*wrong)(void) = (int (*)(void))dlsym(loader, "fault_out_of_order");
	int bad = 0;
	for (int i = 0; i < 5; i++)
		bad += !exact_run(&deep, 0);
	printf("up to %d jobs at the same time, %d waits out of order\n", most(), wrong());
	fflush(stdout);
	return bad || most() < 2 || wrong();
}

int main(void)
{
	if (!software_only())
		return puts("REFUSED: only with a software driver, never on a real GPU"), 1;
	/* With the small LIFTBLAS_MAX_MEMORY of run.sh the ones with 1100 columns need several blocks. After a fault the CPU must do exactly the columns
	 * that are left: with beta = 3 a column that is done twice, or not at all, has a wrong value. The third needs two rounds in k. */
	const struct exact wide = exact_new(420, 1100, 100), list[PRODUCTS] = {exact_new(100, 90, 80), wide, exact_new(70, 60, 1500), exact_new(90, 80, 70), wide, wide, wide, wide};
	int points = 0, bad = 0, limit = 1, late = 1, order = 1, ending = 1;
	fflush(stdout);
	const pid_t first = fork();
	if (first == 0)
		_exit(limited(list, PRODUCTS));
	waitpid(first, &limit, 0);
	const pid_t second = fork();
	if (second == 0)
		exit(submits_after_exit());
	waitpid(second, &late, 0);
	printf("a product after the start of exit(): %s\n", late ? "WRONG, or it went to the GPU" : "right, on the CPU");
	fflush(stdout);
	const pid_t third = fork();
	if (third == 0)
		_exit(waits_out_of_order());
	waitpid(third, &order, 0);
	const pid_t fourth = fork();
	if (fourth == 0)
		exit(exit_during_a_product());
	waitpid(fourth, &ending, 0);
	for (size_t f = 0; f < sizeof(faults) / sizeof(faults[0]); f++) {
		int n = 1, tries = 0, status = 0;
		for (;; n += share(), tries++) {
			fflush(stdout);
			const pid_t pid = fork();
			if (pid == 0)
				_exit(child(list, PRODUCTS, faults[f].function, n, faults[f].result));
			if (pid < 0 || waitpid(pid, &status, 0) != pid)
				return perror("fork"), 1;
			if (WIFEXITED(status) && WEXITSTATUS(status) == NOT_REACHED)
				break;
			points++;
			if (!WIFEXITED(status) || WEXITSTATUS(status) != RIGHT) {
				printf("FAILED %s call %d result %d: status %x\n", faults[f].function, n, faults[f].result, (unsigned)status);
				if (++bad > 20)
					return 1;
			}
		}
		printf("%-40s %6d  failed at %s%d calls\n", faults[f].function, faults[f].result, share() > 1 ? "" : "each of ", tries);
	}
	printf("%d faults, %d with a wrong result\n", points, bad);
	return bad != 0 || limit != 0 || late != 0 || order != 0 || ending != 0;
}
