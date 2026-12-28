/* process: several threads, fork() before, after and during the first use, and calls while the process ends.
 * Each case runs in a process of its own. Run it with LIFTBLAS=force and OPENBLAS_NUM_THREADS=1: OpenBLAS with OpenMP hangs in a
 * child of fork(), with or without this library. The last case is skipped without a GPU: OpenBLAS alone does not survive it. */
#include "exact.h"
#include <pthread.h>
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
	int bad = 0;
	for (int i = 0; i < 8; i++)
		right[i] = true, pthread_create(&t[i], NULL, work, &right[i]);
	for (int i = 0; i < 8; i++)
		pthread_join(t[i], NULL), bad += !right[i];
	return bad != 0;
}

static int in_child(void)
{
	int status;
	fflush(NULL);
	const pid_t pid = fork();
	if (pid == 0)
		exit(!exact_run(&small, false) || !exact_run(&large, true));
	if (waitpid(pid, &status, 0) != pid || status)
		return printf("  child: %s %d\n", WIFSIGNALED(status) ? "signal" : "exit code", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
	return 0;
}

static int fork_before(void) { return in_child() || !exact_run(&large, false); }
static int fork_after(void) { return !exact_run(&large, false) || in_child() || !exact_run(&large, false); }

static int fork_during(void)
{
	pthread_t t;
	bool right = true;
	int bad = 0;
	pthread_create(&t, NULL, work_until_stopped, &right);
	for (int i = 0; i < 30; i++) /* the first ones fall into the start of Vulkan */
		usleep(i * 1000), bad += in_child();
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

static int exit_during(void)
{
	static bool right = true;
	pthread_t t;
	for (int i = 0; i < 3; i++)
		pthread_create(&t, NULL, work_until_stopped, &right);
	usleep(700000);
	return !right; /* the threads are still busy */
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
	static const struct { const char *name; int (*run)(void); } cases[] = {{"8 threads", threads}, {"fork before the first use", fork_before},
		{"fork after the first use", fork_after}, {"fork during products", fork_during}, {"call from atexit", at_exit},
		{"call from a destructor", destructor}, {"exit during products", exit_during}};
	int bad = 0, status;
	small = exact_new(90, 80, 70), large = exact_new(300, 310, 320);
	const char *mode = getenv("LIFTBLAS");
	const size_t count = sizeof(cases) / sizeof(cases[0]) - (!mode || strcmp(mode, "force"));
	for (size_t i = argc > 1 ? strtoul(argv[1], NULL, 10) : 0; i < (argc > 1 ? strtoul(argv[1], NULL, 10) + 1 : count); i++) {
		fflush(NULL);
		const pid_t pid = fork();
		if (pid == 0) {
			alarm(120);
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
