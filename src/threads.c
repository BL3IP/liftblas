/* SPDX-License-Identifier: BSD-3-Clause */
/* The threads live only as long as one call. So there is nothing to repair after fork() and nothing to stop at exit. */
#define _GNU_SOURCE
#include "liftblas.h"
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

enum { MOST_THREADS = 8 };
static const size_t BYTES_PER_THREAD = (size_t)4 << 20; /* below this a new thread costs more than it brings */

struct share {
	void (*work)(void *, size_t, size_t);
	void *context;
	size_t begin, end;
};

static size_t allowed_by_variable(const char *name)
{
	const char *text = getenv(name);
	const long value = text ? strtol(text, NULL, 10) : 0;
	return value > 0 ? (size_t)value : MOST_THREADS;
}

/* The user's limits for the CPU library count here too. */
static size_t allowed_threads(void)
{
	size_t most = MOST_THREADS;
	const char *names[] = {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"};
	for (size_t i = 0; i < 2; i++) {
		const size_t limit = allowed_by_variable(names[i]);
		most = limit < most ? limit : most;
	}
	cpu_set_t set;
	if (sched_getaffinity(0, sizeof(set), &set) == 0 && (size_t)CPU_COUNT(&set) < most)
		most = (size_t)CPU_COUNT(&set);
	return most;
}

static void *run_share(void *argument)
{
	const struct share *s = argument;
	s->work(s->context, s->begin, s->end);
	return NULL;
}

void parallel(size_t count, size_t bytes, void (*work)(void *, size_t, size_t), void *context)
{
	size_t threads = bytes / BYTES_PER_THREAD + 1;
	const size_t most = threads > 1 ? allowed_threads() : 1;
	threads = threads < most ? threads : most;
	threads = threads < count ? threads : count;
	if (threads <= 1) {
		work(context, 0, count);
		return;
	}
	struct share shares[MOST_THREADS];
	pthread_t helpers[MOST_THREADS];
	bool started[MOST_THREADS] = {false};
	for (size_t t = 0; t < threads; t++)
		shares[t] = (struct share){work, context, count * t / threads, count * (t + 1) / threads};
	sigset_t all, before; /* the program's signal handlers must not run on threads that it does not know */
	sigfillset(&all);
	pthread_sigmask(SIG_SETMASK, &all, &before);
	for (size_t t = 1; t < threads; t++)
		started[t] = pthread_create(&helpers[t], NULL, run_share, &shares[t]) == 0;
	pthread_sigmask(SIG_SETMASK, &before, NULL);
	run_share(&shares[0]);
	for (size_t t = 1; t < threads; t++) {
		if (started[t])
			pthread_join(helpers[t], NULL);
		else
			run_share(&shares[t]); /* no thread to be had: do it here */
	}
}
