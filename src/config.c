/* SPDX-License-Identifier: BSD-3-Clause */
#define _GNU_SOURCE
#include "liftblas.h"
#include <fenv.h>
#include <locale.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIB ((size_t)1 << 20)

static struct config settings;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static const char *variable(const char *name)
{
	const char *value = secure_getenv(name);
	return value && *value ? value : NULL;
}

double read_number(const char *text, char **end)
{
	const locale_t plain = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
	if (!plain)
		return strtod(text, end);
	const double value = strtod_l(text, end, plain);
	freelocale(plain);
	return value;
}

static double number(const char *name, double fallback, double low, double high)
{
	const char *text = variable(name);
	char *end;
	if (!text)
		return fallback;
	double value = read_number(text, &end);
	if (*end || !(value >= low && value <= high)) {
		fprintf(stderr, "liftblas: %s=%s ignored, expected a number from %.0f to %.0f\n", name, text, low, high);
		return fallback;
	}
	return value;
}

static enum mode chosen_mode(void)
{
	const char *text = variable("LIFTBLAS");
	if (!text || !strcmp(text, "auto"))
		return MODE_AUTO;
	if (!strcmp(text, "force"))
		return MODE_FORCE;
	if (strcmp(text, "off"))
		fprintf(stderr, "liftblas: LIFTBLAS=%s is not auto, force or off. Switched off.\n", text);
	return MODE_OFF;
}

static void read_all(void)
{
	fenv_t program; /* reading 0.1 raises "inexact", which the program must not notice */
	feholdexcept(&program);
	settings = (struct config){
		.mode = chosen_mode(),
		.verbose = (int)number("LIFTBLAS_VERBOSE", 0, 0, 2),
		.max_memory = (size_t)number("LIFTBLAS_MAX_MEMORY", 1024, 1, 1 << 20) * MIB,
		.timeout_ms = (unsigned)number("LIFTBLAS_TIMEOUT", 10000, 1, 600000),
		.min_size = number("LIFTBLAS_MIN_SIZE", 0, 0, 1e9),
		.profile = variable("LIFTBLAS_PROFILE"),
	};
	fesetenv(&program);
}

const struct config *config(void)
{
	pthread_once(&once, read_all);
	return &settings;
}

void say(int level, const char *format, ...)
{
	if (config()->verbose < level)
		return;
	char line[512];
	va_list list;
	va_start(list, format);
	vsnprintf(line, sizeof(line), format, list);
	va_end(list);
	fprintf(stderr, "liftblas: %s\n", line);
}
