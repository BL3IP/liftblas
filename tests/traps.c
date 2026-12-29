/* SPDX-License-Identifier: BSD-3-Clause */
/* traps LIBRARY flags|on|jump|flush: programs may look at the floating-point exceptions, or be stopped by them (feenableexcept, gfortran -ffpe-trap).
 * flags: a product with all numbers in range raises no overflow, invalid, division by zero or underflow, and nothing at all if it is
 *        exact, unless LIBRARY does so when it is called directly. What was raised before stays, and an overflow of alpha T is reported.
 *        errno stays as it was.
 * on:    the same with these traps switched on, before Vulkan starts. A mistake ends the program: on a real GPU only after "flags".
 * jump:  the program leaves the handler of a trap with a jump. Only where the GPU does every product: such a jump would leave a CPU library
 *        in the middle of its work, and its other threads may crash then.
 * flush: "flags" in a program that flushes subnormal numbers to zero (-ffast-math). The setting stays, and only the last step, C = beta C +
 *        alpha T, follows it: the bits are those of a program without it, with 0 for each subnormal result. */
#define _GNU_SOURCE
#include "real.h"
#include <dlfcn.h>
#include <errno.h>
#include <fenv.h>
#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TINY ONLY(1.1e-30f, 1.1e-300)
#define HUGE_ONE ONLY(1.1e30f, 1.1e300)
enum { SERIOUS = FE_OVERFLOW | FE_INVALID | FE_DIVBYZERO | FE_UNDERFLOW };

enum kind { WHOLE, ORDINARY, WITH_TINY, WITH_HUGE, WITH_BOTH, ALL_TINY, ALL_HUGE, ZERO, ONE };
struct test { const char *what; int m, n, k; enum kind a, b; real alpha, beta; int expected; }; /* expected: must be raised */

/* Every row and every column gets a special number */
static real number(enum kind kind, int i, int p)
{
	static unsigned seed = 1;
	const real x = (real)((seed = seed * 1664525 + 1013904223) >> 8) * (real)0x1p-24 + (real)0.5;
	const int place = (i + p) % 7;
	switch (kind) {
	case WHOLE: return (real)(seed >> 26) - 32;
	case WITH_TINY: return place ? x : TINY;
	case WITH_HUGE: return place ? x : HUGE_ONE / 1024;
	case WITH_BOTH: return place > 1 ? x : place ? TINY : HUGE_ONE / 1024;
	case ALL_TINY: return x * TINY;
	case ALL_HUGE: return x * HUGE_ONE / 1024;
	case ZERO: return 0;
	case ONE: return 1;
	default: return x;
	}
}

static real *matrix(enum kind kind, int rows, int columns)
{
	real *x = malloc((size_t)rows * (size_t)columns * sizeof(real));
	if (!x)
		abort();
	for (int j = 0; j < columns; j++)
		for (int i = 0; i < rows; i++)
			x[(size_t)j * (size_t)rows + (size_t)i] = number(kind, i, j);
	return x;
}

/* The bits for flush-to-zero, and on x86 also for subnormal operands */
#ifdef __x86_64__
enum { FLUSH = 0x8040 };
static unsigned long control(void) { return __builtin_ia32_stmxcsr(); }
static void set_control(unsigned long x) { __builtin_ia32_ldmxcsr((unsigned)x); }
#elif defined(__aarch64__)
enum { FLUSH = 1 << 24 };
static unsigned long control(void) { unsigned long x; __asm__ volatile("mrs %0, fpcr" : "=r"(x)); return x; }
static void set_control(unsigned long x) { __asm__ volatile("msr fpcr, %0" : : "r"(x)); }
#else
enum { FLUSH = 0 };
static unsigned long control(void) { return 0; }
static void set_control(unsigned long x) { (void)x; }
#endif
static unsigned long flushing(void) { return control() & FLUSH; }

static const char *names(int raised)
{
	static char text[64];
	snprintf(text, sizeof(text), "%s%s%s%s%s", raised & FE_OVERFLOW ? " overflow" : "", raised & FE_INVALID ? " invalid" : "",
	         raised & FE_DIVBYZERO ? " division" : "", raised & FE_UNDERFLOW ? " underflow" : "", raised & FE_INEXACT ? " inexact" : "");
	return *text ? text : " nothing";
}

static int raised_by(c_gemm *f, const struct test *t, const real *a, const real *b, real *c)
{
	f(102, 111, 111, t->m, t->n, t->k, t->alpha, a, t->m, b, t->k, t->beta, c, t->m);
	return fetestexcept(FE_ALL_EXCEPT);
}

static int wrong(c_gemm *cpu, const struct test *t, int before, int traps)
{
	real *a = matrix(t->a, t->m, t->k), *b = matrix(t->b, t->k, t->n), *c = matrix(ONE, t->m, t->n);
	feclearexcept(FE_ALL_EXCEPT);
	const int of_cpu = raised_by(cpu, t, a, b, c), allowed = before | t->expected | (t->a == WHOLE ? 0 : FE_INEXACT) | of_cpu;
	traps &= ~of_cpu; /* the CPU library may do our product too */
	for (size_t i = 0; i < (size_t)t->m * (size_t)t->n; i++)
		c[i] = 1;
	feclearexcept(FE_ALL_EXCEPT);
	feraiseexcept(before);
	feenableexcept(traps);
	errno = 0;
	const unsigned long flush = flushing();
	const int raised = raised_by(C_GEMM, t, a, b, c), left = fegetexcept(), number = errno;
	fedisableexcept(FE_ALL_EXCEPT);
	const int bad = flushing() != flush || (raised & ~allowed) || (before | t->expected) & ~raised || left != traps || number;
	printf("%s  %-46s raised:%s%s", bad ? "WRONG" : "right", t->what, names(raised), left == traps ? "" : ", other traps than before");
	printf(number ? ", errno %d\n" : "\n", number);
	free(a), free(b), free(c);
	return bad;
}

/* The product with subnormal numbers in A and in T, first while the program flushes them and then without */
static int wrong_flushed(int m, int n, int k, real alpha)
{
	const size_t size = (size_t)m * (size_t)n;
	real *a = matrix(ORDINARY, m, k), *b = matrix(ORDINARY, k, n), *c = matrix(ONE, m, n), *d = matrix(ONE, m, n);
	size_t bad = 0, subnormal = 0;
	const unsigned long before = control();
	set_control(before & ~(unsigned long)FLUSH);
	for (size_t i = 0; i < (size_t)m * (size_t)k; i++)
		a[i] *= i % 7 ? 1 : ONLY(FLT_MIN, DBL_MIN) / 8;
	for (int i = 0; i < m; i += 3) /* small rows, for subnormal results */
		for (int p = 0; p < k; p++)
			a[(size_t)i + (size_t)p * (size_t)m] = ONLY(FLT_MIN, DBL_MIN) * ONLY(0x1p20f, 0x1p20) * number(ORDINARY, i, p);
	for (int j = 0; j < n; j += 2)
		for (int p = 0; p < k; p++)
			b[(size_t)p + (size_t)j * (size_t)k] *= ONLY(0x1p-32f, 0x1p-32);
	set_control(before);
	C_GEMM(102, 111, 111, m, n, k, alpha, a, m, b, k, 0, c, m);
	const bool kept = flushing() == (before & FLUSH);
	set_control(before & ~(unsigned long)FLUSH);
	C_GEMM(102, 111, 111, m, n, k, alpha, a, m, b, k, 0, d, m);
	for (size_t i = 0; i < size; i++) {
		const bool small = fpclassify(d[i]) == FP_SUBNORMAL;
		const real want = small ? 0 : d[i];
		subnormal += small;
		bad += c[i] != want;
	}
	set_control(before);
	printf("%s  %d x %d x %d with subnormal numbers: %zu wrong, %zu flushed%s\n", bad || !kept ? "WRONG" : "right", m, n, k, bad, subnormal, kept ? "" : ", setting lost");
	free(a), free(b), free(c), free(d);
	return bad || !kept;
}

static sigjmp_buf after_trap;
static void trapped(int signal) { (void)signal; siglongjmp(after_trap, 1); }

/* The GPU must be free after the jump: run.sh looks whether it did the next product. */
static int wrong_after_trap(c_gemm *cpu, const struct test *overflow, const struct test *next)
{
	real *a = matrix(overflow->a, overflow->m, overflow->k), *b = matrix(overflow->b, overflow->k, overflow->n), *c = matrix(ONE, overflow->m, overflow->n);
	volatile bool jumped = true;
	signal(SIGFPE, trapped);
	if (!sigsetjmp(after_trap, 1)) {
		feclearexcept(FE_ALL_EXCEPT);
		feenableexcept(SERIOUS);
		raised_by(C_GEMM, overflow, a, b, c);
		jumped = false;
	}
	fedisableexcept(FE_ALL_EXCEPT);
	signal(SIGFPE, SIG_DFL);
	printf("%s  trap because alpha T overflows\n", jumped ? "right" : "WRONG");
	fflush(stdout);
	alarm(60);
	const int bad = !jumped + wrong(cpu, next, 0, SERIOUS);
	alarm(0);
	free(a), free(b), free(c);
	return bad;
}

int main(int argc, char **argv)
{
	static const struct test tests[] = {
		{"one tiny number in each row", 160, 160, 160, WITH_TINY, ORDINARY, 1, 0, 0}, /* the first product starts Vulkan */
		{"one tiny number in each column", 160, 160, 160, ORDINARY, WITH_TINY, 1, 0, 0},
		{"whole numbers: exact", 160, 160, 160, WHOLE, WHOLE, 1, 0, 0},
		{"whole numbers with alpha 2 and beta -1: exact", 160, 160, 160, WHOLE, WHOLE, 2, -1, 0},
		{"ordinary numbers", 160, 160, 160, ORDINARY, ORDINARY, (real)-0.3, (real)1.7, 0},
		{"one huge number in each row", 160, 160, 160, WITH_HUGE, ORDINARY, 1, 0, 0},
		{"a tiny and a huge number in each row", 160, 160, 160, WITH_BOTH, ORDINARY, 1, 0, 0},
		{"a tiny and a huge number in each column", 160, 160, 160, ORDINARY, WITH_BOTH, 1, 0, 0},
		{"A tiny, B huge", 160, 160, 160, ALL_TINY, ALL_HUGE, 1, 0, 0},
		{"A with a tiny number, B huge", 160, 160, 160, WITH_TINY, ALL_HUGE, 1, 0, 0},
		{"A = 0", 160, 160, 160, ZERO, WITH_BOTH, 1, 0, 0},
		{"C large enough for several threads", 1100, 1000, 40, WITH_TINY, ORDINARY, (real)0.7, (real)0.3, 0},
	};
	static const struct test overflow = {"alpha T overflows", 160, 160, 160, ONE, ONE, ONLY(FLT_MAX, DBL_MAX) / 2, 0, FE_OVERFLOW | FE_INEXACT};
	void *library = argc == 3 ? dlopen(argv[1], RTLD_NOW) : NULL;
	c_gemm *cpu = library ? (c_gemm *)dlsym(library, TEXT(C_GEMM)) : NULL;
	const bool jump = argc == 3 && !strcmp(argv[2], "jump");
	const int on = argc == 3 && (jump || !strcmp(argv[2], "on")) ? SERIOUS : 0;
	const bool flush = argc == 3 && !strcmp(argv[2], "flush");
	int bad = 0;
	if (!cpu || (!on && !flush && strcmp(argv[2], "flags")))
		return puts("traps LIBRARY flags|on|jump|flush"), 2;
	if (on && (feenableexcept(on) == -1 || fegetexcept() != on))
		return puts("SKIPPED: this processor has no floating-point traps"), 0;
	fedisableexcept(FE_ALL_EXCEPT);
	if (flush) {
		set_control(control() | FLUSH);
		if (flushing() != FLUSH || !FLUSH)
			return puts("SKIPPED: this processor cannot flush subnormal numbers"), 0;
		bad += wrong_flushed(160, 160, 160, 1) + wrong_flushed(1100, 1000, 40, ONLY(0x1p-30f, 0x1p-30)); /* the first product starts Vulkan */
	}
	for (size_t i = 0; !jump && i < sizeof(tests) / sizeof(tests[0]); i++)
		bad += wrong(cpu, &tests[i], 0, on);
	if (jump)
		bad += wrong_after_trap(cpu, &overflow, &tests[0]);
	else if (!on)
		bad += wrong(cpu, &tests[0], FE_DIVBYZERO, 0) + wrong(cpu, &overflow, 0, 0);
	printf("%d wrong\n", bad);
	return bad != 0;
}
