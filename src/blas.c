/* SPDX-License-Identifier: BSD-3-Clause */
/* The symbols that programs call. Each one looks at the sizes and then either uses the GPU or calls the function
 * of the same name that the program would have reached without this library. */
#define _GNU_SOURCE
#include "liftblas.h"
#include <dlfcn.h>
#include <errno.h>
#include <fenv.h>
#include <link.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(void *) == 8 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "64-bit little-endian systems only");
#define EXPORT __attribute__((visibility("default")))

/* Integers of cblas functions travel through this library as whole 64-bit registers or stack slots, whatever the width of the
 * caller's integers. So the CPU library always gets exactly what the caller passed. */
typedef void fortran_gemm(const char *, const char *, const void *, const void *, const void *, const void *, const void *, const void *,
                          const void *, const void *, const void *, void *, const void *, size_t, size_t);
typedef void c_sgemm(int, int, int, int64_t, int64_t, int64_t, float, const void *, int64_t, const void *, int64_t, float, void *, int64_t);
typedef void c_dgemm(int, int, int, int64_t, int64_t, int64_t, double, const void *, int64_t, const void *, int64_t, double, void *, int64_t);

enum { ROW_MAJOR = 101, COLUMN_MAJOR = 102, PLAIN = 111, TRANSPOSED = 112, CONJUGATED = 113 };
enum width { UNKNOWN, INT32, INT64 };
enum number { SINGLE = sizeof(float), DOUBLE = sizeof(double) };

/* ---- the next library ---- */

enum { CALL_SITES = 256, PROBES = 8 };
struct next { _Atomic(void *) site; _Atomic(void *) function; };

/* Set while the CPU library works on a large product: it may call its own gemm through the symbol table, which is not for us.
 * Not set for wrong arguments, because an error handler may leave with longjmp(). */
static __thread bool forwarding;

struct names { char *list[1024]; size_t count; };

static void *own(void *function)
{
	struct dl_find_object mine, theirs;
	if (!function || _dl_find_object((void *)own, &mine) || _dl_find_object(function, &theirs))
		return NULL;
	return mine.dlfo_link_map == theirs.dlfo_link_map ? NULL : function;
}

static int note_name(struct dl_phdr_info *info, size_t size, void *context)
{
	struct names *n = context;
	(void)size;
	if (info->dlpi_name && *info->dlpi_name && n->count < sizeof(n->list) / sizeof(n->list[0]) && (n->list[n->count] = strdup(info->dlpi_name)))
		n->count++;
	return 0;
}

/* The names are only noted while the loader holds its list. dlopen() at that point would take the loader's locks in the wrong
 * order, and hang if another thread loads a library. */
static void *find_anywhere(const char *name)
{
	struct names n = {.count = 0};
	void *function = NULL;
	dl_iterate_phdr(note_name, &n);
	for (size_t i = 0; i < n.count; i++) {
		void *library = function ? NULL : dlopen(n.list[i], RTLD_LAZY | RTLD_NOLOAD);
		function = library ? own(dlsym(library, name)) : function;
		if (library && !function)
			dlclose(library);
		free(n.list[i]);
	}
	return function;
}

/* First the libraries that all of the program shares, then the ones that only the caller sees (Python modules bring their BLAS
 * this way), then any that is loaded. */
static void *find_next(const char *name, void *site)
{
	void *function = own(dlsym(RTLD_NEXT, name));
	struct dl_find_object caller;
	if (!function && _dl_find_object(site, &caller) == 0) {
		void *library = dlopen(caller.dlfo_link_map->l_name, RTLD_LAZY | RTLD_NOLOAD);
		function = library ? own(dlsym(library, name)) : NULL;
	}
	if (!function)
		function = find_anywhere(name);
	if (!function) { /* without this library the loader would have ended the program here, for the same reason */
		fprintf(stderr, "liftblas: no other library with %s is loaded\n", name);
		abort();
	}
	struct dl_find_object home;
	if (_dl_find_object(function, &home) == 0)
		(void)dlopen(home.dlfo_link_map->l_name, RTLD_LAZY | RTLD_NOLOAD); /* never closed: the address is remembered */
	return function;
}

/* site: where the call came from. A program has few such places, so the answer is remembered for each. */
static void *next_function(struct next table[CALL_SITES], const char *name, void *site)
{
	void *function;
	for (size_t i = 0; i < PROBES; i++) {
		struct next *entry = &table[(((uintptr_t)site >> 2) + i) % CALL_SITES];
		void *known = atomic_load_explicit(&entry->site, memory_order_relaxed);
		if (known == site && (function = atomic_load_explicit(&entry->function, memory_order_acquire)))
			return function;
		if (known)
			continue;
		function = find_next(name, site);
		if (atomic_compare_exchange_strong(&entry->site, &known, site)) /* an entry never changes again */
			atomic_store_explicit(&entry->function, function, memory_order_release);
		return function;
	}
	return find_next(name, site);
}

/* Fedora has libraries with 64-bit integers that use the plain names. Their file name is the only sign. */
static enum width width_of(void *function)
{
	static const char *const wide[] = {"libflexiblas64.", "libopenblas64", "libopenblaso64", "libopenblasp64", "libblas64.", "libcblas64."};
	struct dl_find_object o;
	if (_dl_find_object(function, &o))
		return UNKNOWN;
	const char *path = o.dlfo_link_map->l_name, *slash = strrchr(path, '/'), *file = slash ? slash + 1 : path;
	for (size_t i = 0; i < sizeof(wide) / sizeof(wide[0]); i++)
		if (!strncmp(file, wide[i], strlen(wide[i])))
			return INT64;
	return INT32;
}

/* ---- arguments ---- */

/* Wrong arguments, empty products and alpha = 0 are the CPU library's business: it reports errors in its own way.
 * g->n stays 0 for them. */
static size_t try_gpu(int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldb, int64_t ldc, struct gemm *g)
{
	const int64_t most = (int64_t)1 << 40;
	if (m <= 0 || n <= 0 || k <= 0 || lda > most || ldb > most || ldc > most || g->alpha == 0)
		return 0;
	/* With an infinite alpha the result depends on the order in which the CPU library multiplies. The GPU only rounds to nearest. */
	if (g->bytes == DOUBLE && (!isfinite(g->alpha) || fegetround() != FE_TONEAREST))
		return 0;
	if (lda < (g->transposed_a ? k : m) || ldb < (g->transposed_b ? n : k) || ldc < m)
		return 0;
	if (((uintptr_t)g->a | (uintptr_t)g->b | (uintptr_t)g->c) % g->bytes || !g->a || !g->b || !g->c)
		return 0;
	g->m = (size_t)m, g->n = (size_t)n, g->k = (size_t)k;
	g->lda = (size_t)lda, g->ldb = (size_t)ldb, g->ldc = (size_t)ldc;
	/* A thread that is cancelled in the middle would keep the GPU for itself for ever. And the program may trap floating-point
	 * exceptions, or look at their flags or at errno: it must not notice those of our own arithmetic and of the driver. The exceptions
	 * of the result come last, when the GPU is free again, because a trap may never return. Nor may its rounding mode or a processor
	 * that flushes subnormal numbers to zero change our own arithmetic. Only C = beta C + alpha T follows these settings. */
	const int number = errno;
	int before;
	fenv_t program, quiet; /* quiet: the same without traps */
	pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &before);
	feholdexcept(&program);
	fegetenv(&quiet);
	fesetenv(FE_DFL_ENV);
	g->environment = &quiet;
	const size_t done = gemm_wanted(g) ? gemm_run(g) : 0;
	const int raised = done ? fetestexcept(FE_ALL_EXCEPT) : 0;
	g->environment = NULL;
	fesetenv(&program);
	errno = number;
	pthread_setcancelstate(before, NULL);
	feraiseexcept(raised);
	return done;
}

/* A cheap look before anything else: small products must not notice this library. */
static bool too_small(int64_t m, int64_t n, int64_t k)
{
	const double least = 128.0 * 128 * 128;
	return config()->mode != MODE_FORCE && (double)m * (double)n * (double)k < least;
}

static int64_t integer(const void *p, enum width w) { return w == INT64 ? *(const int64_t *)p : *(const int32_t *)p; }

static int transposition(char c)
{
	switch (c) {
	case 'N': case 'n': return 0;
	case 'T': case 't': case 'C': case 'c': return 1;
	default: return -1;
	}
}

static double real(const void *p, enum number t) { return t == DOUBLE ? *(const double *)p : *(const float *)p; }

static void fortran_call(struct next *table, const char *name, enum number t, enum width w, void *site, const char *ta, const char *tb, const void *m,
                         const void *n, const void *k, const void *alpha, const void *a, const void *lda, const void *b, const void *ldb,
                         const void *beta, void *c, const void *ldc)
{
	fortran_gemm *next = (fortran_gemm *)next_function(table, name, site);
	size_t done = 0;
	struct gemm g = {0};
	if (!forwarding && !too_small(integer(m, INT32), integer(n, INT32), integer(k, INT32))) {
		const int na = transposition(*ta), nb = transposition(*tb);
		w = w == UNKNOWN ? width_of((void *)next) : w;
		g = (struct gemm){.transposed_a = na == 1, .transposed_b = nb == 1, .bytes = t, .alpha = real(alpha, t), .beta = real(beta, t),
			.a = a, .b = b, .c = c};
		if (na >= 0 && nb >= 0 && w != UNKNOWN)
			done = try_gpu(integer(m, w), integer(n, w), integer(k, w), integer(lda, w), integer(ldb, w), integer(ldc, w), &g);
	}
	if (done && done == g.n)
		return;
	const int64_t rest = (int64_t)(g.n - done); /* 64 bits whatever the width: right for a library that was not recognised too */
	if (done) {
		const struct gemm left = gemm_columns(&g, done, g.n - done);
		n = &rest, b = left.b, c = left.c;
	}
	const bool outer = forwarding;
	forwarding = outer || g.n;
	next(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, 1, 1);
	forwarding = outer;
}

static int64_t narrow(int64_t v, enum width w) { return w == INT64 ? v : (int32_t)v; }

static void c_call(struct next *table, const char *name, enum number t, enum width w, void *site, int order, int ta, int tb, int64_t m, int64_t n,
                   int64_t k, double alpha, const void *a, int64_t lda, const void *b, int64_t ldb, double beta, void *c, int64_t ldc)
{
	void *next = next_function(table, name, site);
	struct gemm g = {0};
	const bool valid = (order == ROW_MAJOR || order == COLUMN_MAJOR) && ta >= PLAIN && ta <= CONJUGATED && tb >= PLAIN && tb <= CONJUGATED;
	if (!forwarding && valid && !too_small((int32_t)m, (int32_t)n, (int32_t)k) &&
	    (w = w == UNKNOWN ? width_of(next) : w) != UNKNOWN) {
		const bool by_row = order == ROW_MAJOR;
		const int64_t mm = narrow(m, w), nn = narrow(n, w), la = narrow(lda, w), lb = narrow(ldb, w), lc = narrow(ldc, w);
		/* C = op(A) op(B) by rows is C' = op(B)' op(A)' by columns */
		g = (struct gemm){.transposed_a = (by_row ? tb : ta) != PLAIN, .transposed_b = (by_row ? ta : tb) != PLAIN,
			.bytes = t, .alpha = alpha, .beta = beta, .a = by_row ? b : a, .b = by_row ? a : b, .c = c};
		const size_t done = by_row ? try_gpu(nn, mm, narrow(k, w), lb, la, lc, &g) : try_gpu(mm, nn, narrow(k, w), la, lb, lc, &g);
		if (done && done == g.n)
			return;
		if (done) {
			const struct gemm left = gemm_columns(&g, done, g.n - done);
			*(by_row ? &m : &n) = (int64_t)left.n;
			*(by_row ? &a : &b) = left.b;
			c = left.c;
		}
	}
	const bool outer = forwarding;
	forwarding = outer || g.n;
	if (t == DOUBLE)
		((c_dgemm *)next)(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
	else
		((c_sgemm *)next)(order, ta, tb, m, n, k, (float)alpha, a, lda, b, ldb, (float)beta, c, ldc);
	forwarding = outer;
}

/* ---- names ---- */

#define FORTRAN(name, number, width) \
	EXPORT void name(const char *ta, const char *tb, const void *m, const void *n, const void *k, const void *alpha, const void *a, \
	                 const void *lda, const void *b, const void *ldb, const void *beta, void *c, const void *ldc) \
	{ \
		static struct next table[CALL_SITES]; \
		fortran_call(table, #name, number, width, __builtin_return_address(0), ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc); \
	}
#define CBLAS(name, real, number, width) \
	EXPORT void name(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, real alpha, const void *a, int64_t lda, const void *b, \
	                 int64_t ldb, real beta, void *c, int64_t ldc) \
	{ \
		static struct next table[CALL_SITES]; \
		c_call(table, #name, number, width, __builtin_return_address(0), order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc); \
	}
FORTRAN(sgemm_, SINGLE, UNKNOWN)
CBLAS(cblas_sgemm, float, SINGLE, UNKNOWN)
FORTRAN(sgemm_64_, SINGLE, INT64)           /* OpenBLAS with the suffix 64_ */
CBLAS(cblas_sgemm64_, float, SINGLE, INT64)
FORTRAN(scipy_sgemm_, SINGLE, INT32)        /* the OpenBLAS inside NumPy and SciPy wheels */
CBLAS(scipy_cblas_sgemm, float, SINGLE, INT32)
FORTRAN(scipy_sgemm_64_, SINGLE, INT64)
CBLAS(scipy_cblas_sgemm64_, float, SINGLE, INT64)
FORTRAN(dgemm_, DOUBLE, UNKNOWN)
CBLAS(cblas_dgemm, double, DOUBLE, UNKNOWN)
FORTRAN(dgemm_64_, DOUBLE, INT64)
CBLAS(cblas_dgemm64_, double, DOUBLE, INT64)
FORTRAN(scipy_dgemm_, DOUBLE, INT32)
CBLAS(scipy_cblas_dgemm, double, DOUBLE, INT32)
FORTRAN(scipy_dgemm_64_, DOUBLE, INT64)
CBLAS(scipy_cblas_dgemm64_, double, DOUBLE, INT64)

__attribute__((destructor)) static void at_unload(void) { gemm_summary(); }
