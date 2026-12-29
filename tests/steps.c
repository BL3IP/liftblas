/* SPDX-License-Identifier: BSD-3-Clause */
/* The steps of DGEMM on the GPU.
 * steps [SECONDS [SEED]]: random shapes, steps, transposes, exponents, scales and numbers of planes. Every entry must be bit for bit
 * that of the exact model.
 * steps serve: products for oracle.py, with the scales and planes of the rule.
 * steps wide: a product that needs more than USUAL_PLANES planes, and then an ordinary one. The exit code is 0 if the GPU does the first
 * one, and 3 if the CPU must. */
#include "jobs.h"
#include "model.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t state = 88172645463325252u;
static uint64_t draw(void) { state ^= state << 13; state ^= state >> 7; return state ^= state << 17; }
static size_t below(size_t n) { return draw() % n; }

enum kind { UNIFORM, SPREAD, INTEGERS, TIES, ZEROS, TINY, HUGE_ONES, KINDS };
static const char *const names[KINDS] = {"uniform", "spread", "integers", "ties", "many zeros", "subnormal", "huge"};

static double number(enum kind kind)
{
	const double part = (1 + (double)(draw() >> 12) * 0x1p-52) * (draw() & 1 ? 1 : -1), few[] = {1, 1 + 0x1p-52, 1.5, 1.25, 1 + 0x3p-52, -1.5, -1 - 0x1p-52, 1.75};
	switch (kind) {
	case SPREAD: return ldexp(part, -(int)below(200));
	case INTEGERS: return (double)below(2000) - 1000;
	case TIES: return few[below(8)];
	case ZEROS: return below(8) ? (draw() & 1 ? 0.0 : -0.0) : part;
	case TINY: return ldexp(part, -1010 - (int)below(66));
	case HUGE_ONES: return ldexp(part, 1000 - (int)below(40));
	default: return part;
	}
}

struct matrix { double *data; size_t row_step, depth_step; };

/* Gaps between the lines hold NaN: nobody may look at them. */
static struct matrix fresh(size_t rows, size_t depth, enum kind kind, int lift)
{
	const bool by_row = draw() & 1;
	const size_t gap = below(3) ? 0 : below(20), ld = (by_row ? depth : rows) + gap;
	struct matrix x = {malloc(8 * ld * (by_row ? rows : depth)), by_row ? ld : 1, by_row ? 1 : ld};
	for (size_t i = 0; i < ld * (by_row ? rows : depth); i++)
		x.data[i] = NAN;
	const int move = kind == TINY || kind == HUGE_ONES ? 0 : (int)below(600) - 300 + lift;
	for (size_t i = 0; i < rows; i++) {
		const int own = kind == TINY || kind == HUGE_ONES ? 0 : (int)below(100) - 50;
		const bool empty = below(20) == 0;
		for (size_t p = 0; p < depth; p++)
			x.data[i * x.row_step + p * x.depth_step] = empty ? 0 : ldexp(number(kind), move + own);
	}
	return x;
}

static unsigned long several, too_large; /* products that came in several blocks of columns, or did not fit into the limit of memory */
struct expected { const double *t; size_t rows, wrong, seen, blocks; };

/* Half of the times the GPU has finished the next columns before anybody looks at these ones: they must not be in the same place. */
static void compare(void *context, const double *t, size_t ld, size_t first, size_t columns)
{
	struct expected *e = context;
	if (draw() & 1)
		wait_for_all();
	several += e->blocks++ == 1;
	for (size_t j = 0; j < columns; j++)
		for (size_t i = 0; i < e->rows; i++) {
			const double *got = t + i + j * ld, *want = e->t + i + (first + j) * e->rows;
			if (memcmp(got, want, 8) && ++e->wrong < 4)
				printf("  (%zu, %zu): %a, should be %a\n", i, first + j, *got, *want);
		}
	e->seen += columns;
}

/* Exponents that use all the room which so many planes give, or a little less */
static void choose_scales(const struct facts *f, size_t lines, size_t depth, double room, int32_t *scale)
{
	const double limit = sqrt(room) - 0.5 * sqrt((double)depth);
	for (size_t i = 0; i < lines; i++) {
		const double size = sqrt(f[i].n2) * (1 + 0x1p-10);
		scale[i] = f[i].nonzero ? (int)floor(log2(limit / size)) - ((int)f[i].most - 1023) - (int)(below(2) ? 0 : below(12)) : (int)below(50);
	}
}

static bool right_facts(const struct facts *f, const double *line, size_t step, size_t depth)
{
	struct facts w = {.least = 4000, .lowest = 4000};
	double sum = 0, squares = 0;
	for (int pass = 0; pass < 2; pass++)
		for (size_t p = 0; p < depth; p++) {
			uint64_t bits;
			memcpy(&bits, &line[p * step], 8);
			const uint32_t field = bits >> 52 & 0x7ff;
			if (!(bits << 1))
				continue;
			if (!pass) {
				w.most = field > w.most ? field : w.most;
				continue;
			}
			const double size = ldexp(fabs(line[p * step]), 1023 - (int)w.most);
			sum += size, squares += size * size;
			w.nonzero++;
			w.least = field < w.least ? field : w.least;
			const uint32_t last = (field ? field : 1) + (uint32_t)__builtin_ctzll(bits | 1ull << 52);
			w.lowest = (field || bits << 12) && last < w.lowest ? last : w.lowest;
			for (uint32_t t = 0; t < 32; t++)
				w.at_least[t] += field && field + t >= w.most;
		}
	/* the scan takes subnormal numbers for larger ones, up to the smallest normal one */
	const double above = 1 + (double)(depth + 3) * 0x1p-23, more = 1 + 0x1p-19,
		tail = (double)depth * (0x1p-60 + ldexp(w.least ? 0 : 1, 1 - (int)w.most));
	const bool same = f->most == w.most && f->nonzero == w.nonzero && f->least == w.least && f->lowest == w.lowest && !memcmp(f->at_least, w.at_least, sizeof(w.at_least));
	const bool norms = w.most == 0 || (f->n1 * above >= sum && f->n1 <= sum * above * more + tail && f->n2 * above >= squares && f->n2 <= squares * above * more * more + tail);
	if (!same || !norms)
		printf("  most %u %u, nonzero %u %u, least %u %u, lowest %u %u, n1 %.9g %.9g, n2 %.9g %.9g\n", f->most, w.most, f->nonzero, w.nonzero,
		       f->least, w.least, f->lowest, w.lowest, f->n1, sum, f->n2, squares);
	return same && norms;
}

static bool one_product(size_t rows, size_t columns, size_t depth, enum kind ka, enum kind kb, uint32_t planes)
{
	const struct matrix a = fresh(rows, depth, ka, 0), b = fresh(columns, depth, kb, ka == HUGE_ONES ? -400 : 0);
	struct product q = {{a.data, rows, a.row_step, a.depth_step}, {b.data, columns, b.row_step, b.depth_step}, depth, 8};
	double *want = malloc(8 * rows * columns), room = 0.5 * (1 - 0x1p-12);
	size_t wrong_facts = 0;
	for (uint32_t i = 0; i < planes; i++)
		room *= moduli[i];
	struct expected e = {.t = want, .rows = rows};
	const struct facts *f = gpu64_begin(&q) ? gpu64_scan(&q) : NULL;
	if (!f) { /* with a small limit of memory that is right for some shapes */
		const bool allowed = config()->max_memory < 256 << 20 && (rows + 32) * depth * MOST_PLANES > config()->max_memory / 8;
		if (!allowed)
			printf("WRONG   not on the GPU: %zu x %zu x %zu\n", rows, columns, depth);
		too_large++;
		free(a.data), free(b.data), free(want);
		return allowed;
	}
	for (size_t i = 0; i < rows; i++)
		wrong_facts += !right_facts(&f[i], a.data + i * a.row_step, a.depth_step, depth);
	for (size_t j = 0; j < columns; j++)
		wrong_facts += !right_facts(&f[rows + j], b.data + j * b.row_step, b.depth_step, depth);
	int32_t *scale = gpu64_scales();
	if (0.5 * sqrt((double)depth) * 4 < sqrt(room)) {
		choose_scales(f, rows, depth, room, scale);
		choose_scales(f + rows, columns, depth, room, scale + rows);
		for (size_t j = 0; j < columns; j++)
			for (size_t i = 0; i < rows; i++)
				want[i + j * rows] = model_entry(a.data + i * a.row_step, a.depth_step, b.data + j * b.row_step, b.depth_step, depth, scale[i], scale[rows + j]);
		gpu64_multiply(&q, planes, compare, &e);
	} else {
		e.seen = columns;
	}
	gpu_end();
	const bool good = !wrong_facts && !e.wrong && e.seen == columns;
	if (!good)
		printf("WRONG   %zu x %zu x %zu, %u planes, A %s, B %s: %zu wrong facts, %zu wrong entries, %zu columns\n", rows, columns, depth, planes, names[ka], names[kb],
		       wrong_facts, e.wrong, e.seen);
	free(a.data), free(b.data), free(want);
	return good;
}

/* All numbers are -1: each digit is as large as it can be, and so is each sum of products for the longest k. */
static bool fullest_sums(size_t depth, uint32_t planes)
{
	enum { ROWS = 33, COLUMNS = 35 };
	double *a = malloc(8 * depth * COLUMNS), want[ROWS * COLUMNS];
	for (size_t i = 0; i < depth * COLUMNS; i++)
		a[i] = -1;
	for (size_t i = 0; i < ROWS * COLUMNS; i++)
		want[i] = (double)depth;
	struct product q = {{a, ROWS, depth, 1}, {a, COLUMNS, depth, 1}, depth, 8};
	struct expected e = {.t = want, .rows = ROWS};
	const bool begun = gpu64_begin(&q);
	if (begun && gpu64_scan(&q)) {
		memset(gpu64_scales(), 0, 4 * (ROWS + COLUMNS));
		gpu64_multiply(&q, planes, compare, &e);
	}
	if (begun)
		gpu_end();
	free(a);
	const bool allowed = depth <= 66051, good = allowed ? e.seen == COLUMNS && !e.wrong : !begun;
	if (!good)
		printf("WRONG   k = %zu, %u planes: %s, %zu columns, %zu wrong entries\n", depth, planes, begun ? "begun" : "refused", e.seen, e.wrong);
	return good;
}

/* Products that the rule must refuse, in turn with others, from several threads: the first kind leaves C as it was, the second is right. */
enum { WAYS = 3, REFUSAL_ROWS = 130, REFUSAL_COLUMNS = 170, REFUSAL_DEPTH = 90, TURNS = 24, WORKERS = 6 };
struct refusals { double *a[WAYS], *b[WAYS], *want; };

static void *in_turn(void *context)
{
	const struct refusals *r = context;
	const size_t count = REFUSAL_ROWS * REFUSAL_COLUMNS;
	double *c = malloc(8 * count);
	size_t wrong = 0;
	for (int i = 0; i < TURNS; i++) {
		const int way = i % WAYS;
		for (size_t j = 0; j < count; j++)
			c[j] = 7;
		const size_t done = gemm_run(&(struct gemm){.bytes = 8, .m = REFUSAL_ROWS, .n = REFUSAL_COLUMNS, .k = REFUSAL_DEPTH, .lda = REFUSAL_ROWS,
			.ldb = REFUSAL_DEPTH, .ldc = REFUSAL_ROWS, .alpha = 1, .beta = 0, .a = r->a[way], .b = r->b[way], .c = c});
		bool good = done == (way ? 0 : REFUSAL_COLUMNS) && !fetestexcept(FE_ALL_EXCEPT); /* C is exact, our own steps are not */
		for (size_t j = 0; j < count; j++)
			good = good && c[j] == (way ? 7 : r->want[j]);
		wrong += !good;
	}
	free(c);
	return (void *)wrong;
}

static bool refusals(void)
{
	const size_t of_a = REFUSAL_ROWS * REFUSAL_DEPTH, of_b = REFUSAL_COLUMNS * REFUSAL_DEPTH;
	struct refusals r = {.want = calloc(REFUSAL_ROWS * REFUSAL_COLUMNS, 8)};
	pthread_t threads[WORKERS];
	size_t wrong = 0;
	for (int way = 0; way < WAYS; way++)
		r.a[way] = malloc(8 * of_a), r.b[way] = malloc(8 * of_b);
	for (size_t i = 0; i < of_a; i++) {
		r.a[0][i] = r.a[1][i] = (double)below(15) - 7;
		r.a[2][i] = ldexp(r.a[0][i], i / REFUSAL_ROWS % 2 ? 300 : -300); /* large numbers meet small ones of B */
	}
	r.a[1][of_a - 1] = NAN; /* the last number of all */
	for (size_t i = 0; i < of_b; i++) {
		r.b[0][i] = r.b[1][i] = (double)below(15) - 7;
		r.b[2][i] = ldexp(r.b[0][i], i % REFUSAL_DEPTH % 2 ? -300 : 300);
	}
	for (size_t j = 0; j < REFUSAL_COLUMNS; j++)
		for (size_t p = 0; p < REFUSAL_DEPTH; p++)
			for (size_t i = 0; i < REFUSAL_ROWS; i++)
				r.want[i + j * REFUSAL_ROWS] += r.a[0][i + p * REFUSAL_ROWS] * r.b[0][p + j * REFUSAL_DEPTH];
	for (int i = 0; i < WORKERS; i++)
		pthread_create(&threads[i], NULL, in_turn, &r);
	for (int i = 0; i < WORKERS; i++) {
		void *result;
		pthread_join(threads[i], &result);
		wrong += (size_t)result;
	}
	for (int way = 0; way < WAYS; way++)
		free(r.a[way]), free(r.b[way]);
	free(r.want);
	printf("%d products in %d threads, two of three refused: %zu wrong\n", TURNS * WORKERS, WORKERS, wrong);
	return !wrong;
}

struct request { uint32_t rows, columns, depth, most; };

static void keep(void *context, const double *t, size_t ld, size_t first, size_t columns)
{
	const struct expected *e = context;
	for (size_t j = 0; j < columns; j++)
		memcpy((double *)e->t + (first + j) * e->rows, t + j * ld, 8 * e->rows);
}

/* Standard input: a request, the rows of A, the columns of B. Standard output: planes (0: refused), scales, T by columns. */
static int serve(void)
{
	struct request r;
	while (fread(&r, sizeof(r), 1, stdin) == 1) {
		const size_t lines = r.rows + r.columns;
		double *a = malloc(8ul * r.rows * r.depth), *b = malloc(8ul * r.columns * r.depth), *t = calloc(r.rows * r.columns, 8);
		int32_t *scales = calloc(lines, 4);
		if (fread(a, 8ul * r.depth, r.rows, stdin) != r.rows || fread(b, 8ul * r.depth, r.columns, stdin) != r.columns)
			return 1;
		struct product q = {{a, r.rows, r.depth, 1}, {b, r.columns, r.depth, 1}, r.depth, 8};
		struct expected e = {.t = t, .rows = r.rows};
		const struct facts *f = gpu64_begin(&q) ? gpu64_scan(&q) : NULL;
		if (!f)
			return 1;
		uint32_t planes = rule_planes(f, r.rows, r.columns, r.depth, r.most, gpu64_scales());
		memcpy(scales, gpu64_scales(), planes ? 4 * lines : 0);
		if (planes && gpu64_multiply(&q, planes, keep, &e) != r.columns)
			return 1;
		gpu_end();
		fwrite(&planes, 4, 1, stdout), fwrite(scales, 4, lines, stdout), fwrite(t, 8, r.rows * r.columns, stdout);
		fflush(stdout);
		free(a), free(b), free(t), free(scales);
	}
	return 0;
}

/* Large numbers of A meet small ones of B, so the scales must hold more digits. */
static int wide(void)
{
	enum { SIZE = 150, LIFT = 20 };
	static double a[SIZE * SIZE], b[SIZE * SIZE], c[SIZE * SIZE];
	for (size_t i = 0; i < SIZE; i++)
		for (size_t p = 0; p < SIZE; p++) {
			a[i + p * SIZE] = ldexp(number(UNIFORM), p % 2 ? LIFT : -LIFT);
			b[p + i * SIZE] = ldexp(number(UNIFORM), p % 2 ? -LIFT : LIFT);
		}
	struct gemm g = {.bytes = 8, .m = SIZE, .n = SIZE, .k = SIZE, .lda = SIZE, .ldb = SIZE, .ldc = SIZE, .alpha = 1, .beta = 0, .a = a, .b = b, .c = c};
	const size_t done = gemm_wanted(&g) ? gemm_run(&g) : SIZE + 1;
	g.b = a;
	for (size_t i = 0; i < SIZE * SIZE; i++)
		a[i] = number(UNIFORM);
	printf("%zu of %d columns on the GPU, and %zu of an ordinary product\n", done, SIZE, gemm_wanted(&g) ? gemm_run(&g) : 0);
	return done == SIZE ? 0 : done == 0 ? 3 : 1;
}

int main(int argc, char **argv)
{
	if (argc > 1 && !strcmp(argv[1], "wide"))
		return wide();
	if (argc > 1 && !strcmp(argv[1], "serve"))
		return gpu_start() ? serve() : 77;
	const double seconds = argc > 1 ? atof(argv[1]) : 20;
	const time_t begin = time(NULL);
	unsigned long count = 0, bad = 0;
	state ^= argc > 2 ? strtoull(argv[2], NULL, 10) * 0x9e3779b97f4a7c15u : 0;
	if (!gpu_start())
		return puts("no GPU"), 77;
	for (uint32_t planes = 4; planes <= MOST_PLANES && config()->max_memory >= 256 << 20; planes += 8, count++) /* they need long lines */
		bad += !fullest_sums(66051, planes);
	bad += !fullest_sums(66052, 4);
	/* With 8 MiB these are for one or the other size of the hardware's matrices: A in blocks of rows, and several parts of B for each. */
	for (uint32_t planes = 13; planes <= 18 && config()->max_memory < 256 << 20; planes++, count++)
		bad += !one_product(200, 520, 1000, UNIFORM, SPREAD, planes);
	/* Random numbers for the shape of long k, and more rows and columns than one workgroup has. Such a sum takes the CPU a second. The
	 * shaders fill k up to a multiple of 64 or 128: every second product also has numbers in the last places. */
	for (int i = 0; i < 4 && config()->max_memory >= 256 << 20; i++, count++) {
		const size_t depth = 6145 + 4600 * (size_t)i + below(50);
		bad += !one_product(97 + below(16), 65 + below(8), i % 2 ? depth : (depth + 127) / 128 * 128 - below(8), UNIFORM, SPREAD, (const uint32_t[]){17, 8, 28, 14}[i]);
	}
	bad += !refusals();
	for (; difftime(time(NULL), begin) < seconds && bad < 5; count++) {
		const size_t steps = below(3) ? 2000000 : 200000, depth = 1 + below(below(4) ? 600 : below(2) ? 5000 : 8), rows = 1 + below(200), most = steps / depth / rows + 1;
		bad += !one_product(rows, 1 + below(most < 4000 ? most : 4000), depth, below(KINDS), below(KINDS - 2), 4 + (uint32_t)below(MOST_PLANES - 3));
	}
	printf("%lu products on %s, %lu in several blocks, %lu too large for the limit of memory, %lu wrong\n", count, gpu_name(), several, too_large, bad);
	return bad != 0 || (config()->max_memory < 256 << 20 && !several);
}
