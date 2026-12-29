/* SPDX-License-Identifier: BSD-3-Clause */
/* FP64 products on a GPU without FP64. Each row of A and each column of B is multiplied by a power of two and rounded to integers.
 * The hardware multiplies their residues for some small moduli without any error, one plane for each modulus, and the remainder
 * theorem gives the product of the integers back. So there are only two roundings: of the operands, which rule.c limits, and of the
 * result. Nothing here depends on the number of blocks or jobs: the same operands always give the same bits. */
#include "jobs.h"
#include "exact.h"
#include "model.h"
#include <math.h>
#include <string.h>

enum { LEAST_PARTS = 4, MOST_PARTS = 7, SHAPES = 2, MOST_LENGTH = 66051 /* of k: the sums stay below 2^32 */ };
enum { SEGMENT = 240, UNITS = 4 }; /* as in the shaders */
static const size_t MOST_COLUMNS = 2048, LEAST_COLUMNS = 128; /* of B at once */
static const double PART_COST = 3e5;           /* each part of B costs as much time as splitting so many numbers */
static const double PRODUCT_FLOPS = 0.11, SPLIT_FLOPS = 55, JOIN_FLOPS = 48, SCAN_FLOPS = 300; /* cost of a step for one number and plane */

/* A workgroup is wa x wb subgroups with tiles of ra x rb matrices. turn: units of k in one turn of the loop. */
struct shape { uint32_t ra, rb, wa, wb, turn; };
static const struct shape shapes[SHAPES] = {{2, 2, 2, 2, 4}, {3, 2, 2, 2, 1}}; /* the second one for long k, where the first one leaves the cache */
static const size_t LONG = 6144;

static enum { NEW, TESTING, GOOD, BAD } state; /* BAD: the GPU does no DGEMM in this process */
static VkPipeline scan_lines, merge_segments, products[SHAPES], splits[2][VARIANTS][MOST_PARTS + 1][SHAPES], joins[VARIANTS][SHAPES];

struct scan_push { uint64_t src, segments, line_step, depth_step; uint32_t lines, used, count; };
struct merge_push { uint64_t segments, facts; uint32_t lines, count; };
struct split_push { uint64_t src, dst, scale, places, line_step, depth_step; uint32_t lines, used, units, plane; };
struct product_push { uint64_t a, b, digits; uint32_t units, across, down, m, inverse; };
struct join_push { uint64_t digits, t, scale_a, scale_b, places; uint32_t ld, rows, columns, across, plane; };
_Static_assert(sizeof(struct split_push) <= PUSH_BYTES && sizeof(struct join_push) <= PUSH_BYTES, "push constants");

static size_t round_up(size_t value, size_t step) { return (value + step - 1) / step * step; }
static size_t least(size_t a, size_t b) { return a < b ? a : b; }
static size_t groups(size_t value, size_t step) { return (value + step - 1) / step; }

/* ---- memory ---- */

/* One block: rows of A and part columns of B are split at once. The CPU takes columns of T at once, while the GPU fills the next ones. */
struct layout {
	const struct shape *shape;
	uint32_t planes;
	size_t high, wide;            /* rows and columns of T in one workgroup */
	size_t depth, units;          /* k, rounded up, and the units in it */
	size_t rows, part, columns;   /* rows is 0 if there is no way */
	size_t scales;                /* where they are in the shared tables */
};

static size_t segments_of(const struct product *q) { return groups(q->depth, SEGMENT); }
static size_t bytes_segments(const struct product *q) { return (q->a.rows + q->b.rows) * segments_of(q) * 64 + RESERVE; }

/* The shared tables: places in a matrix as 32-bit and 8-bit numbers, scales of rows and columns, facts about them */
static size_t scales_at(void) { return 4096; }
static size_t known_scales_at(void) { return 2048; } /* those of the known products, at most 158 */
static size_t facts_at(const struct product *q) { return scales_at() + round_up((q->a.rows + q->b.rows) * 4, 256); }
static size_t bytes_tables(const struct product *q) { return facts_at(q) + (q->a.rows + q->b.rows) * sizeof(struct facts); }
/* The tables of an earlier product may be larger than that by so much, and are kept. The layout counts with it, whether they are or not:
 * where a product is done must not depend on the ones before it. */
static size_t spare_tables(void) { return config()->max_memory / 128; }

static struct layout empty_layout(const struct shape *s, uint32_t planes, size_t depth)
{
	const size_t unit = 16 * device.subgroup / device.exact, whole = round_up(depth, unit * UNITS);
	return (struct layout){.shape = s, .planes = planes, .high = s->ra * s->wa * device.exact, .wide = s->rb * s->wb * device.exact,
		.depth = whole, .units = whole / unit, .scales = scales_at()};
}

static size_t plane_a(const struct layout *l) { return l->rows * l->depth; } /* bytes: one for each number */
static size_t plane_b(const struct layout *l) { return l->part * l->depth; }
static size_t plane_digits(const struct layout *l) { return l->rows * l->part; }

/* A product of one workgroup without its last row and column, to test a chain of pipelines before it works for the caller */
struct known { struct layout l; struct product q; size_t a, b /* its operands lie behind T */, need[WORK_BUFFERS]; };

/* k of the first known product: numbers in every unit of k, and something to fill */
static size_t known_depth(const struct shape *s) { return (s == shapes ? 384 : LONG + 128) - 1; }

static struct known known_product(const struct shape *s, uint32_t planes, size_t depth)
{
	struct known n = {.l = empty_layout(s, planes, depth)};
	n.l.rows = n.l.high, n.l.part = n.l.columns = n.l.wide, n.l.scales = known_scales_at();
	const size_t rows = n.l.high - 1, columns = n.l.wide - 1;
	n.q = (struct product){{NULL, rows, 1, rows}, {NULL, columns, 1, columns}, depth, sizeof(double)};
	n.a = 8 * rows * columns, n.b = n.a + 8 * rows * depth;
	n.need[PACKED_A] = planes * plane_a(&n.l) + RESERVE, n.need[PACKED_B] = planes * plane_b(&n.l) + RESERVE;
	n.need[DIGITS] = planes * plane_digits(&n.l) + RESERVE, n.need[RESULT] = n.b + 8 * columns * depth + RESERVE;
	return n;
}

/* Takes the shape of a block, says how many numbers must be split again for it, or that it does not fit. */
static double try_layout(struct layout *l, const struct product *q, size_t rows, size_t columns, size_t limit)
{
	const size_t used = l->planes * (l->rows * l->depth + l->part * (l->depth + l->rows)), column = 2 * 8 * q->a.rows;
	const size_t parts = limit > used ? (limit - used) / (column * l->part) : 0;
	const bool whole = l->rows == rows;
	if (!parts)
		return INFINITY;
	l->columns = whole ? l->part : least(parts * l->part, columns);
	const double again_a = whole ? 0 : (double)(groups(columns, l->columns) - 1) * (double)rows;
	const double again_b = (double)(groups(rows, l->rows) - 1) * (double)columns;
	return (again_a + again_b) * (double)l->depth + PART_COST * (double)groups(columns, l->part);
}

/* If all of A does not fit, it comes in blocks of rows, and B is split again for each of them. */
static struct layout make_layout(const struct product *q, uint32_t planes)
{
	const struct shape *s = &shapes[q->depth > LONG];
	const struct layout empty = empty_layout(s, planes, q->depth);
	const size_t high = empty.high, wide = empty.wide, rows = round_up(q->a.rows, high), columns = round_up(q->b.rows, wide);
	const size_t taken = bytes_tables(q) + spare_tables() + bytes_segments(q) + WORK_BUFFERS * RESERVE;
	const size_t limit = memory_left() > taken ? memory_left() - taken : 0;
	const struct known n = known_product(s, planes, known_depth(s)); /* it must fit too, whether it has been done already or not */
	struct layout best = empty;
	double best_cost = INFINITY;
	if (n.need[PACKED_A] + n.need[PACKED_B] + n.need[DIGITS] + n.need[RESULT] > limit)
		return best;
	for (size_t height = rows; height; height = height > high ? round_up(height / 2, high) : 0)
		for (size_t part = least(columns, MOST_COLUMNS / wide * wide); part; part = part > LEAST_COLUMNS ? round_up(part / 2, wide) : 0) {
			struct layout l = empty;
			l.rows = height, l.part = part;
			const double cost = try_layout(&l, q, rows, columns, limit);
			if (cost < best_cost)
				best = l, best_cost = cost;
		}
	return best;
}

/* ---- pipelines ---- */

static bool pipeline(VkPipeline *p, const struct code *code, const struct shape *s, bool is_b, uint32_t parts, uint32_t subgroups)
{
	const uint32_t constants[] = {device.subgroup * subgroups, device.exact, device.subgroup, s->ra, s->rb, is_b, parts, s->wa, s->wb, s->turn};
	return *p || create_pipeline(&device, p, code->words, code->size, constants, sizeof(constants) / 4, true);
}

static bool general_pipelines(void)
{
	const struct code scan = {scan_spirv, sizeof(scan_spirv)}, merge = {merge_spirv, sizeof(merge_spirv)};
	return pipeline(&scan_lines, &scan, &shapes[0], false, 0, 1) && pipeline(&merge_segments, &merge, &shapes[0], false, 0, 1);
}

struct chain { VkPipeline split_a, split_b, product, join; };

static bool find_chain(struct chain *c, const struct layout *l, uint32_t variant, uint32_t parts_a, uint32_t parts_b)
{
	const long shape = l->shape - shapes;
	const struct code product = {multiply8_spirv, sizeof(multiply8_spirv)};
	VkPipeline *a = &splits[0][variant][parts_a][shape], *b = &splits[1][variant][parts_b][shape], *join = &joins[variant][shape];
	if (!pipeline(a, &variants[variant].split, l->shape, false, parts_a, 1) || !pipeline(b, &variants[variant].split, l->shape, true, parts_b, 1) ||
	    !pipeline(&products[shape], &product, l->shape, false, 0, l->shape->wa * l->shape->wb) ||
	    !pipeline(join, &variants[variant].join, l->shape, false, 0, 1))
		return say(1, "a shader for DGEMM cannot be made"), false;
	*c = (struct chain){*a, *b, products[shape], *join};
	return true;
}

/* ---- the steps ---- */

/* How many of the groups that are left go into the open job */
static size_t fitting(double cost, size_t left)
{
	const double free = budget_left() / cost;
	return free < 1 ? 1 : free < (double)left ? (size_t)free : left;
}

static bool scan(const struct buffer *from, const struct operand *o, const struct product *q, size_t first_line)
{
	const size_t lanes = device.subgroup, count = segments_of(q), all = groups(o->rows, lanes);
	const double cost = SCAN_FLOPS * (double)lanes * (double)q->depth;
	for (size_t done = 0, now; done < all; done += now) {
		now = fitting(cost, all - done);
		const struct scan_push push = {.src = from->address + done * lanes * o->row_step * 8, .line_step = o->row_step * 8, .depth_step = o->depth_step * 8,
			.segments = work[SEGMENTS].address + (first_line + done * lanes) * count * 64,
			.lines = (uint32_t)(o->rows - done * lanes), .used = (uint32_t)q->depth, .count = (uint32_t)count};
		if (!dispatch(scan_lines, &push, sizeof(push), now, count, cost * (double)now))
			return false;
	}
	return true;
}

/* The shaders load these tables as matrices, to learn which elements each lane holds. */
static void fill_places(void)
{
	const uint32_t all = device.exact * device.exact;
	uint32_t *words = work[TABLES].mapped;
	uint8_t *bytes = (uint8_t *)(words + all);
	for (uint32_t i = 0; i < all; i++)
		words[i] = i, bytes[i] = (uint8_t)i;
}

const struct facts *gpu64_scan(const struct product *q)
{
	const size_t lines = q->a.rows + q->b.rows, need[WORK_BUFFERS] = {[SEGMENTS] = bytes_segments(q), [TABLES] = bytes_tables(q)};
	if (work[TABLES].size > need[TABLES] + spare_tables())
		buffer_destroy(&device, &work[TABLES]);
	if (!reserve(need))
		return NULL;
	fill_places();
	const struct merge_push push = {.segments = work[SEGMENTS].address, .facts = work[TABLES].address + facts_at(q),
		.lines = (uint32_t)lines, .count = (uint32_t)segments_of(q)};
	if (scan(&source_a, &q->a, q, 0) && scan(&source_b, &q->b, q, q->a.rows) && barrier_between_shaders() &&
	    dispatch(merge_segments, &push, sizeof(push), groups(lines, device.subgroup), 1, 0) && barrier_to_cpu() && submit() && wait_for_all())
		return (const struct facts *)((const char *)work[TABLES].mapped + facts_at(q));
	drop_work();
	return NULL;
}

int32_t *gpu64_scales(void) { return (int32_t *)((char *)work[TABLES].mapped + scales_at()); }

/* lines rows of A or columns of B, from first on, to planes of residues */
static bool split(VkPipeline p, const struct layout *l, const struct buffer *from, const struct operand *o, const struct product *q, bool is_b,
                  size_t first, size_t lines)
{
	const size_t width = (is_b ? l->shape->rb : l->shape->ra) * device.exact, all = groups(lines, is_b ? l->wide : l->high) * (is_b ? l->shape->wb : l->shape->wa);
	const double cost = SPLIT_FLOPS * l->planes * (double)width * (double)l->depth;
	for (size_t done = 0, now; done < all; done += now) {
		now = fitting(cost, all - done);
		const size_t line = first + done * width;
		const struct split_push push = {.src = from->address + line * o->row_step * 8, .line_step = o->row_step * 8, .depth_step = o->depth_step * 8,
			.dst = work[is_b ? PACKED_B : PACKED_A].address + done * width * l->depth, .places = work[TABLES].address + 4 * device.exact * device.exact,
			.scale = work[TABLES].address + l->scales + (line + (is_b ? q->a.rows : 0)) * 4,
			.lines = lines > done * width ? (uint32_t)(lines - done * width) : 0, .used = (uint32_t)q->depth, .units = (uint32_t)l->units,
			.plane = (uint32_t)((is_b ? plane_b(l) : plane_a(l)) / 16)};
		if (!dispatch(p, &push, sizeof(push), now * width / device.exact, l->units / UNITS, cost * (double)now))
			return false;
	}
	return true;
}

static bool multiply(VkPipeline p, const struct layout *l, size_t rows, size_t columns)
{
	const size_t across = groups(rows, l->high), all = groups(columns, l->wide);
	const double cost = PRODUCT_FLOPS * 2 * (double)(across * l->high) * (double)l->wide * (double)l->depth;
	for (uint32_t plane = 0; plane < l->planes; plane++)
		for (size_t done = 0, now; done < all; done += now) {
			now = fitting(cost, all - done);
			const struct product_push push = {.a = work[PACKED_A].address + plane * plane_a(l),
				.b = work[PACKED_B].address + plane * plane_b(l) + done * l->wide * l->depth,
				.digits = work[DIGITS].address + plane * plane_digits(l) + done * l->wide * across * l->high,
				.units = (uint32_t)l->units, .across = (uint32_t)(across * l->shape->wa), .down = (uint32_t)(now * l->shape->wb),
				.m = moduli[plane], .inverse = (uint32_t)(((uint64_t)1 << 32) / moduli[plane])};
			if (!dispatch(p, &push, sizeof(push), across, now, cost * (double)now))
				return false;
		}
	return true;
}

static bool join(VkPipeline p, const struct layout *l, const struct product *q, size_t first_row, size_t rows, size_t first_column, size_t columns, uint64_t t)
{
	const size_t width = l->shape->rb * device.exact, across = groups(rows, l->high), all = groups(columns, width);
	const uint64_t scales = work[TABLES].address + l->scales;
	const double cost = JOIN_FLOPS * l->planes * (double)(across * l->high) * (double)width;
	for (size_t done = 0, now; done < all; done += now) {
		now = fitting(cost, all - done);
		const size_t before = done * width;
		const struct join_push push = {.digits = work[DIGITS].address + before * across * l->high, .t = t + (first_row + before * q->a.rows) * 8,
			.scale_a = scales + first_row * 4, .scale_b = scales + (q->a.rows + first_column + before) * 4, .places = work[TABLES].address,
			.ld = (uint32_t)q->a.rows, .rows = (uint32_t)rows, .columns = (uint32_t)(columns - before),
			.across = (uint32_t)(across * l->shape->wa), .plane = (uint32_t)(plane_digits(l) / 16)};
		if (!dispatch(p, &push, sizeof(push), across * l->shape->wa, now, cost * (double)now))
			return false;
	}
	return true;
}

/* columns of T, from first on, to address t. A step only has to wait for the products before it: the digits of one part of B are joined
 * while the next part is split. */
static bool record(const struct chain *c, const struct layout *l, const struct product *q, const struct buffer *a, const struct buffer *b,
                   size_t first, size_t columns, uint64_t t)
{
	for (size_t row = 0; row < q->a.rows; row += l->rows) {
		const size_t rows = least(l->rows, q->a.rows - row);
		if ((l->rows < q->a.rows || !first) && !split(c->split_a, l, a, &q->a, q, false, row, rows))
			return false;
		for (size_t column = 0; column < columns; column += l->part) {
			const size_t part = least(l->part, columns - column);
			if (!split(c->split_b, l, b, &q->b, q, true, first + column, part) || !barrier_between_shaders() ||
			    !multiply(c->product, l, rows, part) || !barrier_between_shaders() ||
			    !join(c->join, l, q, row, rows, first + column, part, t + column * q->a.rows * 8))
				return false;
		}
	}
	return barrier_to_cpu() && submit();
}

/* ---- known products ---- */

enum { ROW_KINDS = 5, COLUMN_KINDS = 7 }; /* lines of the same kind hold the same numbers, so only so many entries differ */

static double *known_a(const struct known *n) { return (double *)((char *)work[RESULT].mapped + n->a); }
static double *known_b(const struct known *n) { return (double *)((char *)work[RESULT].mapped + n->b); }
static int32_t *known_scales(void) { return (int32_t *)((char *)work[TABLES].mapped + known_scales_at()); }

/* Whole numbers below 2^known_bits are less than M / 8, M being the product of the moduli. */
static int known_bits(const struct known *n)
{
	double room = 0;
	for (uint32_t i = 0; i < n->l.planes; i++)
		room += log2(moduli[i]);
	return (int)room - 3;
}

static const uint64_t FIRST_RANDOM = 88172645463325252u;
static uint64_t next(uint64_t *random)
{
	*random ^= *random << 13, *random ^= *random >> 7, *random ^= *random << 17;
	return *random;
}

/* The numbers of all lines for one k. After scaling they are below 2^bits. */
static void fill_lines(double *x, size_t lines, size_t kinds, int bits, const int32_t *scale, uint64_t *random)
{
	for (size_t i = 0; i < lines; i++) {
		const double part = (double)(next(random) >> 11) * 0x1p-53;
		x[i] = i >= kinds ? x[i - kinds] : *random & 15 ? ldexp(*random & 16 ? part : -part, bits - scale[i]) : 0;
	}
}

/* The operands use all bits that the parts and planes of this chain can hold: large numbers of A meet small ones of B and the other way
 * round. One kind of rows has subnormal results. */
static void fill_known(const struct known *n, uint32_t parts_a, uint32_t parts_b)
{
	double *a = known_a(n), *b = known_b(n);
	int32_t *scale = known_scales();
	const size_t rows = n->q.a.rows, columns = n->q.b.rows, depth = n->q.depth;
	const int most_a = 16 * (int)parts_a, most_b = 16 * (int)parts_b;
	uint64_t random = FIRST_RANDOM;
	const int all = known_bits(n); /* of a product, for the first two k. The others share as much. */
	for (size_t i = 0; i < rows; i++)
		scale[i] = i % ROW_KINDS == ROW_KINDS - 1 ? 540 + all : -500 - (int)(i % ROW_KINDS);
	for (size_t j = 0; j < columns; j++)
		scale[rows + j] = 500 + (int)(j % COLUMN_KINDS);
	for (size_t p = 0; p < depth; p++) {
		const int each = p < 2 ? all : all - (int)ceil(log2((double)depth)), bits = each < most_a + most_b ? each : most_a + most_b;
		const int low = bits > most_b ? bits - most_b : 0, high = bits < most_a ? bits : most_a;
		const int bits_a = p == 0 ? high : low + (int)((p - 1) % (size_t)(high - low + 1));
		fill_lines(a + p * rows, rows, ROW_KINDS, bits_a, scale, &random);
		fill_lines(b + p * columns, columns, COLUMN_KINDS, bits - bits_a, scale + rows, &random);
	}
}

/* The second known product. k is only SHARP, so every entry can be another one: row i holds one whole number v, most of them large and
 * chosen for the last step, in pieces of 48 bits. The columns change its sign, add -1, 0 or 1, and move the place of the rounding. */
enum { SHARP = 8, PIECE = 48, PIECES = 5, ONE = 5, RANDOM = 6 /* places in a line, after the pieces */ };
enum { TIE, SUBNORMAL_TIE, SMALL, DIGITS_ALIKE, SUBNORMAL, POWER, SHARP_KINDS };

/* sum of M / m over all moduli m: every digit is 1, and m - 1 with the other sign. Then the sums of the last step are the largest. */
static struct big digits_alike(uint32_t planes)
{
	struct big sum = {{0}};
	for (uint32_t skip = 0; skip < planes; skip++) {
		struct big x = {{1}};
		for (uint32_t i = 0; i < planes; i++) {
			struct big y = {{0}};
			for (int w = 0; w < 5; w++)
				big_add(&y, (u128)x.w[w] * (i == skip ? 1 : moduli[i]), w);
			x = y;
		}
		for (int w = 0; w < 5; w++)
			big_add(&sum, x.w[w], w);
	}
	return sum;
}

/* v for one row and its scale. Each number of a kind begins at another bit, low. */
static struct big sharp_number(int kind, uint64_t random, int bits, uint32_t planes, int32_t *scale)
{
	const int most = kind == SUBNORMAL_TIE ? 2 + (int)(random % 52) : 54, width = most < bits - 1 ? most : bits - 1;
	const bool small = kind == SMALL || kind == SUBNORMAL;
	const int low = small ? 0 : (int)((random >> 8) % (uint64_t)(bits - width));
	const uint64_t highest = 1ull << (width - 1);
	const u128 digits = small ? random >> (64 - (bits < 52 ? bits : 52)) : kind == POWER ? 1 : highest | (random >> 9 & (highest - 1)) | 1;
	struct big v = {{0}};
	big_add(&v, digits << low % 64, low / 64);
	*scale = kind == SUBNORMAL_TIE ? 575 + low : kind == POWER ? 523 + low : kind == SUBNORMAL ? 1074 : -500 - (int)(random % 5);
	return kind == DIGITS_ALIKE ? digits_alike(planes) : v;
}

static void fill_sharp(const struct known *n, uint32_t parts_a, uint32_t parts_b)
{
	double *a = known_a(n), *b = known_b(n);
	int32_t *scale = known_scales();
	const size_t rows = n->q.a.rows, columns = n->q.b.rows;
	const int most_a = 16 * (int)parts_a, most_b = 16 * (int)parts_b;
	const int bits = (int)least((size_t)known_bits(n), (size_t)(most_a + most_b - 1));
	uint64_t random = FIRST_RANDOM;
	memset(a, 0, 8 * rows * SHARP), memset(b, 0, 8 * columns * SHARP);
	for (size_t j = 0; j < columns; j++)
		scale[rows + j] = j % 4 == 3 ? -200 : 500 + (int)(j % 7);
	for (size_t i = 0; i < rows; i++) {
		const int kind = (int)(i % SHARP_KINDS);
		const struct big v = sharp_number(kind, next(&random), bits, n->l.planes, &scale[i]);
		for (int p = 0; p < PIECES; p++) { /* B takes as much of the power of two as it can hold, A the rest. What does not fit is left out. */
			const int at = PIECE * p, by = at < most_b - 1 ? at : most_b - 1, room_a = most_a - (at - by), w = at / 64;
			const uint64_t piece = (uint64_t)(((u128)(w < 4 ? v.w[w + 1] : 0) << 64 | v.w[w]) >> at % 64) & ((1ull << PIECE) - 1);
			a[i + (size_t)p * rows] = room_a <= 0 ? 0 : ldexp((double)(room_a < PIECE ? piece & ((1ull << room_a) - 1) : piece), at - by - scale[i]);
		}
		a[i + ONE * rows] = ldexp(1, -scale[i]);
		a[i + RANDOM * rows] = kind == SMALL ? ldexp((double)(random >> 40), -scale[i]) : 0;
	}
	for (size_t j = 0; j < columns; j++) {
		for (int p = 0; p < PIECES; p++)
			b[j + (size_t)p * columns] = ldexp(j % 2 ? -1 : 1, (PIECE * p < most_b - 1 ? PIECE * p : most_b - 1) - scale[rows + j]);
		b[j + ONE * columns] = ldexp((double)(j % 3) - 1, -scale[rows + j]);
		b[j + RANDOM * columns] = ldexp((double)j, -scale[rows + j]);
	}
}

/* The GPU does a known product. right: every entry is as it must be. Lines repeat after kinds_a rows and kinds_b columns. false: failed */
static bool try_known(const struct chain *c, const struct known *n, size_t kinds_a, size_t kinds_b, bool *right)
{
	const size_t rows = n->q.a.rows, columns = n->q.b.rows;
	const double *t = memset(work[RESULT].mapped, 0xff, 8 * rows * columns);
	const int32_t *scale = known_scales();
	const struct buffer a = {.address = work[RESULT].address + n->a}, b = {.address = work[RESULT].address + n->b};
	if (!record(c, &n->l, &n->q, &a, &b, 0, columns, work[RESULT].address) || !wait_for_all())
		return drop_work(), false;
	*right = true;
	for (size_t j = 0; j < kinds_b; j++)
		for (size_t i = 0; i < kinds_a; i++) {
			const double want = model_entry(known_a(n) + i, rows, known_b(n) + j, columns, n->q.depth, scale[i], scale[rows + j]);
			for (size_t column = j; column < columns; column += kinds_b)
				for (size_t row = i; row < rows; row += kinds_a)
					*right = *right && !memcmp(&t[row + column * rows], &want, 8);
		}
	return true;
}

/* A driver may translate one variant of a shader wrong and all others right. So each chain does its known products before it does the
 * first one of the caller. false: the CPU must do this product, and all others too if the result was wrong. */
static bool proven(const struct chain *c, const struct layout *l, uint32_t variant, uint32_t parts_a, uint32_t parts_b)
{
	static bool seen[VARIANTS][MOST_PARTS + 1][MOST_PARTS + 1][SHAPES];
	bool *right = &seen[variant][parts_a][parts_b][l->shape - shapes];
	if (*right)
		return true;
	struct known n = known_product(l->shape, l->planes, known_depth(l->shape));
	const struct known second = known_product(l->shape, l->planes, SHARP); /* it needs less memory */
	n.need[TABLES] = work[TABLES].size; /* the scales of the caller's product are there */
	if (!reserve(n.need))
		return false;
	bool good = false;
	fill_known(&n, parts_a, parts_b);
	if (!try_known(c, &n, ROW_KINDS, COLUMN_KINDS, &good))
		return false;
	if (good) {
		fill_sharp(&second, parts_a, parts_b);
		if (!try_known(c, &second, second.q.a.rows, second.q.b.rows, &good))
			return false;
	}
	*right = good;
	if (!*right) {
		say(1, "%s: wrong result in the self test for FP64 with %u planes, DGEMM stays on the CPU", device.name, l->planes);
		state = BAD;
	}
	return *right;
}

/* ---- products ---- */

/* Parts of 16 bits that hold every scaled number of these lines */
static uint32_t parts_for(const struct facts *f, const int32_t *scale, size_t lines)
{
	int bits = 0;
	for (size_t i = 0; i < lines; i++)
		if (f[i].nonzero && (int)f[i].most - 1021 + scale[i] > bits)
			bits = (int)f[i].most - 1021 + scale[i];
	const uint32_t parts = (uint32_t)(bits + 15) / 16;
	return parts < LEAST_PARTS ? LEAST_PARTS : parts;
}

static uint32_t find_variant(uint32_t planes)
{
	uint32_t v = 0;
	while (v < VARIANTS && variants[v].planes < planes)
		v++;
	return v;
}

/* The GPU works on the next columns while the CPU takes the last ones. */
size_t gpu64_multiply(const struct product *q, uint32_t planes, finish_function *finish, void *context)
{
	const struct facts *facts = (const struct facts *)((const char *)work[TABLES].mapped + facts_at(q));
	const uint32_t v = find_variant(planes), parts_a = parts_for(facts, gpu64_scales(), q->a.rows),
	               parts_b = parts_for(facts + q->a.rows, gpu64_scales() + q->a.rows, q->b.rows);
	if (v == VARIANTS || parts_a > MOST_PARTS || parts_b > MOST_PARTS)
		return 0;
	const struct layout l = make_layout(q, variants[v].planes);
	struct chain c;
	const size_t need[WORK_BUFFERS] = {[PACKED_A] = l.planes * plane_a(&l) + RESERVE, [PACKED_B] = l.planes * plane_b(&l) + RESERVE,
		[DIGITS] = l.planes * plane_digits(&l) + RESERVE, [RESULT] = 2 * 8 * q->a.rows * l.columns + RESERVE,
		[TABLES] = work[TABLES].size}; /* they hold the scales, but nobody needs the segments any more */
	if (!l.rows || !find_chain(&c, &l, v, parts_a, parts_b) || !proven(&c, &l, v, parts_a, parts_b) || !reserve(need))
		return 0;
	size_t taken = 0;
	const size_t blocks = groups(q->b.rows, l.columns), half = 8 * q->a.rows * l.columns;
	unsigned long job = 0;
	for (size_t i = 0; i <= blocks; i++) {
		if (i < blocks && !record(&c, &l, q, &source_a, &source_b, i * l.columns, least(l.columns, q->b.rows - i * l.columns), work[RESULT].address + i % 2 * half))
			break;
		const unsigned long before = job;
		job = last_job();
		if (i == 0)
			continue;
		if (!wait_for_job(before))
			break;
		const size_t columns = least(l.columns, q->b.rows - taken);
		finish(context, (const double *)((const char *)work[RESULT].mapped + (i - 1) % 2 * half), q->a.rows, taken, columns);
		taken += columns;
	}
	if (taken < q->b.rows)
		drop_work();
	return taken;
}

/* ---- start and turns ---- */

struct expected { const double *t; size_t rows; bool good; };

static void compare(void *context, const double *t, size_t ld, size_t first, size_t columns)
{
	struct expected *e = context;
	for (size_t j = 0; j < columns; j++)
		e->good = e->good && !memcmp(t + j * ld, e->t + (first + j) * e->rows, e->rows * 8);
}

/* What the scan must find for a line of ordinary numbers */
static bool right_facts(const struct facts *f, const double *line, size_t step, size_t length)
{
	struct facts w = {.least = 4000, .lowest = 4000};
	double sum = 0, squares = 0;
	for (int pass = 0; pass < 2; pass++)
		for (size_t p = 0; p < length; p++) {
			int e;
			const double part = frexp(line[p * step], &e);
			if (part == 0)
				continue;
			const uint32_t field = (uint32_t)(e + 1022);
			if (!pass) {
				w.most = field > w.most ? field : w.most;
				continue;
			}
			const double size = ldexp(fabs(part), e + 1023 - (int)w.most);
			sum += size, squares += size * size;
			w.nonzero++;
			w.least = field < w.least ? field : w.least;
			const uint32_t last = field + (uint32_t)__builtin_ctzll((uint64_t)ldexp(fabs(part), 53));
			w.lowest = last < w.lowest ? last : w.lowest;
			for (uint32_t t = 0; t < 32; t++)
				w.at_least[t] += field + t >= w.most;
		}
	const double slack = 1 + 0x1p-19 + (double)length * 0x1p-23;
	return f->most == w.most && f->nonzero == w.nonzero && f->least == w.least && f->lowest == w.lowest && !memcmp(f->at_least, w.at_least, sizeof(w.at_least)) &&
	       f->n1 * slack >= sum && f->n1 <= sum * slack && f->n2 * slack * slack >= squares && f->n2 <= squares * slack * slack;
}

static bool fits(const struct product *q);

/* One product with known result, and all that the scan must find. A driver that computes nonsense must not reach the caller's data. */
static bool self_test(void)
{
	enum { ROWS = 37, COLUMNS = 41, INNER = 301, PLANES = 16, RUN = 16 /* as in scan.comp */ };
	static double a[INNER * ROWS], b[INNER * COLUMNS], t[ROWS * COLUMNS];
	uint32_t seed = 1;
	for (size_t p = 0; p < INNER; p++) {
		for (size_t i = 0; i < ROWS; i++) {
			seed = seed * 1664525 + 1013904223;
			a[i + p * ROWS] = ldexp((int32_t)seed >> (seed >> 8) % 30, -(int)i);
		}
		for (size_t j = 0; j < COLUMNS; j++)
			b[p + j * INNER] = ldexp((int32_t)(seed = seed * 1664525 + 1013904223) >> 11, 3 * (int)j);
	}
	/* The scan reads RUN numbers of a line at once and moves its counts when a larger number comes. So the first RUN hold only one, which
	 * meets a 0 and has the lowest digit of the line, and the largest number comes next, 2^31, 2^32 or 2^33 times as large. */
	for (size_t p = 0; p < RUN; p++) {
		for (size_t i = 0; i < ROWS; i++)
			a[i + p * ROWS] = p == 0 ? ldexp(1, -(int)(i % 3 + i)) : 0;
		for (size_t j = 0; j < COLUMNS; j++)
			b[p + j * INNER] = p == 1 ? ldexp(1, 3 * (int)j - 11 - (int)(j % 3)) : 0;
	}
	for (size_t i = 0; i < ROWS; i++)
		a[i + RUN * ROWS] = ldexp(1, 31 - (int)i);
	for (size_t j = 0; j < COLUMNS; j++)
		b[RUN + j * INNER] = ldexp(1, 20 + 3 * (int)j);
	for (size_t j = 0; j < COLUMNS; j++)
		for (size_t i = 0; i < ROWS; i++) {
			int64_t sum = 0;
			for (size_t p = 0; p < INNER; p++)
				sum += (int64_t)ldexp(a[i + p * ROWS], (int)i) * (int64_t)ldexp(b[p + j * INNER], -3 * (int)j);
			t[i + j * ROWS] = ldexp((double)sum, 3 * (int)j - (int)i);
		}
	struct product q = {{a, ROWS, 1, ROWS}, {b, COLUMNS, INNER, 1}, INNER, sizeof(double)};
	struct expected e = {t, ROWS, true};
	const struct facts *f = open_operands(&q, fits) ? gpu64_scan(&q) : NULL;
	for (size_t i = 0; f && i < ROWS; i++) {
		gpu64_scales()[i] = (int32_t)i;
		e.good = e.good && right_facts(&f[i], a + i, ROWS, INNER);
	}
	for (size_t j = 0; f && j < COLUMNS; j++) {
		gpu64_scales()[ROWS + j] = -3 * (int32_t)j;
		e.good = e.good && right_facts(&f[ROWS + j], b + j * INNER, 1, INNER);
	}
	const bool finished = f && gpu64_multiply(&q, PLANES, compare, &e) == COLUMNS;
	close_operands();
	if (state != BAD && (!finished || !e.good))
		say(1, "%s: %s, DGEMM stays on the CPU", device.name, finished ? "wrong result in the self test for FP64" : "the self test for FP64 did not finish");
	return finished && e.good;
}

/* The shaders for FP64 are made when the first product needs them. */
static bool ready(void)
{
	if (state == NEW) {
		state = TESTING;
		if (!device.exact)
			say(1, "%s has no matrices of 8-bit integers with 8 elements in each lane, DGEMM stays on the CPU", device.name);
		state = device.exact && general_pipelines() && self_test() ? GOOD : BAD;
	}
	return state != BAD;
}

static bool fits(const struct product *q)
{
	if (!ready())
		return false;
	/* so that no dispatch has more workgroups than the device takes, and that the sums stay below 2^32 */
	if (q->a.rows + q->b.rows > device.most_groups || q->depth > MOST_LENGTH)
		return say(2, "%zu x %zu x %zu is too long: DGEMM on this GPU takes m + n up to %u and k up to %d", q->a.rows, q->b.rows, q->depth,
		           device.most_groups, MOST_LENGTH), false;
	if (!make_layout(q, variants[VARIANTS - 1].planes).rows) /* the rule may ask for all planes there are */
		return say(2, "%zu x %zu x %zu does not fit into LIFTBLAS_MAX_MEMORY", q->a.rows, q->b.rows, q->depth), false;
	return true;
}
bool gpu64_begin(struct product *q) { return jobs_begin(q, fits); }
