/* SPDX-License-Identifier: BSD-3-Clause */
/* Facts about a line. Norms are in units of 2^most and never too small. */
const uint SEGMENT = 240, NEVER = 4000; /* the counts of a segment fit into 8 bits */
const float SMALL = 8.673617379884035e-19; /* 2^-60 */
struct Segment {
	uint most;            /* largest exponent field */
	float n1, n2;         /* sum of the sizes and of their squares */
	uint nonzero;
	uint least, lowest;   /* smallest exponent field of a number that is not 0, smallest place of a last digit */
	uint unused_1, unused_2;
	uint exact[8];        /* 32 counts of 8 bits: numbers with field most - t, without subnormal ones */
};
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Segments { Segment v[]; };

/* 2^-rise. Smaller than 2^-60 is not needed: a line's norm is at least 1. */
float down(uint rise) { return uintBitsToFloat(127 - min(rise, 60) << 23); }

/* The counts after the largest exponent has grown by rise. */
uint[8] moved(uint c[8], uint rise)
{
	if (rise >= 32)
		return uint[8](0, 0, 0, 0, 0, 0, 0, 0);
	[[unroll]] for (uint step = 4; step > 0; step /= 2)
		if ((rise / 4 & step) != 0)
			[[unroll]] for (uint w = 8; w-- > 0;)
				c[w] = w >= step ? c[w - step] : 0;
	const uint left = rise % 4 * 8;
	if (left != 0)
		[[unroll]] for (uint w = 8; w-- > 0;)
			c[w] = c[w] << left | (w > 0 ? c[w - 1] >> (32 - left) : 0);
	return c;
}
