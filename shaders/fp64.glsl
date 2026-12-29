/* SPDX-License-Identifier: BSD-3-Clause */
/* Common to the shaders of the FP64 product. The hardware multiplies D x D matrices of 8-bit numbers, and each of the LANES
 * invocations of a subgroup holds L = D * D / LANES elements of a matrix. L must be 8: device.c sees to that. The planes lie in memory
 * in the order in which the lanes hold them, 16 elements at a time, so one load of 16 bytes fills STEPS matrices, one behind the other
 * in k. */
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_basic : require
#pragma use_vulkan_memory_model
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint D = 16;
layout(constant_id = 2) const uint LANES = 32;
layout(constant_id = 3) const uint RA = 2;  /* the tile of a subgroup is RA * D rows by RB * D columns */
layout(constant_id = 4) const uint RB = 2;
const uint L = D * D / LANES, STEPS = 16 / L;
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Doubles { uvec2 v; };      /* the bits of a number, low half first */
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Numbers { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Sixteen { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Places { uint8_t v[]; };  /* 0, 1, 2 ... D * D - 1 */

/* sum mod m for every 32-bit sum: the quotient from inverse = floor(2^32 / m) is right or one too small */
uint reduce(uint sum, uint m, uint inverse)
{
	uint quotient, low;
	umulExtended(sum, inverse, quotient, low);
	sum -= quotient * m;
	return min(sum, sum - m);
}
