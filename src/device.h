/* SPDX-License-Identifier: BSD-3-Clause */
/* One Vulkan device with cooperative matrices, and buffers on it. Only jobs.c and the products use this, with the lock held. */
#ifndef LIFTBLAS_DEVICE_H
#define LIFTBLAS_DEVICE_H
#include "liftblas.h"
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#define INSTANCE_FUNCTIONS(X) \
	X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties2) X(vkGetPhysicalDeviceFeatures2) \
	X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkEnumerateDeviceExtensionProperties) \
	X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define DEVICE_FUNCTIONS(X) \
	X(vkGetDeviceQueue) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreatePipelineLayout) X(vkCreateComputePipelines) \
	X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkCreateFence) X(vkResetFences) X(vkWaitForFences) X(vkGetFenceStatus) \
	X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdPushConstants) X(vkCmdDispatch) \
	X(vkCmdPipelineBarrier) X(vkQueueSubmit) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
	X(vkAllocateMemory) X(vkFreeMemory) X(vkMapMemory) X(vkBindBufferMemory) X(vkGetBufferDeviceAddress)
#define DECLARE(name) extern PFN_##name name;
INSTANCE_FUNCTIONS(DECLARE)
DEVICE_FUNCTIONS(DECLARE)
#undef DECLARE

enum { SLOTS = 3 }; /* submissions that may wait at the same time: the GPU never runs dry, other programs still get their turn */
enum { PUSH_BYTES = 64, MOST_CONSTANTS = 10 };

struct slot {
	VkCommandBuffer commands;
	VkFence fence;
	bool busy;
	double flops, submitted;
	unsigned long number;       /* of the job, counted from 1 */
};

struct device {
	VkPhysicalDevice physical;
	VkDevice handle;
	VkQueue queue;
	VkPipelineLayout layout;
	VkPipeline pack_rows, pack_columns, multiply;
	struct slot slots[SLOTS];
	uint32_t m, n, k;           /* size of the hardware's product */
	uint32_t height, width;     /* tile of T that one workgroup computes */
	uint32_t subgroup, most_groups;
	uint32_t exact;             /* size of the hardware's product of 8-bit numbers with 32-bit sums, 0: none that DGEMM can use */
	uint64_t most_memory;       /* in one allocation */
	size_t import_alignment;    /* 0: the device cannot import */
	char name[256];
};

struct buffer {
	VkBuffer handle;
	VkDeviceMemory memory;
	VkDeviceAddress address;
	void *mapped;               /* NULL for memory of the GPU alone */
	size_t size;
};

enum place { PLACE_GPU, PLACE_SHARED }; /* shared: the CPU reads and writes it too */

bool device_open(struct device *);
bool create_pipeline(const struct device *, VkPipeline *, const uint32_t *code, size_t size, const uint32_t *constants, uint32_t count,
                     bool whole_subgroups); /* constants: for the ids 0, 1, 2 ... */
bool buffer_create(const struct device *, struct buffer *, size_t size, enum place);
bool buffer_import(const struct device *, struct buffer *, const void *data, size_t size); /* address is that of data */
void buffer_destroy(const struct device *, struct buffer *);
#endif
