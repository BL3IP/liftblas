/* SPDX-License-Identifier: BSD-3-Clause */
#include "device.h"
#include "multiply.h"
#include "pack.h"
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define DEFINE(name) PFN_##name name;
INSTANCE_FUNCTIONS(DEFINE)
DEVICE_FUNCTIONS(DEFINE)

static const char LOADER[] = "libvulkan.so.1";
#ifdef LIFTBLAS_PLAIN /* test build: the multiply shader without matrix units, for any Vulkan device */
static const bool PLAIN = true;
#else
static const bool PLAIN = false;
#endif
enum { MOST_DEVICES = 16, MOST_FAMILIES = 16, MOST_SHAPES = 128, TILE = 32 };

static VkInstance create_instance(PFN_vkGetInstanceProcAddr *get)
{
	void *loader = dlopen(LOADER, RTLD_NOW | RTLD_LOCAL);
	if (!loader)
		return NULL;
	*get = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
	PFN_vkCreateInstance create = *get ? (PFN_vkCreateInstance)(*get)(NULL, "vkCreateInstance") : NULL;
	const VkApplicationInfo application = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "LiftBLAS", .apiVersion = VK_API_VERSION_1_3};
	const VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &application};
	VkInstance instance = NULL;
	if (!create || create(&info, NULL, &instance) != VK_SUCCESS)
		return NULL;
#define LOAD(name) if (!(name = (PFN_##name)(*get)(instance, #name))) return NULL;
	INSTANCE_FUNCTIONS(LOAD)
#undef LOAD
	return instance;
}

static bool has_extension(VkPhysicalDevice physical, const char *name)
{
	static VkExtensionProperties list[1024];
	uint32_t count = 1024;
	if (vkEnumerateDeviceExtensionProperties(physical, NULL, &count, list) < 0)
		return false;
	for (uint32_t i = 0; i < count; i++)
		if (!strcmp(list[i].extensionName, name))
			return true;
	return false;
}

/* 8-bit numbers without a sign, 32-bit sums. The shaders of DGEMM lay out their planes for lanes that hold 8 of the elements. */
static uint32_t exact_size(const VkCooperativeMatrixPropertiesKHR *s, uint32_t lanes)
{
	const VkComponentTypeKHR u8 = VK_COMPONENT_TYPE_UINT8_KHR, u32 = VK_COMPONENT_TYPE_UINT32_KHR;
	const uint32_t size = s->MSize;
	if (s->AType != u8 || s->BType != u8 || s->CType != u32 || s->ResultType != u32 || s->NSize != size || s->KSize != size)
		return 0;
	return (size == 8 || size == 16) && size * size == 8 * lanes ? size : 0;
}

/* Finds the sizes of the products that one subgroup can do. */
static bool find_shape(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get, struct device *d)
{
	VkCooperativeMatrixPropertiesKHR shapes[MOST_SHAPES];
	uint32_t count = MOST_SHAPES;
	for (uint32_t i = 0; i < MOST_SHAPES; i++)
		shapes[i] = (VkCooperativeMatrixPropertiesKHR){.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
	d->exact = 0;
	if (!has_extension(d->physical, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) || !get || get(d->physical, &count, shapes) < 0)
		count = 0;
	for (uint32_t i = 0; i < count && !d->exact; i++)
		d->exact = shapes[i].scope == VK_SCOPE_SUBGROUP_KHR ? exact_size(&shapes[i], d->subgroup) : 0;
	if (PLAIN) {
		d->m = d->n = d->k = 8, d->height = d->width = TILE;
		return true;
	}
	for (uint32_t i = 0; i < count; i++) {
		const VkCooperativeMatrixPropertiesKHR *s = &shapes[i];
		const VkComponentTypeKHR f32 = VK_COMPONENT_TYPE_FLOAT32_KHR;
		if (s->scope != VK_SCOPE_SUBGROUP_KHR || s->AType != f32 || s->BType != f32 || s->CType != f32 || s->ResultType != f32)
			continue;
		if (!s->MSize || !s->NSize || !s->KSize || TILE % s->MSize || TILE % s->NSize || TILE % s->KSize)
			continue;
		d->m = s->MSize, d->n = s->NSize, d->k = s->KSize;
		d->height = d->width = TILE;
		return true;
	}
	return false;
}

/* Without the features for 8-bit matrices only SGEMM can use the GPU. */
static bool has_features(struct device *d)
{
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
	VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &matrix};
	VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &v13};
	VkPhysicalDeviceFeatures2 all = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12};
	vkGetPhysicalDeviceFeatures2(d->physical, &all);
	if (!matrix.cooperativeMatrix || !v12.vulkanMemoryModel || !v12.shaderInt8 || !v12.storageBuffer8BitAccess)
		d->exact = 0;
	return (PLAIN || (matrix.cooperativeMatrix && v12.vulkanMemoryModel)) && v13.computeFullSubgroups &&
	       v13.maintenance4 /* the size of a workgroup is a constant that we choose */ && v12.bufferDeviceAddress && all.features.shaderInt64;
}

static bool usable(PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR shapes, struct device *d)
{
	VkPhysicalDeviceExternalMemoryHostPropertiesEXT host = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
	VkPhysicalDeviceVulkan11Properties v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, .pNext = &host};
	VkPhysicalDeviceProperties2 all = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &v11};
	vkGetPhysicalDeviceProperties2(d->physical, &all);
	const VkPhysicalDeviceLimits *limits = &all.properties.limits;
	if (all.properties.apiVersion < VK_API_VERSION_1_3)
		return false;
	/* A driver that computes on the CPU can only lose. It is there for tests. */
	if (all.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && config()->mode != MODE_FORCE)
		return false;
	d->subgroup = v11.subgroupSize;
	if (!find_shape(shapes, d) || !has_features(d))
		return false;
	d->most_memory = v11.maxMemoryAllocationSize;
	d->most_groups = limits->maxComputeWorkGroupCount[0] < limits->maxComputeWorkGroupCount[1] ? limits->maxComputeWorkGroupCount[0]
	                                                                                          : limits->maxComputeWorkGroupCount[1];
	d->import_alignment = 0;
	if (has_extension(d->physical, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME)) {
		const size_t page = (size_t)sysconf(_SC_PAGESIZE);
		d->import_alignment = host.minImportedHostPointerAlignment > page ? host.minImportedHostPointerAlignment : page;
	}
	snprintf(d->name, sizeof(d->name), "%.200s, driver %x", all.properties.deviceName, all.properties.driverVersion);
	return true;
}

static bool find_family(const struct device *d, uint32_t *family)
{
	VkQueueFamilyProperties list[MOST_FAMILIES];
	uint32_t count = MOST_FAMILIES;
	vkGetPhysicalDeviceQueueFamilyProperties(d->physical, &count, list);
	for (*family = 0; *family < count; ++*family)
		if (list[*family].queueFlags & VK_QUEUE_COMPUTE_BIT)
			return true;
	return false;
}

static bool create_device(struct device *d, uint32_t family)
{
	const bool matrices = !PLAIN || d->exact;
	VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE};
	VkPhysicalDeviceVulkan13Features v13 = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = matrices ? &matrix : NULL, .computeFullSubgroups = VK_TRUE,
		.maintenance4 = VK_TRUE};
	VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		.pNext = &v13, .bufferDeviceAddress = VK_TRUE, .vulkanMemoryModel = matrices,
		.shaderInt8 = d->exact != 0, .storageBuffer8BitAccess = d->exact != 0};
	const VkPhysicalDeviceFeatures basic = {.shaderInt64 = VK_TRUE};
	const char *extensions[2];
	uint32_t count = 0;
	if (matrices)
		extensions[count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
	if (d->import_alignment)
		extensions[count++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
	const float priority = 0;
	const VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
	const VkDeviceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &v12,
		.queueCreateInfoCount = 1, .pQueueCreateInfos = &queue, .enabledExtensionCount = count,
		.ppEnabledExtensionNames = extensions, .pEnabledFeatures = &basic};
	if (vkCreateDevice(d->physical, &info, NULL, &d->handle) != VK_SUCCESS)
		return false;
#define LOAD(name) if (!(name = (PFN_##name)vkGetDeviceProcAddr(d->handle, #name))) return false;
	DEVICE_FUNCTIONS(LOAD)
#undef LOAD
	vkGetDeviceQueue(d->handle, family, 0, &d->queue);
	return true;
}

bool create_pipeline(const struct device *d, VkPipeline *pipeline, const uint32_t *code, size_t size, const uint32_t *constants,
                     uint32_t count, bool whole_subgroups)
{
	const VkPipelineShaderStageCreateFlags flags = whole_subgroups ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
	VkSpecializationMapEntry entries[MOST_CONSTANTS];
	for (uint32_t i = 0; i < count; i++)
		entries[i] = (VkSpecializationMapEntry){i, i * 4, 4};
	const VkSpecializationInfo special = {count, entries, count * 4, constants};
	const VkShaderModuleCreateInfo source = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
	VkShaderModule module;
	if (vkCreateShaderModule(d->handle, &source, NULL, &module) != VK_SUCCESS)
		return false;
	const VkComputePipelineCreateInfo info = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = d->layout,
		.stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .flags = flags, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
			.module = module, .pName = "main", .pSpecializationInfo = &special}};
	const VkResult result = vkCreateComputePipelines(d->handle, NULL, 1, &info, NULL, pipeline);
	vkDestroyShaderModule(d->handle, module, NULL);
	return result == VK_SUCCESS;
}

static bool create_pipelines(struct device *d)
{
	const VkPushConstantRange push = {VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_BYTES};
	const VkPipelineLayoutCreateInfo layout = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
	const uint32_t shape[] = {d->subgroup, d->m, d->n, d->k, d->height / d->m, d->width / d->n};
	return vkCreatePipelineLayout(d->handle, &layout, NULL, &d->layout) == VK_SUCCESS &&
	       create_pipeline(d, &d->pack_rows, pack_spirv, sizeof(pack_spirv), &d->height, 1, false) &&
	       create_pipeline(d, &d->pack_columns, pack_spirv, sizeof(pack_spirv), &d->width, 1, false) &&
	       create_pipeline(d, &d->multiply, multiply_spirv, sizeof(multiply_spirv), shape, 6, true);
}

static bool create_slots(struct device *d, uint32_t family)
{
	const VkCommandPoolCreateInfo pool_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = family};
	VkCommandPool pool;
	if (vkCreateCommandPool(d->handle, &pool_info, NULL, &pool) != VK_SUCCESS)
		return false;
	for (int i = 0; i < SLOTS; i++) {
		const VkCommandBufferAllocateInfo commands = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
			.commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
		const VkFenceCreateInfo fence = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		if (vkAllocateCommandBuffers(d->handle, &commands, &d->slots[i].commands) != VK_SUCCESS ||
		    vkCreateFence(d->handle, &fence, NULL, &d->slots[i].fence) != VK_SUCCESS)
			return false;
	}
	return true;
}

/* A device that fails half way is not taken apart: the process will not try again, and the driver cleans up at exit. */
bool device_open(struct device *d)
{
	PFN_vkGetInstanceProcAddr get;
	VkInstance instance = create_instance(&get);
	if (!instance)
		return say(1, "no Vulkan, everything stays on the CPU"), false;
	VkPhysicalDevice list[MOST_DEVICES];
	uint32_t count = MOST_DEVICES, family;
	if (vkEnumeratePhysicalDevices(instance, &count, list) < 0)
		count = 0;
	PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR shapes = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)get(
		instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
	for (uint32_t i = 0; i < count; i++) {
		d->physical = list[i];
		if (!usable(shapes, d) || !find_family(d, &family))
			continue;
		if (create_device(d, family) && create_pipelines(d) && create_slots(d, family))
			return true;
		return say(1, "%s: start failed, everything stays on the CPU", d->name), false;
	}
	vkDestroyInstance(instance, NULL);
	return say(1, "no GPU with FP32 cooperative matrices and the other features that LiftBLAS needs, everything stays on the CPU"), false;
}

static int find_type(const struct device *d, uint32_t allowed, VkMemoryPropertyFlags needed, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags unwanted)
{
	VkPhysicalDeviceMemoryProperties memory;
	int best = -1, best_score = -100;
	vkGetPhysicalDeviceMemoryProperties(d->physical, &memory);
	for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
		const VkMemoryPropertyFlags flags = memory.memoryTypes[i].propertyFlags;
		if (!(allowed >> i & 1) || (flags & needed) != needed)
			continue;
		const int score = __builtin_popcount(flags & wanted) - __builtin_popcount(flags & unwanted);
		if (score > best_score)
			best = (int)i, best_score = score;
	}
	return best;
}

static bool finish_buffer(const struct device *d, struct buffer *b, const void *import, int type, size_t size)
{
	const VkMemoryAllocateFlagsInfo flags = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = import, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
	const VkMemoryAllocateInfo info = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &flags, .allocationSize = size, .memoryTypeIndex = (uint32_t)type};
	if (type < 0 || size > d->most_memory || vkAllocateMemory(d->handle, &info, NULL, &b->memory) != VK_SUCCESS)
		return false;
	if (vkBindBufferMemory(d->handle, b->handle, b->memory, 0) != VK_SUCCESS)
		return false;
	const VkBufferDeviceAddressInfo where = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b->handle};
	b->address = vkGetBufferDeviceAddress(d->handle, &where);
	b->size = size;
	return b->address != 0;
}

bool buffer_create(const struct device *d, struct buffer *b, size_t size, enum place place)
{
	const VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
	const VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
		visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	VkMemoryRequirements needs;
	*b = (struct buffer){0};
	if (vkCreateBuffer(d->handle, &info, NULL, &b->handle) != VK_SUCCESS)
		return false;
	vkGetBufferMemoryRequirements(d->handle, b->handle, &needs);
	const int type = place == PLACE_GPU ? find_type(d, needs.memoryTypeBits, local, 0, visible)
	                                    : find_type(d, needs.memoryTypeBits, visible | coherent | cached, local, 0);
	if (finish_buffer(d, b, NULL, type, needs.size) &&
	    (place == PLACE_GPU || vkMapMemory(d->handle, b->memory, 0, VK_WHOLE_SIZE, 0, &b->mapped) == VK_SUCCESS))
		return true;
	buffer_destroy(d, b);
	return false;
}

/* Makes whole pages around the data visible to the GPU. The GPU only ever reads them. */
bool buffer_import(const struct device *d, struct buffer *b, const void *data, size_t size)
{
	const VkExternalMemoryHandleTypeFlagBits host = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
	*b = (struct buffer){0};
	if (!d->import_alignment)
		return false;
	const size_t offset = (uintptr_t)data % d->import_alignment;
	const size_t whole = (offset + size + d->import_alignment - 1) / d->import_alignment * d->import_alignment;
	void *start = (void *)((uintptr_t)data - offset);
	const VkExternalMemoryBufferCreateInfo external = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = host};
	const VkBufferCreateInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &external, .size = whole,
		.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
	const VkImportMemoryHostPointerInfoEXT import = {
		.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT, .handleType = host, .pHostPointer = start};
	VkMemoryHostPointerPropertiesEXT types = {.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
	VkMemoryRequirements needs;
	PFN_vkGetMemoryHostPointerPropertiesEXT get =
		(PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(d->handle, "vkGetMemoryHostPointerPropertiesEXT");
	if (!get || get(d->handle, host, start, &types) != VK_SUCCESS || vkCreateBuffer(d->handle, &info, NULL, &b->handle) != VK_SUCCESS)
		return false;
	vkGetBufferMemoryRequirements(d->handle, b->handle, &needs);
	if (needs.size <= whole && finish_buffer(d, b, &import, find_type(d, needs.memoryTypeBits & types.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, 0), whole)) {
		b->address += offset;
		return true;
	}
	buffer_destroy(d, b);
	return false;
}

void buffer_destroy(const struct device *d, struct buffer *b)
{
	if (b->handle)
		vkDestroyBuffer(d->handle, b->handle, NULL);
	if (b->memory)
		vkFreeMemory(d->handle, b->memory, NULL);
	*b = (struct buffer){0};
}
