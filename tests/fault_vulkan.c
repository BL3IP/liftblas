/* SPDX-License-Identifier: BSD-3-Clause */
/* A Vulkan loader for tests: it passes everything on to the real one, but lets the n-th call of one function fail.
 * It also counts the memory that is not imported, and three variables change the device:
 * FAULT_SLOW=n waits n ms in each submission, FAULT_LOADS=1 uses the dynamic loader there, as a driver may that loads a part of itself late.
 * FAULT_DISCRETE=1 calls it a graphics card, FAULT_NO_IMPORT=1 refuses all imports, FAULT_WRONG=n makes one number of each result wrong as
 * soon as the library has n buffers that the CPU can read: 1 meets the first product of all, 2 the first one of DGEMM.
 * FAULT_CONSTANT="ID OLD NEW" is a compiler with a mistake: shaders whose constant ID is OLD get NEW.
 * It is built as libvulkan.so.1 and found through LD_LIBRARY_PATH, so the library under test needs no code for this. */
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#define EXPORT __attribute__((visibility("default")))

static char target[64];
static int countdown;
static VkResult result;
static atomic_int calls;
static atomic_size_t in_use, peak;

EXPORT void fault_arm(const char *function, int n, int r)
{
	snprintf(target, sizeof(target), "%s", function);
	countdown = n, result = (VkResult)r;
	atomic_store(&calls, 0);
}
EXPORT int fault_calls(void) { return atomic_load(&calls); }
EXPORT size_t fault_peak(void) { return atomic_load(&peak); }
static atomic_int abandoned, freed_late;
static atomic_int jobs; /* that nobody has waited for */
EXPORT int fault_freed_late(void) { return atomic_load(&freed_late); } /* frees while a job may still run */

static int due(const char *function) { return !strcmp(function, target) && (atomic_fetch_add(&calls, 1) + 1 == countdown || !countdown); } /* 0: always */

#define FUNCTIONS(X) \
	X(vkCreateInstance, (const VkInstanceCreateInfo *a, const VkAllocationCallbacks *b, VkInstance *c), (a, b, c)) \
	X(vkEnumeratePhysicalDevices, (VkInstance a, uint32_t *b, VkPhysicalDevice *c), (a, b, c)) \
	X(vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice a, const char *b, uint32_t *c, VkExtensionProperties *d), (a, b, c, d)) \
	X(vkCreateDevice, (VkPhysicalDevice a, const VkDeviceCreateInfo *b, const VkAllocationCallbacks *c, VkDevice *d), (a, b, c, d)) \
	X(vkCreateShaderModule, (VkDevice a, const VkShaderModuleCreateInfo *b, const VkAllocationCallbacks *c, VkShaderModule *d), (a, b, c, d)) \
	X(vkCreatePipelineLayout, (VkDevice a, const VkPipelineLayoutCreateInfo *b, const VkAllocationCallbacks *c, VkPipelineLayout *d), (a, b, c, d)) \
	X(vkCreateCommandPool, (VkDevice a, const VkCommandPoolCreateInfo *b, const VkAllocationCallbacks *c, VkCommandPool *d), (a, b, c, d)) \
	X(vkAllocateCommandBuffers, (VkDevice a, const VkCommandBufferAllocateInfo *b, VkCommandBuffer *c), (a, b, c)) \
	X(vkCreateFence, (VkDevice a, const VkFenceCreateInfo *b, const VkAllocationCallbacks *c, VkFence *d), (a, b, c, d)) \
	X(vkResetFences, (VkDevice a, uint32_t b, const VkFence *c), (a, b, c)) \
	X(vkBeginCommandBuffer, (VkCommandBuffer a, const VkCommandBufferBeginInfo *b), (a, b)) \
	X(vkEndCommandBuffer, (VkCommandBuffer a), (a)) \
	X(vkCreateBuffer, (VkDevice a, const VkBufferCreateInfo *b, const VkAllocationCallbacks *c, VkBuffer *d), (a, b, c, d)) \
	X(vkBindBufferMemory, (VkDevice a, VkBuffer b, VkDeviceMemory c, VkDeviceSize d), (a, b, c, d))
#define WRAP(name, parameters, arguments) \
	static PFN_##name real_##name; \
	static VkResult VKAPI_CALL wrap_##name parameters { return due(#name) ? result : real_##name arguments; }
FUNCTIONS(WRAP)

static PFN_vkAllocateMemory real_vkAllocateMemory;
static PFN_vkCreateComputePipelines real_vkCreateComputePipelines;
static PFN_vkFreeMemory real_vkFreeMemory;
static PFN_vkGetPhysicalDeviceProperties2 real_vkGetPhysicalDeviceProperties2;
static PFN_vkWaitForFences real_vkWaitForFences;
static PFN_vkQueueSubmit real_vkQueueSubmit;
static PFN_vkMapMemory real_vkMapMemory;
static PFN_vkGetMemoryHostPointerPropertiesEXT real_vkGetMemoryHostPointerPropertiesEXT;
static struct { VkDeviceMemory memory; size_t size; float *mapped; } owned[64]; /* the library calls all of this with its lock held */

static VkResult VKAPI_CALL wrap_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info, const VkAllocationCallbacks *a, VkDeviceMemory *memory)
{
	bool imported = false;
	for (const VkBaseInStructure *s = info->pNext; s; s = s->pNext)
		imported = imported || s->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
	const VkResult r = due("vkAllocateMemory") ? result : real_vkAllocateMemory(device, info, a, memory);
	for (int i = 0; r == VK_SUCCESS && !imported && i < 64; i++)
		if (!owned[i].memory) {
			owned[i].memory = *memory, owned[i].size = info->allocationSize, owned[i].mapped = NULL;
			const size_t now = atomic_fetch_add(&in_use, owned[i].size) + owned[i].size;
			atomic_store(&peak, now > atomic_load(&peak) ? now : atomic_load(&peak));
			break;
		}
	return r;
}

/* The library makes one pipeline at a time, and all its constants have 32 bits and are in the order of their numbers. */
static VkResult VKAPI_CALL wrap_vkCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo *info,
                                                         const VkAllocationCallbacks *a, VkPipeline *pipelines)
{
	unsigned id, from, to;
	uint32_t values[32];
	VkSpecializationInfo constants = *info->stage.pSpecializationInfo;
	VkComputePipelineCreateInfo changed = *info;
	const char *mistake = getenv("FAULT_CONSTANT");
	memcpy(values, constants.pData, constants.dataSize);
	if (mistake && sscanf(mistake, "%u %u %u", &id, &from, &to) == 3 && id < constants.mapEntryCount && values[id] == from)
		values[id] = to;
	constants.pData = values, changed.stage.pSpecializationInfo = &constants;
	return due("vkCreateComputePipelines") ? result : real_vkCreateComputePipelines(device, cache, count, &changed, a, pipelines);
}

static void VKAPI_CALL wrap_vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *a)
{
	if (memory && (atomic_load(&abandoned) || atomic_load(&jobs)))
		atomic_fetch_add(&freed_late, 1);
	for (int i = 0; i < 64; i++)
		if (memory && owned[i].memory == memory)
			owned[i].memory = VK_NULL_HANDLE, atomic_fetch_sub(&in_use, owned[i].size);
	real_vkFreeMemory(device, memory, a);
}

static VkResult VKAPI_CALL wrap_vkMapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags, void **data)
{
	const VkResult r = due("vkMapMemory") ? result : real_vkMapMemory(device, memory, offset, size, flags, data);
	for (int i = 0; r == VK_SUCCESS && i < 64; i++)
		if (owned[i].memory == memory)
			owned[i].mapped = *data;
	return r;
}

/* These jobs, oldest first. A wait for a younger one takes the time of the older ones for its own. */
static VkFence running[16];
static int most_jobs, out_of_order;
EXPORT int fault_running(void) { return jobs; }
EXPORT int fault_most_jobs(void) { return most_jobs; }
EXPORT int fault_out_of_order(void) { return out_of_order; }

static VkResult VKAPI_CALL wrap_vkQueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *info, VkFence fence)
{
	const char *slow = getenv("FAULT_SLOW");
	if (slow)
		usleep((useconds_t)atoi(slow) * 1000);
	void *late = getenv("FAULT_LOADS") ? dlopen("libm.so.6", RTLD_NOW) : NULL;
	if (late)
		dlclose(late);
	const VkResult r = due("vkQueueSubmit") ? result : real_vkQueueSubmit(queue, count, info, fence);
	if (r == VK_SUCCESS && jobs < 16)
		running[jobs++] = fence;
	most_jobs = jobs > most_jobs ? jobs : most_jobs;
	return r;
}

static void waited_for(VkFence fence)
{
	int i = 0;
	while (i < jobs && running[i] != fence)
		i++;
	if (i == jobs)
		return;
	out_of_order += i > 0;
	memmove(&running[i], &running[i + 1], (size_t)(--jobs - i) * sizeof(running[0]));
}

static VkResult VKAPI_CALL wrap_vkWaitForFences(VkDevice device, uint32_t count, const VkFence *fences, VkBool32 all, uint64_t timeout)
{
	const VkResult r = due("vkWaitForFences") ? result : real_vkWaitForFences(device, count, fences, all, timeout);
	if (r != VK_SUCCESS)
		atomic_store(&abandoned, 1);
	waited_for(fences[0]);
	const char *wrong = getenv("FAULT_WRONG");
	int readable = 0;
	for (int i = 0; i < 64; i++)
		readable += owned[i].memory && owned[i].mapped;
	for (int i = 0; r == VK_SUCCESS && wrong && readable >= atoi(wrong) && i < 64; i++)
		if (owned[i].memory && owned[i].mapped)
			owned[i].mapped[0] += 100;
	return r;
}

static VkResult VKAPI_CALL wrap_vkGetMemoryHostPointerPropertiesEXT(VkDevice device, VkExternalMemoryHandleTypeFlagBits type, const void *data,
                                                                    VkMemoryHostPointerPropertiesEXT *p)
{
	if (getenv("FAULT_NO_IMPORT"))
		return VK_ERROR_INVALID_EXTERNAL_HANDLE;
	return due("vkGetMemoryHostPointerPropertiesEXT") ? result : real_vkGetMemoryHostPointerPropertiesEXT(device, type, data, p);
}

static void VKAPI_CALL wrap_vkGetPhysicalDeviceProperties2(VkPhysicalDevice device, VkPhysicalDeviceProperties2 *p)
{
	real_vkGetPhysicalDeviceProperties2(device, p);
	if (getenv("FAULT_DISCRETE"))
		p->properties.deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
}

static PFN_vkVoidFunction wrapped(const char *name, PFN_vkVoidFunction real)
{
	if (!real)
		return NULL;
#define PICK(f, parameters, arguments) if (!strcmp(name, #f)) { real_##f = (PFN_##f)real; return (PFN_vkVoidFunction)wrap_##f; }
	FUNCTIONS(PICK)
	PICK(vkAllocateMemory, , )
	PICK(vkCreateComputePipelines, , )
	PICK(vkFreeMemory, , )
	PICK(vkMapMemory, , )
	PICK(vkWaitForFences, , )
	PICK(vkQueueSubmit, , )
	PICK(vkGetMemoryHostPointerPropertiesEXT, , )
	PICK(vkGetPhysicalDeviceProperties2, , )
	return real;
}

static PFN_vkGetDeviceProcAddr real_device_function;

static PFN_vkVoidFunction VKAPI_CALL device_function(VkDevice device, const char *name)
{
	return wrapped(name, real_device_function(device, name));
}

EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name)
{
	static PFN_vkGetInstanceProcAddr real;
	const char *path = getenv("REAL_VULKAN");
	void *loader = real ? NULL : dlopen(path ? path : "/usr/lib64/libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if (loader)
		real = (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr");
	if (!real)
		return NULL;
	PFN_vkVoidFunction f = real(instance, name);
	if (!strcmp(name, "vkGetDeviceProcAddr") && f) {
		real_device_function = (PFN_vkGetDeviceProcAddr)f;
		return (PFN_vkVoidFunction)device_function;
	}
	return wrapped(name, f);
}
