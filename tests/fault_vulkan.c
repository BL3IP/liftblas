/* A Vulkan loader for tests: it passes everything on to the real one, but lets the n-th call of one function fail.
 * It also counts the memory that is not imported, and FAULT_DISCRETE=1 makes it call every device a graphics card.
 * It is built as libvulkan.so.1 and found through LD_LIBRARY_PATH, so the library under test needs no code for this. */
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static int due(const char *function) { return !strcmp(function, target) && (atomic_fetch_add(&calls, 1) + 1 == countdown || !countdown); } /* 0: always */

#define FUNCTIONS(X) \
	X(vkCreateInstance, (const VkInstanceCreateInfo *a, const VkAllocationCallbacks *b, VkInstance *c), (a, b, c)) \
	X(vkEnumeratePhysicalDevices, (VkInstance a, uint32_t *b, VkPhysicalDevice *c), (a, b, c)) \
	X(vkEnumerateDeviceExtensionProperties, (VkPhysicalDevice a, const char *b, uint32_t *c, VkExtensionProperties *d), (a, b, c, d)) \
	X(vkCreateDevice, (VkPhysicalDevice a, const VkDeviceCreateInfo *b, const VkAllocationCallbacks *c, VkDevice *d), (a, b, c, d)) \
	X(vkCreateShaderModule, (VkDevice a, const VkShaderModuleCreateInfo *b, const VkAllocationCallbacks *c, VkShaderModule *d), (a, b, c, d)) \
	X(vkCreatePipelineLayout, (VkDevice a, const VkPipelineLayoutCreateInfo *b, const VkAllocationCallbacks *c, VkPipelineLayout *d), (a, b, c, d)) \
	X(vkCreateComputePipelines, (VkDevice a, VkPipelineCache b, uint32_t c, const VkComputePipelineCreateInfo *d, const VkAllocationCallbacks *e, VkPipeline *f), (a, b, c, d, e, f)) \
	X(vkCreateCommandPool, (VkDevice a, const VkCommandPoolCreateInfo *b, const VkAllocationCallbacks *c, VkCommandPool *d), (a, b, c, d)) \
	X(vkAllocateCommandBuffers, (VkDevice a, const VkCommandBufferAllocateInfo *b, VkCommandBuffer *c), (a, b, c)) \
	X(vkCreateFence, (VkDevice a, const VkFenceCreateInfo *b, const VkAllocationCallbacks *c, VkFence *d), (a, b, c, d)) \
	X(vkResetFences, (VkDevice a, uint32_t b, const VkFence *c), (a, b, c)) \
	X(vkWaitForFences, (VkDevice a, uint32_t b, const VkFence *c, VkBool32 d, uint64_t e), (a, b, c, d, e)) \
	X(vkBeginCommandBuffer, (VkCommandBuffer a, const VkCommandBufferBeginInfo *b), (a, b)) \
	X(vkEndCommandBuffer, (VkCommandBuffer a), (a)) \
	X(vkQueueSubmit, (VkQueue a, uint32_t b, const VkSubmitInfo *c, VkFence d), (a, b, c, d)) \
	X(vkCreateBuffer, (VkDevice a, const VkBufferCreateInfo *b, const VkAllocationCallbacks *c, VkBuffer *d), (a, b, c, d)) \
	X(vkMapMemory, (VkDevice a, VkDeviceMemory b, VkDeviceSize c, VkDeviceSize d, VkMemoryMapFlags e, void **f), (a, b, c, d, e, f)) \
	X(vkBindBufferMemory, (VkDevice a, VkBuffer b, VkDeviceMemory c, VkDeviceSize d), (a, b, c, d)) \
	X(vkGetMemoryHostPointerPropertiesEXT, (VkDevice a, VkExternalMemoryHandleTypeFlagBits b, const void *c, VkMemoryHostPointerPropertiesEXT *d), (a, b, c, d))
#define WRAP(name, parameters, arguments) \
	static PFN_##name real_##name; \
	static VkResult VKAPI_CALL wrap_##name parameters { return due(#name) ? result : real_##name arguments; }
FUNCTIONS(WRAP)

static PFN_vkAllocateMemory real_vkAllocateMemory;
static PFN_vkFreeMemory real_vkFreeMemory;
static PFN_vkGetPhysicalDeviceProperties2 real_vkGetPhysicalDeviceProperties2;
static struct { VkDeviceMemory memory; size_t size; } owned[64]; /* the library calls these two with its lock held */

static VkResult VKAPI_CALL wrap_vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info, const VkAllocationCallbacks *a, VkDeviceMemory *memory)
{
	bool imported = false;
	for (const VkBaseInStructure *s = info->pNext; s; s = s->pNext)
		imported = imported || s->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
	const VkResult r = due("vkAllocateMemory") ? result : real_vkAllocateMemory(device, info, a, memory);
	for (int i = 0; r == VK_SUCCESS && !imported && i < 64; i++)
		if (!owned[i].memory) {
			owned[i].memory = *memory, owned[i].size = info->allocationSize;
			const size_t now = atomic_fetch_add(&in_use, owned[i].size) + owned[i].size;
			atomic_store(&peak, now > atomic_load(&peak) ? now : atomic_load(&peak));
			break;
		}
	return r;
}

static void VKAPI_CALL wrap_vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *a)
{
	for (int i = 0; i < 64; i++)
		if (memory && owned[i].memory == memory)
			owned[i].memory = VK_NULL_HANDLE, atomic_fetch_sub(&in_use, owned[i].size);
	real_vkFreeMemory(device, memory, a);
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
	PICK(vkFreeMemory, , )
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
