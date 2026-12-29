/* SPDX-License-Identifier: BSD-3-Clause */
/* Some tests abandon jobs of the GPU, or end a process while they run. On a real GPU that can take the whole computer down:
 * it is the likely reason of a kernel panic under macOS. So they ask here first, and only run if every Vulkan device is a CPU. */
#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

static bool every_device_is_a_cpu(void)
{
	void *loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	PFN_vkGetInstanceProcAddr get = loader ? (PFN_vkGetInstanceProcAddr)dlsym(loader, "vkGetInstanceProcAddr") : NULL;
	PFN_vkCreateInstance create = get ? (PFN_vkCreateInstance)get(NULL, "vkCreateInstance") : NULL;
	const VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
	VkInstance instance;
	VkPhysicalDevice list[16];
	uint32_t count = 16;
	if (!create || create(&info, NULL, &instance) != VK_SUCCESS)
		return false;
	PFN_vkEnumeratePhysicalDevices enumerate = (PFN_vkEnumeratePhysicalDevices)get(instance, "vkEnumeratePhysicalDevices");
	PFN_vkGetPhysicalDeviceProperties properties = (PFN_vkGetPhysicalDeviceProperties)get(instance, "vkGetPhysicalDeviceProperties");
	if (enumerate(instance, &count, list) != VK_SUCCESS || count == 0)
		return false;
	for (uint32_t i = 0; i < count; i++) {
		VkPhysicalDeviceProperties p;
		properties(list[i], &p);
		if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU)
			return false;
	}
	return true;
}

/* TEST_SHARE=4: the tests with hundreds of processes make only every fourth try. run.sh sets it for DGEMM if SHORT=1. */
static inline int share(void)
{
	const char *text = getenv("TEST_SHARE");
	return text && atoi(text) > 0 ? atoi(text) : 1;
}

/* In a child, so that the caller has not used Vulkan itself. */
static bool software_only(void)
{
	int status = 1;
	fflush(NULL);
	const pid_t pid = fork();
	if (pid == 0)
		_exit(!every_device_is_a_cpu());
	return pid > 0 && waitpid(pid, &status, 0) == pid && status == 0;
}
