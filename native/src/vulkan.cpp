#include "vulkan.h"

#include <inferbridge/native_harness_vulkan_implementation.h>

namespace dav1 {
namespace {

constexpr VulkanContextTraits vulkan_context_traits{
    "DAV1_VULKAN_PROFILE",
    true,
#if defined(_WIN32)
    true,
#else
    false,
#endif
};

}  // namespace

#include <inferbridge/vulkan/context/vulkan_implementation.h>

}  // namespace dav1
