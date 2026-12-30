// SPDX-License-Identifier: LGPL-2.1-or-later
// Décodage Vulkan Video : capacités du périphérique pour une couche HEVC, mémoire vidéo libre et
// perte du périphérique. Requêtes seules, aucune allocation.
#include <libavcodec/defs.h>
#include <libavutil/hwcontext_vulkan.h>
#include <libavutil/pixdesc.h>
#include <stdio.h>
#include <string.h>
#include "gpu_video.h"

#define LOAD(name) PFN_##name name = (PFN_##name) vk->get_proc_addr(vk->inst, #name)

static int refuse(char *reason, size_t size, const char *text)
{
    snprintf(reason, size, "%s", text);
    return 0;
}

static int extension_enabled(const AVVulkanDeviceContext *vk, const char *name)
{
    for (int i = 0; i < vk->nb_enabled_dev_extensions; ++i)
        if (!strcmp(vk->enabled_dev_extensions[i], name)) return 1;
    return 0;
}

/* Niveau HEVC (general_level_idc : 30 × niveau) du plus haut niveau annoncé par le pilote. */
static int level_idc(StdVideoH265LevelIdc level)
{
    static const int idc[] = {30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186};
    const int index = (int) level;
    return index >= 0 && index < (int) (sizeof(idc) / sizeof(*idc)) ? idc[index] : 255;
}

int fel_video_supported(const void *device, const struct fel_video_layer *layer, char *reason, size_t size)
{
    const AVVulkanDeviceContext *vk = ((const AVHWDeviceContext *) device)->hwctx;
    if (!extension_enabled(vk, VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME))
        return refuse(reason, size, "le pilote ne propose pas le décodage HEVC");
    LOAD(vkGetPhysicalDeviceVideoCapabilitiesKHR);
    LOAD(vkGetPhysicalDeviceVideoFormatPropertiesKHR);
    if (!vkGetPhysicalDeviceVideoCapabilitiesKHR || !vkGetPhysicalDeviceVideoFormatPropertiesKHR)
        return refuse(reason, size, "fonctions Vulkan Video absentes du pilote");
    const AVPixFmtDescriptor *format = av_pix_fmt_desc_get(layer->pixel_format);
    if (!format || format->comp[0].depth != 10 || format->log2_chroma_w != 1 || format->log2_chroma_h != 1)
        return refuse(reason, size, "flux hors 4:2:0 10 bits");
    VkVideoDecodeH265ProfileInfoKHR h265 = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PROFILE_INFO_KHR,
        .stdProfileIdc = layer->profile == AV_PROFILE_HEVC_MAIN_10 ? STD_VIDEO_H265_PROFILE_IDC_MAIN_10
                                                                    : (StdVideoH265ProfileIdc) layer->profile};
    VkVideoProfileInfoKHR profile = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR, .pNext = &h265,
        .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H265_BIT_KHR,
        .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
        .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR,
        .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_10_BIT_KHR};
    VkVideoDecodeH265CapabilitiesKHR h265_caps = {.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_CAPABILITIES_KHR};
    VkVideoDecodeCapabilitiesKHR decode_caps = {.sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR,
                                                .pNext = &h265_caps};
    VkVideoCapabilitiesKHR caps = {.sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR, .pNext = &decode_caps};
    const VkResult result = vkGetPhysicalDeviceVideoCapabilitiesKHR(vk->phys_dev, &profile, &caps);
    if (result == VK_ERROR_VIDEO_PROFILE_OPERATION_NOT_SUPPORTED_KHR ||
        result == VK_ERROR_VIDEO_PROFILE_CODEC_NOT_SUPPORTED_KHR ||
        result == VK_ERROR_VIDEO_PROFILE_FORMAT_NOT_SUPPORTED_KHR)
        return refuse(reason, size, "profil HEVC du flux non pris en charge par le pilote");
    if (result != VK_SUCCESS) {
        snprintf(reason, size, "capacités de décodage illisibles (VkResult %d)", (int) result);
        return 0;
    }
    if (layer->width < (int) caps.minCodedExtent.width || layer->height < (int) caps.minCodedExtent.height ||
        layer->width > (int) caps.maxCodedExtent.width || layer->height > (int) caps.maxCodedExtent.height) {
        snprintf(reason, size, "%d × %d hors des dimensions du décodeur (%u × %u à %u × %u)", layer->width, layer->height,
                 caps.minCodedExtent.width, caps.minCodedExtent.height, caps.maxCodedExtent.width,
                 caps.maxCodedExtent.height);
        return 0;
    }
    if (layer->level > level_idc(h265_caps.maxLevelIdc)) {
        snprintf(reason, size, "niveau HEVC %.1f au-delà du décodeur (%.1f)", layer->level / 30.0,
                 level_idc(h265_caps.maxLevelIdc) / 30.0);
        return 0;
    }
    /* Images de sortie P010 lues par le rendu : usage d'échantillonnage exigé. */
    VkVideoProfileListInfoKHR profiles = {.sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, .profileCount = 1,
                                          .pProfiles = &profile};
    VkPhysicalDeviceVideoFormatInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VIDEO_FORMAT_INFO_KHR, .pNext = &profiles,
        .imageUsage = VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    if (!(decode_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_DISTINCT_BIT_KHR))
        info.imageUsage |= VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR;
    VkVideoFormatPropertiesKHR formats[32];
    uint32_t count = sizeof(formats) / sizeof(*formats);
    memset(formats, 0, sizeof(formats));
    for (uint32_t i = 0; i < count; ++i) formats[i].sType = VK_STRUCTURE_TYPE_VIDEO_FORMAT_PROPERTIES_KHR;
    const VkResult listed = vkGetPhysicalDeviceVideoFormatPropertiesKHR(vk->phys_dev, &info, &count, formats);
    if (listed == VK_SUCCESS || listed == VK_INCOMPLETE)
        for (uint32_t i = 0; i < count; ++i)
            if (formats[i].format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16) return 1;
    return refuse(reason, size, "aucune image P010 lisible par le rendu");
}

int64_t fel_video_free_memory(const void *device)
{
    const AVVulkanDeviceContext *vk = ((const AVHWDeviceContext *) device)->hwctx;
    LOAD(vkEnumerateDeviceExtensionProperties);
    LOAD(vkGetPhysicalDeviceMemoryProperties2);
    if (!vkEnumerateDeviceExtensionProperties || !vkGetPhysicalDeviceMemoryProperties2) return -1;
    static const uint32_t limit = 1024;
    uint32_t count = limit;
    VkExtensionProperties *extensions = av_calloc(limit, sizeof(*extensions));
    if (!extensions) return -1;
    const VkResult result = vkEnumerateDeviceExtensionProperties(vk->phys_dev, NULL, &count, extensions);
    int listed = 0;
    if (result == VK_SUCCESS || result == VK_INCOMPLETE)
        for (uint32_t i = 0; i < count && !listed; ++i)
            listed = !strcmp(extensions[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    av_free(extensions);
    if (!listed) return -1;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 memory = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                                .pNext = &budget};
    vkGetPhysicalDeviceMemoryProperties2(vk->phys_dev, &memory);
    /* Plus grand tas local (la fenêtre PCIe de 256 Mio forme parfois un second tas local). */
    int best = -1;
    for (uint32_t i = 0; i < memory.memoryProperties.memoryHeapCount; ++i)
        if ((memory.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            (best < 0 || memory.memoryProperties.memoryHeaps[i].size > memory.memoryProperties.memoryHeaps[best].size))
            best = (int) i;
    if (best < 0 || !budget.heapBudget[best]) return -1;
    return budget.heapBudget[best] > budget.heapUsage[best]
        ? (int64_t) (budget.heapBudget[best] - budget.heapUsage[best]) : 0;
}

int fel_video_device_lost(const void *device)
{
    const AVVulkanDeviceContext *vk = ((const AVHWDeviceContext *) device)->hwctx;
    LOAD(vkGetDeviceProcAddr);
    PFN_vkDeviceWaitIdle wait = vkGetDeviceProcAddr
        ? (PFN_vkDeviceWaitIdle) vkGetDeviceProcAddr(vk->act_dev, "vkDeviceWaitIdle") : NULL;
    return wait && wait(vk->act_dev) == VK_ERROR_DEVICE_LOST;
}
