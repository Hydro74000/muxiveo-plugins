// Extension TensorRT qui relaie la vraie et échoue à partir d'une inférence donnée (MVO_TEST_FAIL_AT), pour
// contrôler la bascule en cours de traitement. MVO_TEST_PLUGIN : bibliothèque relayée.
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

#include "../src/trt_plugin_abi.h"

static MvoTrtApi api;
static int (*real_infer)(MvoTrtSession*, const MvoTrtInferParams*, char*, size_t);

static int failing_infer(MvoTrtSession* session, const MvoTrtInferParams* params, char* error, size_t size)
{
    static int calls = 0;
    if (++calls > atoi(getenv("MVO_TEST_FAIL_AT")))
    {
        snprintf(error, size, "panne simulée");
        return 0;
    }
    return real_infer(session, params, error, size);
}

extern "C" MVO_TRT_EXPORT const MvoTrtApi* mvo_trt_get_api(uint32_t version)
{
    void* library = dlopen(getenv("MVO_TEST_PLUGIN"), RTLD_NOW | RTLD_LOCAL);
    if (!library || version != 1) return nullptr;
    const auto get = reinterpret_cast<const MvoTrtApi* (*)(uint32_t)>(dlsym(library, "mvo_trt_get_api"));
    const MvoTrtApi* real = get ? get(version) : nullptr;
    if (!real) return nullptr;
    api = *real;
    real_infer = real->infer;
    api.infer = failing_infer;
    return &api;
}
