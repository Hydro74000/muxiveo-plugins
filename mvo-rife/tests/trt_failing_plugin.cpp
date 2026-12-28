// Extension TensorRT qui relaie la vraie et échoue à partir d'une inférence donnée (MVO_TEST_FAIL_AT), pour
// contrôler la bascule en cours de traitement. MVO_TEST_FAIL_GRAPH_AT : même panne, pour le graphe des visages seul.
// MVO_TEST_PLUGIN : bibliothèque relayée.
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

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

static MvoTrtApi2 api2;
static MvoTrtApi2 real2;
static MvoTrtSession* faces;

static MvoTrtSession* watching_create(const MvoTrtGraphParams* params, char* error, size_t size)
{
    MvoTrtSession* session = real2.graph_create(params, error, size);
    if (strncmp(params->cache_name, "face-", 5) == 0) faces = session;
    return session;
}

static int failing_graph(MvoTrtSession* session, const uint64_t* inputs, int count, uint64_t output, char* error, size_t size)
{
    static int calls = 0;
    const char* at = getenv("MVO_TEST_FAIL_GRAPH_AT");
    if (at && session == faces && ++calls > atoi(at))
    {
        snprintf(error, size, "panne simulée");
        return 0;
    }
    return real2.graph_infer(session, inputs, count, output, error, size);
}

extern "C" MVO_TRT_EXPORT const MvoTrtApi* mvo_trt_get_api(uint32_t version)
{
    void* library = dlopen(getenv("MVO_TEST_PLUGIN"), RTLD_NOW | RTLD_LOCAL);
    if (!library) return nullptr;
    const auto get = reinterpret_cast<const MvoTrtApi* (*)(uint32_t)>(dlsym(library, "mvo_trt_get_api"));
    const MvoTrtApi* real = get ? get(version) : nullptr;
    if (!real) return nullptr;
    if (version == MVO_TRT_ABI_VERSION_GRAPH)
    {
        real2 = api2 = *reinterpret_cast<const MvoTrtApi2*>(real);
        api2.graph_create = watching_create;
        api2.graph_infer = failing_graph;
        return &api2.v1;
    }
    api = *real;
    real_infer = real->infer;
    api.infer = failing_infer;
    return &api;
}
