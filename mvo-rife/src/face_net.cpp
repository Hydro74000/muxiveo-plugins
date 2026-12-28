// Visages reconstruits : réseaux (voir face_net.h).
#include "face_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>

#include "command.h"

#include "face_attention.h"
#include "model_fingerprint.h"
#include "restore_auto.h"

#include "restore_copy.comp.hex.h"

namespace fs = std::filesystem;

namespace face
{

namespace
{

constexpr int WORDS = 1024, DEPTH = 256, CELLS = 16 * 16;
constexpr const char* NETWORKS[] = {"yunet", "face-encoder", "face-decoder", "face-kind"};

bool read_file(const fs::path& path, std::vector<unsigned char>& bytes)
{
#ifdef _WIN32
    FILE* fp = _wfopen(path.wstring().c_str(), L"rb");
#else
    FILE* fp = fopen(path.string().c_str(), "rb");
#endif
    if (!fp)
        return false;
    std::error_code ec;
    const uintmax_t size = fs::file_size(path, ec);
    if (!ec && size < (uintmax_t)1 << 30)
        bytes.resize((size_t)size);
    const bool ok = !ec && fread(bytes.data(), 1, bytes.size(), fp) == bytes.size();
    fclose(fp);
    return ok;
}

bool load_net(ncnn::Net& net, const fs::path& dir, const char* name, std::string& error)
{
    net.register_custom_layer("mvo.FaceAttention", FaceAttention_layer_creator);
    std::vector<unsigned char> param;
    const fs::path pp = dir / (std::string(name) + ".ncnn.param"), mp = dir / (std::string(name) + ".ncnn.bin");
    if (!read_file(pp, param))
    {
        error = "réseau des visages introuvable : " + pp.u8string();
        return false;
    }
    param.push_back(0);
#ifdef _WIN32
    FILE* fp = _wfopen(mp.wstring().c_str(), L"rb");
#else
    FILE* fp = fopen(mp.string().c_str(), "rb");
#endif
    // poids lus au fil de l'eau : pas de copie du fichier entier en mémoire
    const bool ok = fp && net.load_param_mem((const char*)param.data()) == 0 && net.load_model(fp) == 0;
    if (fp)
        fclose(fp);
    if (!ok)
        error = "réseau des visages illisible : " + mp.u8string();
    return ok;
}

ncnn::Mat planes(const float* src, int w, int h, int c)
{
    ncnn::Mat m(w, h, c);
    if (!m.empty())
        for (int k = 0; k < c; k++)
            std::memcpy(m.channel(k), src + (size_t)w * h * k, (size_t)w * h * sizeof(float));
    return m;
}

}  // namespace

bool Detector::load(const fs::path& dir, std::string& error)
{
    net.opt.num_threads = 1;
    net.opt.use_vulkan_compute = false;
    return load_net(net, dir, NETWORKS[0], error);
}

bool Judge::load(const fs::path& dir, std::string& error)
{
    net.opt.num_threads = 1;
    net.opt.use_vulkan_compute = false;
    return load_net(net, dir, NETWORKS[3], error);
}

bool Judge::drawn(const float* rgb) const
{
    constexpr int CELL = 4, W = SIDE / CELL;
    constexpr float MEAN[3] = {.485f, .456f, .406f}, DEV[3] = {.229f, .224f, .225f};
    ncnn::Mat x(W, W, 3), out;
    if (x.empty())
        throw std::bad_alloc();
    for (int c = 0; c < 3; c++)
        for (int y = 0; y < W; y++)
            for (int i = 0; i < W; i++)
            {
                float s = 0;
                for (int v = 0; v < CELL; v++)
                    for (int u = 0; u < CELL; u++)
                        s += rgb[(size_t)c * AREA + (size_t)(y * CELL + v) * SIDE + i * CELL + u];
                x.channel(c).row(y)[i] = (s / (CELL * CELL) - MEAN[c]) / DEV[c];
            }
    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", x) || ex.extract("out0", out) || out.total() < 1)
        throw std::runtime_error("classeur de visages sans réponse");
    return !(out[0] <= DRAWN);
}

std::vector<Found> Detector::run(const float* bgr, int w, int h, float min_width) const
{
    struct Box
    {
        float score, x, y, w, h;
        Points p;
    };
    std::vector<Box> boxes;
    ncnn::Extractor ex = net.create_extractor();
    ex.input("in0", planes(bgr, w, h, 3));
    const auto squash = [](float v) { return 1.f / (1.f + std::exp(-v)); };
    for (const int s : {8, 16, 32})
    {
        const std::string t = std::to_string(s);
        ncnn::Mat cls, obj, box, pts;
        if (ex.extract(("cls" + t).c_str(), cls) || ex.extract(("obj" + t).c_str(), obj) || ex.extract(("box" + t).c_str(), box)
            || ex.extract(("pts" + t).c_str(), pts))
            return {};
        for (int y = 0; y < cls.h; y++)
            for (int x = 0; x < cls.w; x++)
            {
                const float score = std::sqrt(squash(cls.channel(0).row(y)[x]) * squash(obj.channel(0).row(y)[x]));
                if (!(score >= .8f))
                    continue;
                const auto at = [&](const ncnn::Mat& m, int k) { return m.channel(k).row(y)[x]; };
                Box b;
                b.score = score;
                b.w = std::exp(at(box, 2)) * s;
                b.h = std::exp(at(box, 3)) * s;
                b.x = (x + at(box, 0)) * s - b.w / 2;
                b.y = (y + at(box, 1)) * s - b.h / 2;
                for (int k = 0; k < 10; k++)
                    b.p[k] = (at(pts, k) + (k & 1 ? y : x)) * s;
                boxes.push_back(b);
            }
    }
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    std::vector<Box> kept;
    for (const Box& b : boxes)
    {
        const bool covered = std::any_of(kept.begin(), kept.end(), [&](const Box& k) {
            const float iw = std::min(b.x + b.w, k.x + k.w) - std::max(b.x, k.x), ih = std::min(b.y + b.h, k.y + k.h) - std::max(b.y, k.y);
            return iw > 0 && ih > 0 && iw * ih > .3f * (b.w * b.h + k.w * k.h - iw * ih);
        });
        if (!covered)
            kept.push_back(b);
    }
    std::vector<Found> found;
    for (const Box& b : kept)
        if (b.w >= min_width && std::all_of(b.p.begin(), b.p.end(), [](double v) { return std::isfinite(v); }))
            found.push_back(Found{b.p, b.w});
    std::stable_sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.width > b.width; });
    return found;
}

Restorer::~Restorer() { release(); }

bool Restorer::present(const fs::path& dir)
{
    std::error_code ec;
    bool ok = fs::is_regular_file(dir / "codebook.bin", ec);
    for (const char* n : NETWORKS)
        for (const char* e : {".ncnn.param", ".ncnn.bin"})
            ok = ok && fs::is_regular_file(dir / (std::string(n) + e), ec);
    return ok;
}

void Restorer::release()
{
    encoder.clear();
    decoder.clear();
    trt.reset();
    delete copy;
    copy = nullptr;
    if (dev && blobs)
        dev->reclaim_blob_allocator(blobs);
    if (dev && staging)
        dev->reclaim_staging_allocator(staging);
    blobs = staging = nullptr;
    dev = nullptr;
}

static std::string file_sha256(const fs::path& path)
{
    std::vector<unsigned char> bytes;
    return read_file(path, bytes) ? sha256_hex(bytes.data(), bytes.size()) : std::string();
}

// Graphe ONNX du réseau entier, écrit une fois dans le dossier de cache : suite de morceaux, propres à la recette ou pris
// dans les fichiers de poids ; empreinte contrôlée à l'écriture et à chaque reprise.
static bool compose_graph(const fs::path& dir, const fs::path& cache, fs::path& graph, std::string& name, std::string& reason)
{
    std::vector<unsigned char> recipe;
    constexpr size_t MAGIC = 10, HEAD = MAGIC + 65;
    if (!read_file(dir / "face-graph.bin", recipe) || recipe.size() < HEAD || std::memcmp(recipe.data(), "MVOGRAPH1\n", MAGIC) != 0)
    {
        reason = "graphe TensorRT des visages absent";
        return false;
    }
    const std::string sha((const char*)recipe.data() + MAGIC, 64);
    name = "face-" + sha.substr(0, 12);
    graph = cache / (name + ".onnx");
    std::error_code ec;
    if (fs::is_regular_file(graph, ec) && file_sha256(graph) == sha)
        return true;
    std::vector<unsigned char> source[3];
    const char* files[3] = {"face-encoder.ncnn.bin", "face-decoder.ncnn.bin", "codebook.bin"};
    uint64_t most = recipe.size();  // chaque octet servi une fois au plus : taille bornée, même recette endommagée
    for (const char* f : files)
        most += fs::file_size(dir / f, ec);
    if (ec)
    {
        reason = "poids des visages illisibles";
        return false;
    }
    std::vector<unsigned char> out;
    for (size_t p = HEAD; p < recipe.size();)
    {
        uint32_t kind;
        uint64_t offset, size;
        if (recipe.size() - p < 24)
            break;
        std::memcpy(&kind, &recipe[p], 4);
        std::memcpy(&offset, &recipe[p + 8], 8);
        std::memcpy(&size, &recipe[p + 16], 8);
        p += 24;
        const std::vector<unsigned char>* from = &recipe;
        if (kind == 0xffffffffu)
        {
            offset = p;
            p += std::min<uint64_t>(size, recipe.size() - p);
        }
        else if (kind < 3)
        {
            from = &source[kind];
            if (from->empty() && !read_file(dir / files[kind], source[kind]))
                break;
        }
        else
            break;
        if (offset > from->size() || size > from->size() - offset || size > most - out.size())
            break;
        out.insert(out.end(), from->begin() + (std::ptrdiff_t)offset, from->begin() + (std::ptrdiff_t)(offset + size));
    }
    if (sha256_hex(out.data(), out.size()) != sha)
    {
        reason = "graphe TensorRT des visages endommagé";
        return false;
    }
    fs::create_directories(cache, ec);
    const fs::path partial = cache / (name + "." + std::to_string(std::random_device()()) + ".partial");
#ifdef _WIN32
    FILE* fp = _wfopen(partial.wstring().c_str(), L"wb");
#else
    FILE* fp = fopen(partial.string().c_str(), "wb");
#endif
    bool ok = fp && fwrite(out.data(), 1, out.size(), fp) == out.size();
    if (fp)
        ok = fclose(fp) == 0 && ok;
    if (ok)
        fs::rename(partial, graph, ec);
    if (!ok || ec)
    {
        fs::remove(partial, ec);
        reason = "graphe TensorRT des visages non écrit dans " + cache.u8string();
        return false;
    }
    fs::remove(partial, ec);
    return true;
}

bool Restorer::load_trt(const Accelerator& a, std::string& reason)
{
    fs::path graph;
    std::string name;
    if (!compose_graph(dir, a.cache, graph, name, reason))
        return false;
    auto t = std::make_unique<TrtBackend>();
    if (!t->load(a.plugin, dev, a.quiet, reason, true) || !t->open_graph(graph, name, SIDE, SIDE, a.cache, reason))
        return false;
    if (t->graph_inputs() != 1 || t->output().c != 1)
    {
        reason = "graphe des visages inattendu";
        return false;
    }
    trt_opt.use_vulkan_compute = true;
    trt_opt.use_fp16_packed = trt_opt.use_fp16_storage = true;
    trt_opt.use_fp16_arithmetic = false;
    trt_opt.blob_vkallocator = trt_opt.workspace_vkallocator = blobs;
    trt_opt.staging_vkallocator = staging;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(restore_copy_comp_data, sizeof(restore_copy_comp_data), trt_opt, spirv) != 0)
        return false;
    copy = new ncnn::Pipeline(dev);
    copy->set_optimal_local_size_xyz(8, 8, 1);
    if (copy->create(spirv.data(), spirv.size() * 4, std::vector<ncnn::vk_specialization_type>()) != 0)
        return false;
    trt = std::move(t);
    return true;
}

void Restorer::record_copy(ncnn::VkCompute& cmd, const ncnn::VkMat& from, int channels, const ncnn::VkMat& to) const
{
    std::vector<ncnn::vk_constant_type> k(9);
    k[0].i = SIDE;
    k[1].i = SIDE;
    k[2].i = channels;
    k[3].i = (int)from.cstep;
    k[4].i = SIDE;
    k[5].i = SIDE;
    k[6].i = 0;
    k[7].i = 0;
    k[8].i = (int)to.cstep;
    ncnn::VkMat size;
    size.w = SIDE;
    size.h = SIDE;
    size.c = 1;
    cmd.record_pipeline(copy, {from, to}, k, size);
}

bool Restorer::run_trt(const float* rgb, Plane& luma, std::string& why)
{
    why = "copie vers le graphe";
    ncnn::Mat host(SIDE, SIDE, 3, (size_t)2u, 1);
    if (host.empty())
        return false;
    restore_auto::detail::for_tasks(3, [&](int k) {
        unsigned short* o = host.channel(k);
        const float* p = rgb + (size_t)AREA * k;
        for (int i = 0; i < AREA; i++)
            o[i] = ncnn::float32_to_float16(p[i]);
    });
    {
        ncnn::VkCompute cmd(dev);
        ncnn::VkMat up;
        cmd.record_clone(host, up, trt_opt);
        if (up.empty())
            return false;
        record_copy(cmd, up, 3, trt->input(0));
        if (cmd.submit_and_wait() != 0)
            return false;
    }
    ncnn::Mat out;
    if (!trt->infer_graph(why))
        return false;
    why = "lecture du résultat";
    // Tampon partagé avec CUDA, sans allocateur ncnn : relu par une copie.
    ncnn::VkCompute cmd(dev);
    ncnn::VkMat down;
    down.create(SIDE, SIDE, 1, (size_t)2u, 1, blobs);
    if (down.empty())
        return false;
    record_copy(cmd, trt->output(), 1, down);
    cmd.record_clone(down, out, trt_opt);
    if (cmd.submit_and_wait() != 0 || out.empty())
        return false;
    luma.resize((size_t)AREA);
    const unsigned short* p = out.channel(0);
    for (int i = 0; i < AREA; i++)
    {
        const float v = ncnn::float16_to_float32(p[i]);
        if (!std::isfinite(v))
            return false;
        luma[i] = std::clamp(v, 0.f, 1.f);
    }
    return true;
}

bool Restorer::load(ncnn::VulkanDevice* device, const fs::path& folder, bool half, const Accelerator& accelerator, std::string& error)
{
    dev = device;
    dir = folder;
    fp16 = half;
    blobs = dev->acquire_blob_allocator();
    staging = dev->acquire_staging_allocator();
    std::string reason;
    if (fp16 && !accelerator.plugin.empty())
    {
        if (load_trt(accelerator, reason))
            return true;
        delete copy;
        copy = nullptr;
        fprintf(stderr, "warning: visages : TensorRT indisponible (%s), calcul en Vulkan\n", reason.c_str());
    }
    if (load_vulkan(error))
        return true;
    release();
    return false;
}

bool Restorer::load_vulkan(std::string& error)
{
    std::vector<unsigned char> raw;
    if (!read_file(dir / "codebook.bin", raw) || raw.size() != (size_t)WORDS * DEPTH * 4)
    {
        error = "dictionnaire des visages illisible";
        return false;
    }
    book.resize((size_t)WORDS * DEPTH);
    std::memcpy(book.data(), raw.data(), raw.size());
    norm.assign(WORDS, 0.f);
    for (int i = 0; i < WORDS; i++)
        for (int k = 0; k < DEPTH; k++)
            norm[i] += book[(size_t)i * DEPTH + k] * book[(size_t)i * DEPTH + k];
    for (ncnn::Net* n : {&encoder, &decoder})
    {
        n->opt.num_threads = 1;
        n->opt.use_vulkan_compute = true;
        // le choix des formes exige la précision simple ; la sortie se contente de 16 bits
        n->opt.use_fp16_packed = n->opt.use_fp16_storage = fp16 && n == &decoder;
        n->opt.use_fp16_arithmetic = false;
        n->opt.use_int8_storage = false;
        n->opt.use_bf16_storage = false;
        n->opt.blob_vkallocator = n->opt.workspace_vkallocator = blobs;
        n->opt.staging_vkallocator = staging;
        n->set_vulkan_device(dev);
        if (!load_net(*n, dir, n == &encoder ? NETWORKS[1] : NETWORKS[2], error))
            return false;
    }
    return true;
}

void Restorer::trim()
{
    if (blobs)
        blobs->clear();
    if (staging)
        staging->clear();
}

bool Restorer::run(const float* rgb, Plane& luma, std::string& error)
{
    if (trt)
    {
        std::string why;
        if (run_trt(rgb, luma, why))
            return true;
        trt.reset();
        fprintf(stderr, "warning: visages : échec de TensorRT (%s), suite du film en Vulkan\n", why.c_str());
        if (!load_vulkan(error))
            return false;
    }
    error = "calcul du réseau des visages impossible";
    const ncnn::Mat x = planes(rgb, SIDE, SIDE, 3);
    ncnn::Mat z, mid, low, out;
    {
        ncnn::Extractor ex = encoder.create_extractor();
        if (x.empty() || ex.input("in0", x) || ex.extract("out0", z) || ex.extract("out1", mid) || ex.extract("out2", low))
            return false;
    }
    if (z.w != 16 || z.h != 16 || z.c != DEPTH)
        return false;
    ncnn::Mat q(16, 16, DEPTH);
    if (q.empty())
        return false;
    bool finite = true;
    std::vector<int> choice(CELLS);
    restore_auto::detail::for_tasks(8, [&](int t) {
        for (int i = CELLS / 8 * t; i < CELLS / 8 * (t + 1); i++)
        {
            float v[DEPTH], best = 1e30f;
            for (int k = 0; k < DEPTH; k++)
                v[k] = z.channel(k)[i];
            int at = -1;
            for (int j = 0; j < WORDS; j++)
            {
                const float* w = book.data() + (size_t)j * DEPTH;
                float s[8] = {};
                for (int k = 0; k < DEPTH; k += 8)
                    for (int l = 0; l < 8; l++)
                        s[l] += v[k + l] * w[k + l];
                const float d = norm[j] - 2 * (s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7]);
                if (d < best)
                {
                    best = d;
                    at = j;
                }
            }
            choice[i] = at;
        }
    });
    for (int i = 0; i < CELLS; i++)
    {
        finite = finite && choice[i] >= 0;
        if (finite)
            for (int k = 0; k < DEPTH; k++)
                q.channel(k)[i] = book[(size_t)choice[i] * DEPTH + k];
    }
    if (!finite)
        return false;
    {
        ncnn::Extractor ex = decoder.create_extractor();
        if (ex.input("in0", q) || ex.input("in1", mid) || ex.input("in2", low) || ex.input("in3", x) || ex.extract("out0", out))
            return false;
    }
    if ((int64_t)out.w * out.h * out.c != AREA)
        return false;
    luma.resize((size_t)AREA);
    std::memcpy(luma.data(), out.channel(0), (size_t)AREA * sizeof(float));
    for (float& v : luma)
    {
        if (!std::isfinite(v))
            return false;
        v = std::clamp(v, 0.f, 1.f);
    }
    error.clear();
    return true;
}

}  // namespace face
