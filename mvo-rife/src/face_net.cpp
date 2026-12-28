// Visages reconstruits : réseaux (voir face_net.h).
#include "face_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "face_attention.h"
#include "restore_auto.h"

namespace fs = std::filesystem;

namespace face
{

namespace
{

constexpr int WORDS = 1024, DEPTH = 256, CELLS = 16 * 16;
constexpr const char* NETWORKS[] = {"yunet", "face-encoder", "face-decoder"};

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
    if (dev && blobs)
        dev->reclaim_blob_allocator(blobs);
    if (dev && staging)
        dev->reclaim_staging_allocator(staging);
    blobs = staging = nullptr;
    dev = nullptr;
}

bool Restorer::load(ncnn::VulkanDevice* device, const fs::path& dir, bool fp16, std::string& error)
{
    std::vector<unsigned char> raw;
    if (!read_file(dir / "codebook.bin", raw) || raw.size() != (size_t)WORDS * DEPTH * 4)
    {
        error = "dictionnaire des visages illisible";
        return false;
    }
    dev = device;
    book.resize((size_t)WORDS * DEPTH);
    std::memcpy(book.data(), raw.data(), raw.size());
    norm.assign(WORDS, 0.f);
    for (int i = 0; i < WORDS; i++)
        for (int k = 0; k < DEPTH; k++)
            norm[i] += book[(size_t)i * DEPTH + k] * book[(size_t)i * DEPTH + k];
    blobs = dev->acquire_blob_allocator();
    staging = dev->acquire_staging_allocator();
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
        {
            release();
            return false;
        }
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
