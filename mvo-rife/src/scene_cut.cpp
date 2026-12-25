#include "scene_cut.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr int SIDE = 240;      // grand côté visé des vignettes
constexpr int BLOCK = 24;
constexpr int RADIUS = 24;
constexpr double MIN_STD = 2.0, MAX_WEIGHT = 20.0;  // contraste d'un bloc, codes 10 bits
constexpr size_t MIN_BLOCKS = 8;

// Seuils relevés sur 45 minutes de 12 films (SDR et PQ), cas limites vérifiés à l'œil
constexpr double MIN_MAFD = 1.0;                      // en deçà, l'image n'a pas assez changé pour une coupe
constexpr double CANDIDATE_JUMP = 1.3, CANDIDATE_MAFD = 5.0;  // paires examinées (≈ 6 %)
constexpr double SURE_DROP = 0.20;
constexpr double LIKELY_DROP = 0.15, LIKELY_JUMP = 4.5;       // chute moindre : saut net de la luma exigé

}  // namespace

Thumbnail luma_thumbnail(const uint8_t* luma, int w, int h, int bytes_per_sample, int bit_depth)
{
    const int step = std::max(1, std::min(w, h) / 540);
    const int gw = w / step, gh = h / step;
    const int f = std::max(1, (int)std::lround((double)std::max(gw, gh) / SIDE));
    Thumbnail t;
    t.w = gw / f;
    t.h = gh / f;
    t.y.resize((size_t)t.w * t.h);
    std::vector<uint32_t> sum(t.w);
    const double scale = std::ldexp(1.0 / (f * f), 10 - bit_depth);
    for (int y = 0; y < t.h; y++)
    {
        std::fill(sum.begin(), sum.end(), 0u);
        for (int j = 0; j < f; j++)
        {
            const uint8_t* row = luma + (size_t)(y * f + j) * step * w * bytes_per_sample;
            for (int x = 0; x < t.w; x++)
                for (int i = 0; i < f; i++)
                {
                    const size_t p = (size_t)(x * f + i) * step * bytes_per_sample;
                    sum[x] += bytes_per_sample == 1 ? row[p] : (uint32_t)(row[p] | (row[p + 1] << 8));
                }
        }
        for (int x = 0; x < t.w; x++)
            t.y[(size_t)y * t.w + x] = (int16_t)std::min(1023.0, sum[x] * scale + 0.5);
    }
    return t;
}

double structure_match(const Thumbnail& a, const Thumbnail& b)
{
    if (a.w != b.w || a.h != b.h || a.w < BLOCK || a.h < BLOCK)
        return -1.0;
    const int w = a.w, h = a.h;
    // sommes cumulées de a et de a² : moyenne et variance de chaque position en temps constant
    std::vector<int64_t> s1((size_t)(w + 1) * (h + 1)), s2((size_t)(w + 1) * (h + 1));
    for (int y = 0; y < h; y++)
    {
        int64_t r1 = 0, r2 = 0;
        for (int x = 0; x < w; x++)
        {
            const int64_t v = a.y[(size_t)y * w + x];
            r1 += v;
            r2 += v * v;
            s1[(size_t)(y + 1) * (w + 1) + x + 1] = s1[(size_t)y * (w + 1) + x + 1] + r1;
            s2[(size_t)(y + 1) * (w + 1) + x + 1] = s2[(size_t)y * (w + 1) + x + 1] + r2;
        }
    }
    auto box = [&](const std::vector<int64_t>& s, int x, int y) {
        const size_t top = (size_t)y * (w + 1) + x, bottom = (size_t)(y + BLOCK) * (w + 1) + x;
        return s[bottom + BLOCK] - s[bottom] - s[top + BLOCK] + s[top];
    };
    constexpr int64_t n = BLOCK * BLOCK;
    double total = 0.0, weights = 0.0;
    size_t blocks = 0;
    for (int by = (h % BLOCK) / 2; by + BLOCK <= h; by += BLOCK)
        for (int bx = (w % BLOCK) / 2; bx + BLOCK <= w; bx += BLOCK)
        {
            const int16_t* q = &b.y[(size_t)by * w + bx];
            int64_t sb = 0, sbb = 0;
            for (int j = 0; j < BLOCK; j++)
                for (int i = 0; i < BLOCK; i++)
                {
                    const int64_t v = q[(size_t)j * w + i];
                    sb += v;
                    sbb += v * v;
                }
            const double vb = (double)(n * sbb - sb * sb);
            const double deviation = std::sqrt(vb) / n;
            if (deviation < MIN_STD)
                continue;
            double best = 0.0;
            for (int y = std::max(0, by - RADIUS); y <= std::min(h - BLOCK, by + RADIUS); y++)
                for (int x = std::max(0, bx - RADIUS); x <= std::min(w - BLOCK, bx + RADIUS); x++)
                {
                    const int64_t sa = box(s1, x, y);
                    const double va = (double)(n * box(s2, x, y) - sa * sa);
                    if (va <= 0.0)
                        continue;
                    const int16_t* p = &a.y[(size_t)y * w + x];
                    int32_t sab = 0;  // au plus 576 × 1023² < 2³¹
                    for (int j = 0; j < BLOCK; j++)
                    {
                        const int16_t* pr = p + (size_t)j * w;
                        const int16_t* qr = q + (size_t)j * w;
                        for (int i = 0; i < BLOCK; i++)
                            sab += (int32_t)pr[i] * qr[i];
                    }
                    best = std::max(best, (double)(n * sab - sa * sb) / std::sqrt(va * vb));
                }
            const double weight = std::min(deviation, MAX_WEIGHT);
            total += best * weight;
            weights += weight;
            blocks++;
        }
    return blocks >= MIN_BLOCKS ? total / weights : -1.0;
}

// Ressemblance de deux trames consécutives ; vers un aplat, sans bloc à chercher : celle du retour.
static double pair_match(const Thumbnail& a, const Thumbnail& b)
{
    const double match = structure_match(a, b);
    return match >= 0.0 ? match : structure_match(b, a);
}

CutVerdict SceneCutDetector::push(Thumbnail t, double mafd)
{
    CutVerdict v;
    const double jump = mafd / std::max(prev_mafd_, 0.02);
    double match = -2.0;  // ressemblance de cette paire, calculée au plus une fois
    if (waiting_ >= 0.0)
    {
        // deux aplats ne se comparent pas : rien ne confirme la coupe
        match = pair_match(prev_, t);
        v.previous = prev_mafd_ >= CANDIDATE_JUMP * mafd && match - waiting_ >= SURE_DROP;
        waiting_ = -1.0;
    }
    if (!prev_.y.empty() && mafd >= MIN_MAFD && (jump >= CANDIDATE_JUMP || mafd >= CANDIDATE_MAFD))
    {
        if (match == -2.0)
            match = pair_match(prev_, t);
        if (match >= 0.0 && match <= 1.0 - LIKELY_DROP)
        {
            // première paire du flux : aucun plan connu avant elle, la suivante décide (départ en pleine action)
            const bool first = before_.y.empty();
            const double before = first ? match : pair_match(before_, prev_);
            const double drop = (before < 0.0 ? 1.0 : before) - match;
            v.cut = drop >= SURE_DROP || (drop >= LIKELY_DROP && jump >= LIKELY_JUMP);
            if (!v.cut && match <= 1.0 - SURE_DROP)
            {
                v.wait = true;
                waiting_ = match;
            }
        }
    }
    prev_mafd_ = mafd;
    before_ = std::move(prev_);
    prev_ = std::move(t);
    return v;
}
