// Visages reconstruits : calculs du processeur (voir face_math.h).
#include "face_math.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>

#include "restore_auto.h"

using restore_auto::detail::for_rows;
using restore_auto::detail::for_tasks;

namespace face
{

namespace
{

constexpr int TABLE = 8192;
constexpr double KNEE = 0.3, PEAK = 40.0;  // courbe d'affichage : linéaire jusqu'au genou, puis épaule
const double MA = -KNEE * KNEE * (PEAK - 1) / (KNEE * KNEE - 2 * KNEE + PEAK);
const double MB = (KNEE * KNEE - 2 * KNEE * PEAK + PEAK) / (PEAK - 1);
const double MC = (MB + KNEE) * (MB + KNEE) / (MB - MA);
// repères du visage dans le carré (FFHQ)
constexpr double TARGET[10] = {192.98, 239.95, 318.90, 240.19, 256.64, 314.02, 201.26, 371.41, 313.09, 371.15};
constexpr float LR = .2126f, LG = .7152f, LB = .0722f;

inline float lookup(const std::vector<float>& t, float u)  // u de 0 à 1
{
    const float p = std::clamp(u, 0.f, 1.f) * (TABLE - 1);
    const int i = std::min((int)p, TABLE - 2);
    return t[i] + (t[i + 1] - t[i]) * (p - i);
}

std::vector<float> kernel(double sigma)
{
    const int r = (int)(3 * sigma + .5);
    std::vector<float> k(r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++)
        sum += std::exp(-i * i / (2 * sigma * sigma));
    for (int i = 0; i <= r; i++)
        k[i] = (float)(std::exp(-i * i / (2 * sigma * sigma)) / sum);
    return k;
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(MVO_FACE_PLAIN)
typedef float Four __attribute__((vector_size(16)));
#else  // MSVC : mêmes calculs, composante par composante
struct Four
{
    float v[4];
    float& operator[](int i) { return v[i]; }
    float operator[](int i) const { return v[i]; }
};
inline Four operator+(const Four& a, const Four& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]}; }
inline Four operator*(const Four& a, const Four& b) { return {a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]}; }
inline Four operator*(const Four& a, float b) { return {a[0] * b, a[1] * b, a[2] * b, a[3] * b}; }
#endif

inline Four load(const float* p)
{
    Four v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

// coefficients bicubiques (a = −0,75), comme la référence
inline Four cubic(float t)
{
    const Four c0{0, 1, 0, 0}, c1{-.75f, 0, .75f, 0}, c2{1.5f, -2.25f, 1.5f, -.75f}, c3{-.75f, 1.25f, -1.25f, .75f};
    const Four v{t, t, t, t};
    return c0 + v * (c1 + v * (c2 + v * c3));
}

inline float smooth(float x)
{
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3 - 2 * x);
}

const Plane& mask()  // ovale du visage, bord doux
{
    static const Plane m = [] {
        Plane a((size_t)AREA), b((size_t)AREA);
        for (int y = 0; y < SIDE; y++)
            for (int x = 0; x < SIDE; x++)
            {
                const double u = (x - 256) / 130.5, v = (y - 278) / 160.5;
                a[(size_t)y * SIDE + x] = u * u + v * v <= 1 ? 1.f : 0.f;
            }
        blur(a.data(), SIDE, SIDE, 14, b.data());
        return b;
    }();
    return m;
}

Plane blurred(const float* v, double sigma)
{
    Plane r((size_t)AREA);
    blur(v, SIDE, SIDE, sigma, r.data());
    return r;
}

// contraste local des traits
Plane energy(const float* v)
{
    Plane a = blurred(v, .8);
    const Plane b = blurred(v, 4);
    for (int i = 0; i < AREA; i++)
        a[i] = (a[i] - b[i]) * (a[i] - b[i]);
    a = blurred(a.data(), 5);
    for (float& x : a)
        x = std::sqrt(x + 1e-7f);
    return a;
}

// part du détail fin face au détail large, dans l'ovale : baisse avec le flou
double fineness(const float* v)
{
    const Plane a = blurred(v, .6), b = blurred(v, 1.2), c = blurred(v, 2.4), d = blurred(v, 4.8), &m = mask();
    double f = 0, g = 0;
    for (int i = 0; i < AREA; i++)
    {
        f += (double)(a[i] - b[i]) * (a[i] - b[i]) * m[i];
        g += (double)(c[i] - d[i]) * (c[i] - d[i]) * m[i];
    }
    return g > 0 ? std::sqrt(f / g) : 0.0;
}

inline uint32_t hashed(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

template <class T>
void put(uint8_t* row, int x, float v)
{
    ((T*)row)[x] = (T)v;
}

}  // namespace

Affine Affine::inverse() const
{
    const double d = m[0] * m[4] - m[1] * m[3];
    Affine r;
    r.m[0] = m[4] / d;
    r.m[1] = -m[1] / d;
    r.m[3] = -m[3] / d;
    r.m[4] = m[0] / d;
    r.m[2] = -(r.m[0] * m[2] + r.m[1] * m[5]);
    r.m[5] = -(r.m[3] * m[2] + r.m[4] * m[5]);
    return r;
}

Affine align(const Points& p, double& residual)
{
    double cx = 0, cy = 0, tx = 0, ty = 0;
    for (int i = 0; i < 10; i += 2)
    {
        cx += p[i] / 5;
        cy += p[i + 1] / 5;
        tx += TARGET[i] / 5;
        ty += TARGET[i + 1] / 5;
    }
    double d = 0, c = 0, s = 0;
    for (int i = 0; i < 10; i += 2)
    {
        const double x = p[i] - cx, y = p[i + 1] - cy, u = TARGET[i] - tx, v = TARGET[i + 1] - ty;
        d += x * x + y * y;
        c += x * u + y * v;
        s += x * v - y * u;
    }
    c /= std::max(d, 1e-9);
    s /= std::max(d, 1e-9);
    Affine a;
    a.m[0] = c;
    a.m[1] = -s;
    a.m[2] = tx - (c * cx - s * cy);
    a.m[3] = s;
    a.m[4] = c;
    a.m[5] = ty - (s * cx + c * cy);
    residual = 0;
    for (int i = 0; i < 10; i += 2)
        residual += (std::abs(a.m[0] * p[i] + a.m[1] * p[i + 1] + a.m[2] - TARGET[i])
                     + std::abs(a.m[3] * p[i] + a.m[4] * p[i + 1] + a.m[5] - TARGET[i + 1])) / 10;
    return a;
}

void blur(const float* src, int w, int h, double sigma, float* dst)
{
    const std::vector<float> k = kernel(sigma);
    const int r = (int)k.size() - 1;
    Plane tmp((size_t)w * h);
    for_rows(h, [&](int y0, int y1) {  // verticale : lignes entières
        for (int y = y0; y < y1; y++)
        {
            float* __restrict o = tmp.data() + (size_t)y * w;
            const float* c = src + (size_t)y * w;
            for (int x = 0; x < w; x++)
                o[x] = c[x] * k[0];
            for (int i = 1; i <= r; i++)
            {
                const float *a = src + (size_t)std::max(y - i, 0) * w, *b = src + (size_t)std::min(y + i, h - 1) * w;
                const float q = k[i];
                for (int x = 0; x < w; x++)
                    o[x] += (a[x] + b[x]) * q;
            }
        }
    });
    for_rows(h, [&](int y0, int y1) {
        std::vector<float> line((size_t)w + 2 * r);
        for (int y = y0; y < y1; y++)
        {
            const float* s = tmp.data() + (size_t)y * w;
            std::fill(line.begin(), line.begin() + r, s[0]);
            std::copy(s, s + w, line.begin() + r);
            std::fill(line.begin() + r + w, line.end(), s[w - 1]);
            const float* c = line.data() + r;
            float* __restrict o = dst + (size_t)y * w;
            for (int x = 0; x < w; x++)
                o[x] = c[x] * k[0];
            for (int i = 1; i <= r; i++)
            {
                const float *a = c - i, *b = c + i;
                const float q = k[i];
                for (int x = 0; x < w; x++)
                    o[x] += (a[x] + b[x]) * q;
            }
        }
    });
}

void sample(const float* src, int w, int h, const float* gx, const float* gy, int n, bool border, float* dst)
{
    for (int i = 0; i < n; i++)
    {
        const float x = std::clamp(gx[i], -4.f, w + 4.f), y = std::clamp(gy[i], -4.f, h + 4.f);
        const int ix = (int)(x + 8) - 8, iy = (int)(y + 8) - 8;  // partie entière inférieure
        const Four wx = cubic(x - ix), wy = cubic(y - iy);
        Four rows[4];
        if (ix >= 1 && iy >= 1 && ix + 2 < w && iy + 2 < h)
        {
            const float* s = src + (size_t)(iy - 1) * w + ix - 1;
            for (int j = 0; j < 4; j++)
                rows[j] = load(s + (size_t)j * w);
        }
        else
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    const int u = ix - 1 + k, v = iy - 1 + j;
                    const bool in = border || (u >= 0 && v >= 0 && u < w && v < h);
                    rows[j][k] = in ? src[(size_t)std::clamp(v, 0, h - 1) * w + std::clamp(u, 0, w - 1)] : 0.f;
                }
        const Four s = (rows[0] * wy[0] + rows[1] * wy[1] + rows[2] * wy[2] + rows[3] * wy[3]) * wx;
        dst[i] = s[0] + s[1] + s[2] + s[3];
    }
}

void Light::init(const FrameFormat& f, const ColorParams& c, const std::string& transfer)
{
    fmt = f;
    color = c;
    wide = std::abs(c.kr - .2627f) < 1e-3f;
    hlg = transfer == "hlg";
    const float shift = (float)(1 << (f.bit_depth - 8));
    code_max = (float)((1 << f.bit_depth) - 1);
    y_off = c.full_range ? 0.f : 16 * shift;
    y_range = c.full_range ? code_max : 219 * shift;
    c_off = 128 * shift;
    c_range = c.full_range ? code_max : 224 * shift;
    t_eotf.resize(TABLE);
    t_oetf.resize(TABLE);
    t_down.resize(TABLE);
    t_up.resize(TABLE);
    constexpr double m1 = 2610. / 16384, m2 = 2523. / 32, c1 = 3424. / 4096, c2 = 2413. / 128, c3 = 2392. / 128;
    constexpr double ha = .17883277, hb = .28466892, hc = .55991073;
    for (int i = 0; i < TABLE; i++)
    {
        const double u = (double)i / (TABLE - 1), l = u * u * u * u * 10000;  // luminance indexée par sa racine quatrième
        double e, o;
        if (transfer == "pq")
        {
            const double p = std::pow(u, 1 / m2), y = std::pow(l / 10000, m1);
            e = 10000 * std::pow(std::max(p - c1, 0.) / (c2 - c3 * p), 1 / m1);
            o = std::pow((c1 + c2 * y) / (1 + c3 * y), m2);
        }
        else if (transfer == "hlg")
        {
            const double s = u <= .5 ? u * u / 3 : (std::exp((u - hc) / ha) + hb) / 12, q = l / 1000;
            e = 1000 * s;  // lumière de la scène : gain commun aux trois composantes dans display()
            o = q <= 1. / 12 ? std::sqrt(3 * q) : ha * std::log(12 * q - hb) + hc;
        }
        else
        {
            e = 100 * std::pow(u, 2.4);
            o = std::pow(l / 100, 1 / 2.4);
        }
        t_eotf[i] = (float)e;
        t_oetf[i] = (float)o;
        const double x = u * u * PEAK;  // courbe d'affichage indexée par la racine carrée
        t_down[i] = (float)std::pow(std::clamp(x <= KNEE ? x : MC * (x + MA) / (x + MB), 0., 1.), 1 / 2.2);
        const double t = std::pow(std::min(u, .999), 2.2), q = t / MC;
        t_up[i] = (float)(t <= KNEE ? t : (MB * q - MA) / std::max(1 - q, 1e-4));
    }
}

inline float Light::eotf(float e) const { return lookup(t_eotf, e); }
inline float Light::oetf(float l) const { return lookup(t_oetf, std::sqrt(std::sqrt(std::max(l, 0.f) / 10000.f))); }
// HLG : lumière de la scène ↔ de l'écran (1000 nits, gamma 1,2 sur la luminance)
inline void Light::display(float* c) const
{
    if (!hlg)
        return;
    const float g = std::pow(std::max(color.kr * c[0] + (1 - color.kr - color.kb) * c[1] + color.kb * c[2], 1e-3f) / 1000, .2f);
    for (int k = 0; k < 3; k++)
        c[k] *= g;
}
inline void Light::scene(float* c) const
{
    if (!hlg)
        return;
    const float g = std::pow(std::max(color.kr * c[0] + (1 - color.kr - color.kb) * c[1] + color.kb * c[2], 1e-3f) / 1000, -1.f / 6);
    for (int k = 0; k < 3; k++)
        c[k] *= g;
}
inline float Light::down(float x) const { return lookup(t_down, std::sqrt(std::max(x, 0.f) / (float)PEAK)); }
inline float Light::up(float d) const { return lookup(t_up, d); }

namespace
{

// échantillons de la trame lus en flottant
struct Reader
{
    const uint8_t* p;
    int bytes;
    float at(int64_t i) const { return bytes == 2 ? (float)((const uint16_t*)p)[i] : (float)p[i]; }
};

// région de l'image, moyennée par blocs de q pixels, en R'G'B' (0 à 1) ; (x0, y0) multiples de q et du pas de la chroma
struct Region
{
    int x0 = 0, y0 = 0, w = 0, h = 0, q = 1;
};

template <class F>
void rgb_rows(const uint8_t* frame, const FrameFormat& fmt, const ColorParams& color, float y_off, float y_range, float c_off,
              float c_range, const Region& r, F&& row_done)
{
    const Reader f{frame, fmt.bytes_per_sample};
    const int cw = fmt.chroma_width(), ch = fmt.chroma_height();
    const int64_t cb = fmt.luma_samples(), cr = cb + fmt.chroma_samples();
    const float ox = fmt.sub_x > 1 && color.siting == ChromaSiting::Center ? .5f : 0.f;
    const float oy = fmt.sub_y > 1 && color.siting != ChromaSiting::TopLeft ? .5f : 0.f;
    const float kr = color.kr, kb = color.kb, kg = 1 - kr - kb;
    std::vector<int> i0(r.w), i1(r.w);
    std::vector<float> fx(r.w);
    for (int x = 0; x < r.w; x++)
    {
        const float c = std::clamp((r.x0 + (x + .5f) * r.q - .5f - ox) / fmt.sub_x, 0.f, cw - 1.f);
        i0[x] = (int)c;
        i1[x] = std::min(i0[x] + 1, cw - 1);
        fx[x] = c - i0[x];
    }
    for_rows(r.h, [&](int a, int b) {
        std::vector<float> e((size_t)r.w * 3);
        for (int y = a; y < b; y++)
        {
            const float c = std::clamp((r.y0 + (y + .5f) * r.q - .5f - oy) / fmt.sub_y, 0.f, ch - 1.f);
            const int j0 = (int)c, j1 = std::min(j0 + 1, ch - 1);
            const float fy = c - j0;
            const auto chroma = [&](int64_t base, int x) {
                const int64_t p = base + (int64_t)j0 * cw, q = base + (int64_t)j1 * cw;
                const float u = f.at(p + i0[x]) * (1 - fx[x]) + f.at(p + i1[x]) * fx[x];
                const float v = f.at(q + i0[x]) * (1 - fx[x]) + f.at(q + i1[x]) * fx[x];
                return (u * (1 - fy) + v * fy - c_off) / c_range;
            };
            for (int x = 0; x < r.w; x++)
            {
                float s = 0;
                int n = 0;
                for (int j = 0; j < r.q; j++)
                {
                    const int yy = r.y0 + y * r.q + j;
                    if (yy >= fmt.height)
                        break;
                    const int64_t base = (int64_t)yy * fmt.width + r.x0 + (int64_t)x * r.q;
                    const int m = std::min(r.q, fmt.width - (r.x0 + x * r.q));
                    for (int i = 0; i < m; i++)
                        s += f.at(base + i);
                    n += m;
                }
                const float Y = (s / n - y_off) / y_range, B = Y + 2 * (1 - kb) * chroma(cb, x), R = Y + 2 * (1 - kr) * chroma(cr, x);
                e[(size_t)x * 3] = R;
                e[(size_t)x * 3 + 1] = (Y - kr * R - kb * B) / kg;
                e[(size_t)x * 3 + 2] = B;
            }
            row_done(y, e.data());
        }
    });
}

inline void to_709(float* c)
{
    const float r = c[0], g = c[1], b = c[2];
    c[0] = 1.6605f * r - .5876f * g - .0728f * b;
    c[1] = -.1246f * r + 1.1329f * g - .0083f * b;
    c[2] = -.0182f * r - .1006f * g + 1.1187f * b;
}

}  // namespace

void Light::reduced(const uint8_t* frame, int step, int& w, int& h, Plane& rgb) const
{
    w = fmt.width / step;
    h = fmt.height / step;
    rgb.resize((size_t)w * h * 3);
    rgb_rows(frame, fmt, color, y_off, y_range, c_off, c_range, Region{0, 0, w, h, step}, [&](int y, const float* e) {
        float* o = rgb.data() + (size_t)y * w * 3;
        for (int i = 0; i < w * 3; i++)
            o[i] = eotf(e[i]);
        if (hlg)
            for (int x = 0; x < w; x++)
                display(o + x * 3);
    });
}

void Light::view(const Plane& rgb, double n, int w, int h, int pw, int ph, float* bgr) const
{
    const float inv = (float)(1 / std::max(n, 1e-6));
    std::fill(bgr, bgr + (size_t)pw * ph * 3, 0.f);
    for_rows(h, [&](int a, int b) {
        for (int y = a; y < b; y++)
            for (int x = 0; x < w; x++)
            {
                float c[3];
                std::memcpy(c, rgb.data() + ((size_t)y * w + x) * 3, sizeof c);
                if (wide)
                    to_709(c);
                for (int k = 0; k < 3; k++)
                    bgr[(size_t)(2 - k) * pw * ph + (size_t)y * pw + x] = (float)(int)(down(c[k] * inv) * 255);
            }
    });
}

bool Light::square(const uint8_t* frame, const Affine& a, double n, bool luma, Plane& out) const
{
    const double sc = std::hypot(a.m[0], a.m[1]);
    if (!(sc > 1e-3 && sc < 100))
        return false;
    const int q = sc >= .5 ? 1 : (sc >= .25 ? 2 : (sc >= .125 ? 4 : 8));
    const Affine inv = a.inverse();
    double lx = 1e9, ly = 1e9, hx = -1e9, hy = -1e9;
    for (int i = 0; i < 4; i++)
    {
        const double x = i & 1 ? SIDE - 1 : 0, y = i & 2 ? SIDE - 1 : 0;
        const double u = inv.m[0] * x + inv.m[1] * y + inv.m[2], v = inv.m[3] * x + inv.m[4] * y + inv.m[5];
        lx = std::min(lx, u);
        hx = std::max(hx, u);
        ly = std::min(ly, v);
        hy = std::max(hy, v);
    }
    const int margin = (int)(3 * std::max(.45 / sc, 1.)) + 4 * q, grid = q * 2;
    Region r;
    r.q = q;
    r.x0 = std::max((int)std::floor(lx) - margin, 0) / grid * grid;
    r.y0 = std::max((int)std::floor(ly) - margin, 0) / grid * grid;
    const int x1 = std::min((int)hx + margin + 2, fmt.width), y1 = std::min((int)hy + margin + 2, fmt.height);
    if (x1 - r.x0 < 16 * q || y1 - r.y0 < 16 * q)
        return false;
    r.w = (x1 - r.x0) / q;
    r.h = (y1 - r.y0) / q;
    const int planes = luma ? 1 : 3;
    const size_t area = (size_t)r.w * r.h;
    Plane v(area * planes);
    const float in = (float)(1 / std::max(n, 1e-6));
    rgb_rows(frame, fmt, color, y_off, y_range, c_off, c_range, r, [&](int y, const float* e) {
        for (int x = 0; x < r.w; x++)
        {
            float c[3] = {eotf(e[x * 3]), eotf(e[x * 3 + 1]), eotf(e[x * 3 + 2])};
            display(c);
            if (wide)
                to_709(c);
            for (float& k : c)
                k = down(k * in);
            const size_t i = (size_t)y * r.w + x;
            if (luma)
                v[i] = LR * c[0] + LG * c[1] + LB * c[2];
            else
                for (int k = 0; k < 3; k++)
                    v[area * k + i] = c[k];
        }
    });
    // antirepliement : flou restant après la moyenne par blocs
    const double want = .45 / sc, had = std::sqrt((q * q - 1) / 12.), rest = std::sqrt(std::max(want * want - had * had, 0.)) / q;
    if (sc < .8 && rest > .2)
    {
        Plane t(area);
        for (int k = 0; k < planes; k++)
        {
            blur(v.data() + area * k, r.w, r.h, rest, t.data());
            std::copy(t.begin(), t.end(), v.begin() + (std::ptrdiff_t)(area * k));
        }
    }
    out.resize((size_t)AREA * planes);
    for_rows(SIDE, [&](int a0, int a1) {
        std::vector<float> gx(SIDE), gy(SIDE);
        for (int y = a0; y < a1; y++)
        {
            for (int x = 0; x < SIDE; x++)
            {
                gx[x] = (float)((inv.m[0] * x + inv.m[1] * y + inv.m[2] - r.x0 + .5) / q - .5);
                gy[x] = (float)((inv.m[3] * x + inv.m[4] * y + inv.m[5] - r.y0 + .5) / q - .5);
            }
            for (int k = 0; k < planes; k++)
            {
                float* o = out.data() + (size_t)AREA * k + (size_t)y * SIDE;
                sample(v.data() + area * k, r.w, r.h, gx.data(), gy.data(), SIDE, true, o);
                for (int x = 0; x < SIDE; x++)
                    o[x] = std::clamp(o[x], 0.f, 1.f);
            }
        }
    });
    return true;
}

void temper(Plane& detail, const float* film, const Affine& a)
{
    Plane t((size_t)ZONE);
    const double sc = std::hypot(a.m[0], a.m[1]);
    if (sc > 1.05)
    {
        blur(detail.data(), ZONE_W, ZONE_H, .45 * std::sqrt(sc * sc - 1), t.data());
        detail.swap(t);
    }
    Plane glare((size_t)ZONE);
    for (int i = 0; i < ZONE; i++)
        glare[i] = film[i] > .95f ? 1.f : 0.f;
    blur(glare.data(), ZONE_W, ZONE_H, 8, t.data());
    for (int i = 0; i < ZONE; i++)
        detail[i] *= 1 - smooth((t[i] - .1f) / .25f);
}

Light::Patch Light::patch(const uint8_t* frame, const float* detail, const Affine& a, double n) const
{
    Patch out;
    const Affine inv = a.inverse();
    double lx = 1e9, ly = 1e9, hx = -1e9, hy = -1e9;
    for (int i = 0; i < 4; i++)  // emprise de l'ovale, bord doux compris
    {
        const double x = ZONE_X + (i & 1 ? ZONE_W : 0), y = ZONE_Y + (i & 2 ? ZONE_H : 0);
        const double u = inv.m[0] * x + inv.m[1] * y + inv.m[2], v = inv.m[3] * x + inv.m[4] * y + inv.m[5];
        lx = std::min(lx, u);
        hx = std::max(hx, u);
        ly = std::min(ly, v);
        hy = std::max(hy, v);
    }
    Region r;
    r.x0 = std::max((int)std::floor(lx) - 5, 0) / 2 * 2;
    r.y0 = std::max((int)std::floor(ly) - 5, 0) / 2 * 2;
    r.w = std::min((int)hx + 6, fmt.width) - r.x0;
    r.h = std::min((int)hy + 6, fmt.height) - r.y0;
    if (r.w < 4 || r.h < 4)
        return out;
    const size_t area = (size_t)r.w * r.h;
    out.x0 = r.x0;
    out.y0 = r.y0;
    out.w = r.w;
    out.h = r.h;
    out.delta.assign(area, 0.f);
    out.high.assign(area, 0.f);
    Plane top(area), &delta = out.delta;
    const float in = (float)(1 / std::max(n, 1e-6)), back = (float)n;
    const float kr = color.kr, kb = color.kb, kg = 1 - kr - kb;
    rgb_rows(frame, fmt, color, y_off, y_range, c_off, c_range, r, [&](int y, const float* e) {
        std::vector<float> gx(r.w), gy(r.w), l(r.w);
        for (int x = 0; x < r.w; x++)
        {
            const double u = r.x0 + x, v = r.y0 + y;
            gx[x] = (float)(a.m[0] * u + a.m[1] * v + a.m[2] - ZONE_X);
            gy[x] = (float)(a.m[3] * u + a.m[4] * v + a.m[5] - ZONE_Y);
        }
        sample(detail, ZONE_W, ZONE_H, gx.data(), gy.data(), r.w, false, l.data());
        for (int x = 0; x < r.w; x++)
        {
            const float* c = e + (size_t)x * 3;
            const size_t i = (size_t)y * r.w + x;
            top[i] = std::max(c[0], std::max(c[1], c[2]));
            if (std::abs(l[x]) <= 1e-5f)
                continue;
            float was[3] = {eotf(c[0]), eotf(c[1]), eotf(c[2])}, now[3];
            display(was);
            for (int k = 0; k < 3; k++)
            {
                const float b = std::clamp(down(was[k] * in), 0.f, .995f);
                now[k] = up(std::clamp(b + l[x], 0.f, .995f)) * back;
                was[k] = up(b) * back;
            }
            scene(was);
            scene(now);
            delta[i] = kr * (oetf(now[0]) - oetf(was[0])) + kg * (oetf(now[1]) - oetf(was[1])) + kb * (oetf(now[2]) - oetf(was[2]));
        }
    });
    // plus grand maximum R'G'B' du voisinage 9 × 9 : borne du pixel retouché
    Plane line(area);
    for_rows(r.h, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++)
            for (int x = 0; x < r.w; x++)
            {
                float m = 0;
                for (int i = std::max(x - 4, 0); i <= std::min(x + 4, r.w - 1); i++)
                    m = std::max(m, top[(size_t)y * r.w + i]);
                line[(size_t)y * r.w + x] = m;
            }
    });
    for_rows(r.h, [&](int y0, int y1) {
        for (int y = y0; y < y1; y++)
            for (int x = 0; x < r.w; x++)
            {
                float m = 0;
                for (int i = std::max(y - 4, 0); i <= std::min(y + 4, r.h - 1); i++)
                    m = std::max(m, line[(size_t)i * r.w + x]);
                const size_t p = ((size_t)(r.y0 + y) * fmt.width + r.x0 + x) * fmt.bytes_per_sample;
                const float y_in = fmt.bytes_per_sample == 2 ? (float)*(const uint16_t*)(frame + p) : (float)frame[p];
                out.high[(size_t)y * r.w + x] = y_in + std::max(m - top[(size_t)y * r.w + x], 0.f) * y_range;
            }
    });
    return out;
}

bool Light::apply(uint8_t* frame, const Patch& r, int step, bool dither, int64_t index) const
{
    const bool wide_codes = fmt.bytes_per_sample == 2;
    std::atomic<bool> changed{false};
    for_rows(r.h, [&](int y0, int y1) {
        bool any = false;
        for (int y = y0; y < y1; y++)
        {
            uint8_t* row = frame + ((size_t)(r.y0 + y) * fmt.width + r.x0) * fmt.bytes_per_sample;
            for (int x = 0; x < r.w; x++)
            {
                const size_t i = (size_t)y * r.w + x;
                if (r.delta[i] == 0.f)
                    continue;
                const float y_in = wide_codes ? (float)((uint16_t*)row)[x] : (float)row[x];
                const float high = std::floor(r.high[i] / step) * step;
                const float noise = !dither ? .5f : (hashed((uint32_t)index * 0x9e3779b9u ^ hashed((uint32_t)((r.y0 + y) * fmt.width + r.x0 + x))) >> 8) * (1.f / (1 << 24));
                float z = std::floor((y_in + r.delta[i] * y_range) / step + noise) * step;
                z = std::clamp(z, std::min(y_off, y_in), std::max(std::min(high, color.full_range ? code_max : y_off + y_range), y_in));
                any |= z != y_in;
                wide_codes ? put<uint16_t>(row, x, z) : put<uint8_t>(row, x, z);
            }
        }
        if (any)
            changed = true;
    });
    return changed;
}

void detail(const float* net, const float* film, float* out, double& softness)
{
    Plane en_net, en_film, low, haut;
    double f_net = 0, f_film = 0;
    Plane e((size_t)AREA);
    for (int i = 0; i < AREA; i++)
        e[i] = net[i] - film[i];
    for_tasks(6, [&](int t) {
        if (t == 0) en_net = energy(net);
        else if (t == 1) en_film = energy(film);
        else if (t == 2) f_net = fineness(net);
        else if (t == 3) f_film = fineness(film);
        else if (t == 4) low = blurred(e.data(), 13);
        else haut = blurred(film, 6);
    });
    softness = f_film > 1e-9 && std::isfinite(f_net) ? f_net / f_film : 0.0;
    // où ajouter : seulement si le réseau a plus de détail que le film
    Plane add((size_t)AREA), hh((size_t)AREA), ee((size_t)AREA), eh((size_t)AREA), g_hh, g_ee, g_eh;
    for (int i = 0; i < AREA; i++)
    {
        add[i] = smooth((en_net[i] / en_film[i] - 1.05f) / .35f);
        e[i] -= low[i];
        const float h = film[i] - haut[i];
        hh[i] = h * h;
        ee[i] = e[i] * e[i];
        eh[i] = e[i] * h;
    }
    for_tasks(4, [&](int t) {
        if (t == 0) add = blurred(add.data(), 3);
        else if (t == 1) g_hh = blurred(hh.data(), 2.5);
        else if (t == 2) g_ee = blurred(ee.data(), 2.5);
        else g_eh = blurred(eh.data(), 2.5);
    });
    // trait du film que le réseau efface : retrait atténué
    Plane keep((size_t)AREA);
    for (int i = 0; i < AREA; i++)
    {
        const float co = g_eh[i] / std::sqrt(g_ee[i] * g_hh[i] + 1e-12f);
        keep[i] = std::clamp((-co - .05f) / .45f, 0.f, 1.f) * std::clamp(std::sqrt(std::max(g_hh[i], 0.f)) / .010f, 0.f, 1.f);
    }
    keep = blurred(keep.data(), 2);
    const Plane& m = mask();
    for (int i = 0; i < AREA; i++)
    {
        const float v = e[i] * (1 - .9f * keep[i]) * add[i] * m[i];
        out[i] = std::isfinite(v) ? v : 0.f;
    }
}

namespace
{

Plane halved(const float* a, int w, int h)  // moyenne 2 × 2
{
    const int nw = w / 2, nh = h / 2;
    Plane r((size_t)nw * nh);
    for (int y = 0; y < nh; y++)
        for (int x = 0; x < nw; x++)
        {
            const float* p = a + ((size_t)y * w + x) * 2;
            r[(size_t)y * nw + x] = (p[0] + p[1] + p[w] + p[w + 1]) * .25f;
        }
    return r;
}

Plane enlarged(const Plane& a, int w, int h)  // déplacements : agrandissement bilinéaire × 2, valeurs doublées
{
    const int nw = w * 2;
    Plane r(a.size() * 4), line((size_t)w);
    for (int y = 0; y < h * 2; y++)
    {
        const float fy = std::clamp((y + .5f) / 2 - .5f, 0.f, h - 1.f);
        const int y0 = (int)fy, y1 = std::min(y0 + 1, h - 1);
        const float v = fy - y0;
        for (int x = 0; x < w; x++)
            line[x] = 2 * (a[(size_t)y0 * w + x] * (1 - v) + a[(size_t)y1 * w + x] * v);
        float* o = r.data() + (size_t)y * nw;
        o[0] = line[0];
        for (int x = 0; x + 1 < w; x++)
        {
            o[2 * x + 1] = line[x] * .75f + line[x + 1] * .25f;
            o[2 * x + 2] = line[x] * .25f + line[x + 1] * .75f;
        }
        o[nw - 1] = line[w - 1];
    }
    return r;
}

}  // namespace

void Pyramid::build(const float* zone)
{
    level[0] = halved(zone, ZONE_W, ZONE_H);
    for (int l = 1; l < 4; l++)
        level[l] = halved(level[l - 1].data(), ZONE_W >> l, ZONE_H >> l);
}

void motion(const Pyramid& a, const Pyramid& b, Plane& fx, Plane& fy)
{
    fx.assign((size_t)(ZONE_W >> 4) * (ZONE_H >> 4), 0.f);
    fy = fx;
    for (int l = 3; l >= 0; l--)
    {
        const int w = ZONE_W >> (l + 1), h = ZONE_H >> (l + 1);
        const size_t area = (size_t)w * h;
        if (l < 3)
        {
            fx = enlarged(fx, w / 2, h / 2);
            fy = enlarged(fy, w / 2, h / 2);
        }
        const Plane &A = a.level[l], &B = b.level[l];
        Plane gx(area), gy(area), bw(area), mid(area), xx(area), yy(area), xy(area), xt(area), yt(area), t(area);
        for (int it = 0; it < 3; it++)
        {
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    const size_t i = (size_t)y * w + x;
                    gx[i] = x + fx[i];
                    gy[i] = y + fy[i];
                }
            sample(B.data(), w, h, gx.data(), gy.data(), (int)area, true, bw.data());
            for (size_t i = 0; i < area; i++)
                mid[i] = (bw[i] + A[i]) * .5f;
            for (int y = 0; y < h; y++)
            {
                const size_t row = (size_t)y * w;
                const float *up = &mid[y > 0 && y < h - 1 ? row - w : row], *down = &mid[y > 0 && y < h - 1 ? row + w : row];
                for (int x = 0; x < w; x++)
                {
                    const size_t i = row + x;
                    const float ix = x > 0 && x < w - 1 ? (mid[i + 1] - mid[i - 1]) * .5f : 0.f, iy = (down[x] - up[x]) * .5f, d = bw[i] - A[i];
                    xx[i] = ix * ix;
                    yy[i] = iy * iy;
                    xy[i] = ix * iy;
                    xt[i] = ix * d;
                    yt[i] = iy * d;
                }
            }
            for (Plane* p : {&xx, &yy, &xy, &xt, &yt})
            {
                blur(p->data(), w, h, 3, t.data());
                p->swap(t);
            }
            for (size_t i = 0; i < area; i++)
            {
                const float p = xx[i] + 1e-5f, q = yy[i] + 1e-5f, c = xy[i], d = p * q - c * c;
                fx[i] += std::clamp((-q * xt[i] + c * yt[i]) / d, -1.f, 1.f);
                fy[i] += std::clamp((c * xt[i] - p * yt[i]) / d, -1.f, 1.f);
            }
        }
        for (Plane* p : {&fx, &fy})
        {
            blur(p->data(), w, h, 1.5, t.data());
            p->swap(t);
        }
    }
}

Plane spread(const Plane& half) { return enlarged(half, ZONE_W / 2, ZONE_H / 2); }

void hold(Plane& e, const float* film)
{
    Plane b((size_t)ZONE), xx((size_t)ZONE), yy(b), xy(b), xe(b), ye(b), gx(b), gy(b);
    blur(film, ZONE_W, ZONE_H, 1, b.data());
    for (int y = 0; y < ZONE_H; y++)
        for (int x = 0; x < ZONE_W; x++)
        {
            const size_t i = (size_t)y * ZONE_W + x;
            const float u = x > 0 && x < ZONE_W - 1 ? (b[i + 1] - b[i - 1]) * .5f : 0.f, v = y > 0 && y < ZONE_H - 1 ? (b[i + ZONE_W] - b[i - ZONE_W]) * .5f : 0.f;
            gx[i] = u, gy[i] = v, xx[i] = u * u, yy[i] = v * v, xy[i] = u * v, xe[i] = u * e[i], ye[i] = v * e[i];
        }
    for_tasks(5, [&](int k) {
        Plane& p = *std::array<Plane*, 5>{&xx, &yy, &xy, &xe, &ye}[k];
        Plane q((size_t)ZONE);
        blur(p.data(), ZONE_W, ZONE_H, 6, q.data());
        p.swap(q);
    });
    for (int i = 0; i < ZONE; i++)
    {
        const float p = xx[i] + 2e-6f, q = yy[i] + 2e-6f, c = xy[i], d = p * q - c * c;
        e[i] -= ((q * xe[i] - c * ye[i]) * gx[i] + (p * ye[i] - c * xe[i]) * gy[i]) / d;
    }
}

double fitting(const float* net, const float* film)
{
    const auto edges = [](const float* v, bool inside) {  // finesse des contours les plus francs
        const Plane a = blurred(v, .8), b = blurred(v, 1.8), c = blurred(v, 2.5), d = blurred(v, 6);
        Plane g((size_t)AREA);
        for (int i = 0; i < AREA; i++)
            g[i] = (c[i] - d[i]) * (c[i] - d[i]);
        const Plane h = blurred(g.data(), 4);
        std::vector<float> z;
        std::vector<int> at;
        for (int y = 0; y < SIDE; y++)
            for (int x = 0; x < SIDE; x++)
            {
                const double u = (x - 256) / 130.5, w = (y - 278) / 160.5, r = u * u + w * w;
                if (inside ? r < .8 : r > 1.15)
                    at.push_back(y * SIDE + x), z.push_back(h[(size_t)y * SIDE + x]);
            }
        std::nth_element(z.begin(), z.begin() + z.size() * 4 / 5, z.end());
        const float least = z[z.size() * 4 / 5];
        double f = 0, l = 0;
        for (int i : at)
            if (h[i] >= least)
                f += (double)(a[i] - b[i]) * (a[i] - b[i]), l += g[i];
        return std::sqrt(f / (l + 1e-9));
    };
    double q[3];
    for_tasks(3, [&](int k) { q[k] = edges(k ? film : net, k != 2); });
    const double most = std::max(1.12, 1.15 * q[2] / std::max(q[1], 1e-6)), gain = .38 * (q[0] / std::max(q[1], 1e-6) - 1);
    return gain > 0 ? std::min(1., (most - 1) / gain) : 1.;
}

}  // namespace face
