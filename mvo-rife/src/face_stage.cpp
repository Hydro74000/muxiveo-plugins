// Visages reconstruits : suivi, dosage et pose en flux (voir face_stage.h).
#include "face_stage.h"

#include <algorithm>
#include <cmath>

#include "restore_auto.h"

using namespace face;

namespace
{

constexpr int LOOK = 15;         // images attendues après celle à rendre : fusion 3, dose 4 + 6, repères 2
constexpr int FUSE = 3, MEDIAN = 6, MEAN = 4, SETTLE = 2;
constexpr int BIRTH = 5;         // un visage vu moins de quatre fois sur ses cinq premières images est ignoré
constexpr int GAP = 3;           // revu au plus tard trois images après : même visage
constexpr int MAX_FACES = 8;
constexpr int IDLE = 24;         // images sans visage avant de rendre la mémoire de travail
constexpr double SCALE = .83;    // mesure du flou du réseau allégé, face à celle de l'original
constexpr double SHARP = 1.3;    // flou à partir duquel un visage est retouché
constexpr double FINE = .36, FINEST = .33, MORE = .7;  // visage bien plus grand que l'entrée du réseau : flou de plus exigé
constexpr double WIDE = 3.3, WIDEST = 4.6;  // même flou, en pixels d'une image HD (de l'image si elle est plus petite)
constexpr int SPARSE = 3;        // visage nettement assez net depuis 13 images : mesuré une image sur trois

double median(std::vector<double> v)
{
    const size_t n = v.size();
    if (!n)
        return 0;
    std::sort(v.begin(), v.end());
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

double centre(const Points& p, int axis)
{
    double s = 0;
    for (int i = axis; i < 10; i += 2)
        s += p[i] / 5;
    return s;
}

Plane unpack(const std::vector<uint16_t>& v)
{
    Plane r(v.size());
    for (size_t i = 0; i < v.size(); i++)
        r[i] = v[i] * (1.f / 65535);
    return r;
}

}  // namespace

bool FaceStage::init(ncnn::VulkanDevice* device, bool half, const std::filesystem::path& folder, const FrameFormat& format,
                     const ColorParams& color, const std::string& transfer, int codes, bool dithered, const Restorer::Accelerator& trt, Sink out,
                     std::string& error)
{
    dev = device;
    fp16 = half;
    dir = folder;
    fmt = format;
    step = codes;
    dither = dithered;
    accelerator = trt;
    sink = std::move(out);
    reduce = std::max(1, (int)std::lround(fmt.width / 960.));
    light.init(fmt, color, transfer);
    if (!Restorer::present(dir))
    {
        error = "réseaux des visages absents : " + dir.u8string();
        return false;
    }
    return detector.load(dir, error) && judge.load(dir, error);
}

const FaceStage::Frame* FaceStage::held(int64_t k) const
{
    return window.empty() || k < window.front().k || k > window.back().k ? nullptr : &window[(size_t)(k - window.front().k)].frame;
}

void FaceStage::close()
{
    if (sight.valid())
        sight.wait();
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    changed.notify_all();
    if (worker.joinable())
        worker.join();
}

void FaceStage::end_all(bool at_cut)
{
    for (Track& t : tracks)
        if (!t.ended)
        {
            t.ended = true;
            t.to_cut = at_cut && t.last == now;
        }
}

// Suivi de la dernière image reçue, dès que sa recherche est terminée.
void FaceStage::settle()
{
    if (now == received)
        return;
    now = received;
    if (sight.valid())
    {
        Sight s;
        try
        {
            s = sight.get();
        }
        catch (const std::exception& e)
        {
            abandon(std::string("recherche des visages : ") + e.what());
        }
        if (failed.empty())
            follow(s);
    }
}

bool FaceStage::push(Frame&& frame)
{
    settle();
    received++;
    if (frame.cut)
    {
        end_all(true);
        shot = received;
    }
    if (failed.empty())
    {
        // exposition de recherche : celle des visages suivis, sinon celle de l'image
        std::vector<double> known;
        for (const Track& t : tracks)
            if (!t.ended)
                known.push_back(t.exposure);
        try
        {
            sight = std::async(std::launch::async, [this, source = frame.source, n = median(std::move(known))] { return look(source, n); });
        }
        catch (const std::exception& e)
        {
            abandon(std::string("recherche des visages : ") + e.what());
        }
    }
    window.push_back(Held{std::move(frame), received});
    return advance();
}

bool FaceStage::finish()
{
    settle();
    end_all(true);
    return advance();
}

FaceStage::Sight FaceStage::look(std::shared_ptr<std::vector<uint8_t>> source, double n) const
{
    int w = 0, h = 0;
    Plane linear;
    light.reduced(source->data(), reduce, w, h, linear);
    const auto grey = [&](size_t i) { return (linear[i * 3] + linear[i * 3 + 1] + linear[i * 3 + 2]) / 3; };
    const auto level = [&](const Found& b) {  // luminance du visage ramenée à un niveau moyen
        const double cx = centre(b.points, 0), cy = centre(b.points, 1), r = b.width * .3;
        std::vector<double> v;
        const int stride = std::max(1, (int)(r / 24));
        for (int y = std::max(0, (int)(cy - r)); y < std::min(h, (int)(cy + r)); y += stride)
            for (int x = std::max(0, (int)(cx - r)); x < std::min(w, (int)(cx + r)); x += stride)
                v.push_back(grey((size_t)y * w + x));
        return std::max(median(std::move(v)) / .2, 1e-3);
    };
    const bool known = n > 0;
    if (!known)
    {
        double s = 0;
        const size_t area = (size_t)w * h;
        for (size_t i = 0; i < area; i += 7)
            s += std::log(grey(i) + .01);
        n = std::exp(s / std::max<size_t>((area + 6) / 7, 1)) * 8;
    }
    const int pw = (w + 31) / 32 * 32, ph = (h + 31) / 32 * 32;
    std::vector<float> view((size_t)pw * ph * 3);
    constexpr float least = 30.f;  // visage plus étroit : trop peu de matière
    light.view(linear, n, w, h, pw, ph, view.data());
    Sight s;
    s.faces = detector.run(view.data(), pw, ph, least);
    if (!known && !s.faces.empty())  // seconde recherche, à l'exposition des visages
    {
        std::vector<double> l;
        for (const Found& b : s.faces)
            l.push_back(level(b));
        light.view(linear, median(l), w, h, pw, ph, view.data());
        std::vector<Found> again = detector.run(view.data(), pw, ph, least);
        if (!again.empty())
            s.faces = std::move(again);
    }
    if (s.faces.size() > (size_t)MAX_FACES)
        s.faces.resize(MAX_FACES);
    for (const Found& b : s.faces)
        s.levels.push_back(level(b));
    return s;
}

void FaceStage::follow(const Sight& sight_of)
{
    std::vector<Track*> free;
    for (Track& t : tracks)
        if (!t.ended)
            free.push_back(&t);
    std::vector<Track> born;
    for (size_t f = 0; f < sight_of.faces.size(); f++)
    {
        const Found& b = sight_of.faces[f];
        const double level = sight_of.levels[f];
        Points p = b.points;
        for (double& v : p)
            v = (v + .5) * reduce - .5;
        const float width = b.width * reduce;
        Track* best = nullptr;
        double nearest = 1e18;
        for (Track* t : free)
        {
            const double d = std::hypot(centre(p, 0) - centre(t->list.back().points, 0), centre(p, 1) - centre(t->list.back().points, 1));
            if (d < nearest)
            {
                nearest = d;
                best = t;
            }
        }
        Seen s;
        s.k = now;
        s.seen = true;
        s.points = p;
        if (best && nearest < width * .4 && width / best->width > .7f && width / best->width < 1.43f)
        {
            free.erase(std::find(free.begin(), free.end(), best));
            const int64_t from = best->list.back().k;
            const Points before = best->list.back().points;
            for (int64_t q = from + 1; q < now; q++)  // images où il n'est pas vu : repères interpolés
            {
                const double u = (double)(q - from) / (now - from);
                Seen hole;
                hole.k = q;
                for (int i = 0; i < 10; i++)
                    hole.points[i] = before[i] * (1 - u) + p[i] * u;
                best->list.push_back(std::move(hole));
            }
            best->list.push_back(std::move(s));
            best->last = now;
            best->width = width;
            if (now < best->first + BIRTH)
                best->levels.push_back(level);
        }
        else
        {
            Track t;
            t.first = t.last = now;
            t.width = width;
            t.levels.push_back(level);
            t.exposure = t.levels.front();
            t.from_cut = now == shot;
            t.list.push_back(std::move(s));
            born.push_back(std::move(t));
        }
    }
    for (Track& t : tracks)
        if (!t.ended && now - t.last >= GAP)
            t.ended = true;
    for (Track& t : born)
        tracks.push_back(std::move(t));
}

void FaceStage::abandon(const std::string& why)
{
    failed = why.empty() ? "erreur inconnue" : why;
    tracks.clear();
}

// Chaque image au début d'un suivi, puis une sur six ; la majorité des cinq derniers avis l'emporte. Les carrés d'un suivi
// arrivent dans l'ordre : même décision quelle que soit la vitesse de la machine.
bool FaceStage::drawn(const Work& work) const
{
    Kind& kind = *work.kind;
    if (kind.images++ < 5 || kind.images % 6 == 0)
    {
        kind.votes.push_back(judge.drawn(work.rgb.data()));
        if (kind.votes.size() > 5)
            kind.votes.pop_front();
    }
    return 2 * std::count(kind.votes.begin(), kind.votes.end(), true) > (std::ptrdiff_t)kind.votes.size();
}

// Fil du réseau : un carré à la fois.
void FaceStage::network()
{
    Restorer net;
    std::unique_lock<std::mutex> lock(mutex);
    for (;;)
    {
        changed.wait(lock, [&] { return stopping || release_memory || !queue.empty(); });
        if (stopping)
            return;
        if (queue.empty())
        {
            release_memory = false;
            net.trim();
            continue;
        }
        const std::shared_ptr<Work> job = queue.front();
        lock.unlock();
        std::string why;
        Plane out, add;
        bool left = false;
        try
        {
            if (drawn(*job))
                left = job->drawn = true;
            else if ((net.loaded() || net.load(dev, dir, fp16, accelerator, why)) && net.run(job->rgb.data(), out, why))
            {
                add.resize((size_t)AREA);
                detail(out.data(), job->film.data(), add.data(), job->softness);
                job->detail.resize((size_t)ZONE);
                for (int y = 0; y < ZONE_H; y++)
                    for (int x = 0; x < ZONE_W; x++)
                    {
                        const float v = std::clamp(add[(size_t)(y + ZONE_Y) * SIDE + x + ZONE_X], -1.f, 1.f) * 32767;
                        job->detail[(size_t)y * ZONE_W + x] = (int16_t)(v < 0 ? v - .5f : v + .5f);
                    }
            }
        }
        catch (const std::exception& e)
        {
            why = e.what();
        }
        Plane().swap(job->rgb);
        Plane().swap(job->film);
        lock.lock();
        queue.pop_front();
        job->done = true;
        total.networks += !left;
        total.drawn += left;
        if (net.loaded())
            total.backend = net.backend();
        if (!why.empty())
        {
            trouble = why;
            queue.clear();
        }
        changed.notify_all();
        if (!trouble.empty())
            return;
    }
}

// Attend les carrés des images jusqu'à `until` ; rend la cause d'un échec du réseau, vide sinon.
std::string FaceStage::wait_for(int64_t until)
{
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [&] {
        if (!trouble.empty())
            return true;
        for (const Track& t : tracks)
            for (const Seen& s : t.list)
                if (s.k <= until && s.work && !s.work->done)
                    return false;
        return true;
    });
    return trouble;
}

// Visage net depuis assez longtemps pour n'être plus mesuré à chaque image. Ne lit que des mesures anciennes, attendues :
// même décision quelle que soit la vitesse de la machine.
bool FaceStage::sharp(const Track& t, int64_t k)
{
    constexpr int BEHIND = 8, SPAN = 2 * MEDIAN + 1;
    if (k - BEHIND - SPAN < t.first)
        return false;
    wait_for(k - BEHIND);
    int known = 0;
    for (int64_t i = k - BEHIND - SPAN + 1; i <= k - BEHIND; i++)
        if (const Seen* s = t.at(i); s && s->work)
        {
            if (s->work->softness > .9 * SHARP * SCALE)
                return false;
            known++;
        }
    return known >= SPAN / SPARSE;
}

// Repères stabilisés et carrés du visage dans une image ; le réseau suit dans son fil.
void FaceStage::extract(Track& t, Seen& s)
{
    int r = SETTLE;
    while (r > 0 && (!t.at(s.k - r) || !t.at(s.k + r)))
        r--;
    Points p{};
    for (int64_t k = s.k - r; k <= s.k + r; k++)
        for (int i = 0; i < 10; i++)
            p[i] += t.at(k)->points[i] / (2 * r + 1);
    double residual = 0;
    s.to_square = align(p, residual);
    if (s.seen)  // profil bref, effacé par la moyenne des repères
    {
        double alone = 0;
        align(s.points, alone);
        residual = std::max(residual, alone - 2);
    }
    s.fit = std::clamp((16 - residual) / 6, 0., 1.);
    s.ready = true;
    const Frame* f = held(s.k);
    auto work = std::make_shared<Work>();
    if (!f || !light.square(f->data, s.to_square, t.exposure, true, work->film))
        return;
    s.film.resize((size_t)ZONE);
    for (int y = 0; y < ZONE_H; y++)
        for (int x = 0; x < ZONE_W; x++)
            s.film[(size_t)y * ZONE_W + x] = (uint16_t)(work->film[(size_t)(y + ZONE_Y) * SIDE + x + ZONE_X] * 65535 + .5f);
    if (!s.seen || !f->source || ((s.k - t.first) % SPARSE && sharp(t, s.k)) || !light.square(f->source->data(), s.to_square, t.exposure, false, work->rgb))
        return;
    try
    {
        if (!worker.joinable())
            worker = std::thread([this] { network(); });
    }
    catch (const std::exception& e)
    {
        std::lock_guard<std::mutex> lock(mutex);
        trouble = e.what();
    }
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [&] { return !trouble.empty() || queue.size() < QUEUED; });
    if (!trouble.empty())
        return;
    work->kind = t.kind;
    s.work = work;
    queue.push_back(std::move(work));
    trimmed = false;
    changed.notify_all();
}

// Dose du visage dans l'image k : flou médian du voisinage, moyenne glissante ; montée et descente douces quand il entre ou
// sort en cours de plan.
double FaceStage::strength(const Track& t, int64_t k) const
{
    const int64_t a = t.list.front().k, b = t.last;
    if (k < t.first || k > b)
        return 0;
    double sum = 0;
    for (int64_t j = k - MEAN; j <= k + MEAN; j++)
    {
        const int64_t c = std::clamp(j, std::max(a, t.first), b);
        std::vector<double> v;
        for (int64_t i = std::max(a, c - MEDIAN); i <= std::min(b, c + MEDIAN); i++)
            if (const Seen* s = t.at(i); s && s->work)
                v.push_back(s->work->softness);
        const double soft = median(std::move(v)) / SCALE;
        const Affine& a = t.at(c)->to_square;
        const double scale = std::hypot(a.m[0], a.m[1]);
        // très gros plan : l'image porte des détails que le réseau ne voit pas, il faut un flou franc pour y toucher
        const double sharp = SHARP + MORE * std::clamp((FINE - scale) / (FINE - FINEST), 0., 1.);
        const double x = std::clamp((soft - sharp) / .5, 0., 1.);
        // flou très large dans l'image (très gros plan bougé ou hors mise au point) : voulu par le film, laissé
        const double wide = soft / std::max(scale * std::max(fmt.width, 1920) / 1920, 1e-3);
        const double u = std::clamp((WIDEST - wide) / (WIDEST - WIDE), 0., 1.);
        sum += x * x * (3 - 2 * x) * u * u * (3 - 2 * u);
    }
    double ramp = 1;
    if (!t.from_cut)
        ramp = std::min(ramp, (double)(k - t.first + 1) / (MEAN + 1));
    if (t.ended && !t.to_cut)
        ramp = std::min(ramp, (double)(b - k + 1) / (MEAN + 1));
    return sum / (2 * MEAN + 1) * ramp;
}

// Part laissée par l'angle du visage dans l'image k : jamais plus que celle de cette image (profil ou visage dessiné : rien),
// sans à-coup.
double FaceStage::frontal(const Track& t, int64_t k) const
{
    const int64_t a = std::max(t.list.front().k, t.first), b = t.last;
    double sum = 0;
    for (int64_t j = k - MEAN; j <= k + MEAN; j++)
    {
        const int64_t c = std::clamp(j, a, b);
        double least = 1;
        for (int64_t i = std::max(a, c - MEAN); i <= std::min(b, c + MEAN); i++)
            if (const Seen* s = t.at(i))
                least = std::min(least, s->work && s->work->drawn ? 0. : s->fit);
        sum += least;
    }
    return sum / (2 * MEAN + 1);
}

bool FaceStage::compose(Track& t, const Frame& f, int64_t k, face::Light::Patch& patch)
{
    Seen* self = const_cast<Seen*>(t.at(k));
    if (!self || self->film.empty())
        return false;
    const double part = frontal(t, k);
    std::vector<Seen*> from;
    std::vector<double> dose;
    double most = 0;
    for (int64_t j = k - FUSE; j <= k + FUSE; j++)
        if (Seen* s = const_cast<Seen*>(t.at(j)); s && s->work && !s->work->detail.empty() && !s->film.empty())
        {
            from.push_back(s);
            dose.push_back(strength(t, j) * part);
            most = std::max(most, dose.back());
        }
    if (most < .004)
        return false;
    const Plane mine = unpack(self->film);
    const auto pyramid = [&](Seen& s) {
        if (!s.pyramid)
        {
            s.pyramid = std::make_shared<Pyramid>();
            s.pyramid->build(&s == self ? mine.data() : unpack(s.film).data());
        }
    };
    pyramid(*self);
    std::vector<Plane> sums(from.size()), weights(from.size());
    restore_auto::detail::for_tasks((int)from.size(), [&](int i) {
        Seen& s = *from[i];
        const float q = (float)(dose[i] / 32767);
        const std::vector<int16_t>& detail = s.work->detail;
        Plane& out = sums[i];
        out.resize((size_t)ZONE);
        if (&s == self)
        {
            for (int p = 0; p < ZONE; p++)
                out[p] = detail[p] * q;
            weights[i].assign((size_t)ZONE, 1.f);
            return;
        }
        pyramid(s);
        Plane gx, gy, seen((size_t)ZONE), d((size_t)ZONE), &w = weights[i];
        motion(*self->pyramid, *s.pyramid, gx, gy);
        for (int y = 0; y < ZONE_H; y++)
            for (int x = 0; x < ZONE_W; x++)
            {
                gx[(size_t)y * ZONE_W + x] += x;
                gy[(size_t)y * ZONE_W + x] += y;
            }
        const Plane theirs = unpack(s.film);
        for (int p = 0; p < ZONE; p++)
            d[p] = detail[p] * q;
        sample(theirs.data(), ZONE_W, ZONE_H, gx.data(), gy.data(), ZONE, true, seen.data());
        sample(d.data(), ZONE_W, ZONE_H, gx.data(), gy.data(), ZONE, true, out.data());
        for (int p = 0; p < ZONE; p++)
            seen[p] = (seen[p] - mine[p]) * (seen[p] - mine[p]);
        w.resize((size_t)ZONE);
        blur(seen.data(), ZONE_W, ZONE_H, 4, w.data());  // image voisine qui ne correspond pas : ignorée
        for (int p = 0; p < ZONE; p++)
        {
            w[p] = std::exp(-w[p] / .0006f);
            out[p] *= w[p];
        }
    });
    Plane e((size_t)ZONE, 0.f), n((size_t)ZONE, 0.f);
    for (size_t i = 0; i < from.size(); i++)
        for (int p = 0; p < ZONE; p++)
        {
            e[p] += sums[i][p];
            n[p] += weights[i][p];
        }
    for (int p = 0; p < ZONE; p++)
        e[p] /= std::max(n[p], 1.f);
    temper(e, mine.data(), self->to_square);
    patch = light.patch(f.data, e.data(), self->to_square, t.exposure);
    return patch.w > 0;
}

bool FaceStage::advance()
{
    for (Track& t : tracks)
        if (t.state == Track::Candidate && (t.ended || now >= t.first + BIRTH - 1))
        {
            int seen = 0;
            for (const Seen& s : t.list)
                seen += s.seen && s.k < t.first + BIRTH;
            t.state = seen >= BIRTH - 1 ? Track::Accepted : Track::Rejected;
            t.exposure = median(t.levels);
            if (t.state == Track::Accepted)
                total.tracks++;
        }
    // refusé : oublié ; s'il est mieux vu ensuite, un nouveau suivi commence
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(), [](const Track& t) { return t.state == Track::Rejected; }), tracks.end());
    std::string why;
    for (Track& t : tracks)
    {
        if (t.state != Track::Accepted)
            continue;
        try
        {
            for (Seen& s : t.list)
                if (!s.ready && (t.ended || s.k + SETTLE <= now))
                    extract(t, s);
        }
        catch (const std::exception& e)
        {
            why = e.what();
        }
        last_face = now;
    }
    if (!why.empty())
        abandon(why);
    // sources rendues dès que plus aucun visage n'en a besoin
    size_t bytes = 0;
    for (Held& h : window)
    {
        const bool needed = std::any_of(tracks.begin(), tracks.end(), [&](const Track& t) {
            const Seen* s = t.at(h.k);
            return s && s->seen && !s->ready;
        });
        if (!needed && h.k <= now)  // la recherche en cours garde la sienne
            h.frame.source.reset();
        bytes += fmt.padded_frame_bytes() * (h.frame.source ? 2 : 1);
    }
    for (const Track& t : tracks)
        for (const Seen& s : t.list)
            bytes += (s.film.empty() ? 0 : (size_t)ZONE * 4) + (s.pyramid ? (size_t)ZONE * 4 / 3 : 0);
    total.held_bytes = std::max(total.held_bytes, bytes);
    while (!window.empty())
    {
        Held& h = window.front();
        if (h.k > now)
            break;
        const bool wait = std::any_of(tracks.begin(), tracks.end(), [&](const Track& t) {
            if (h.k < t.first || (t.ended && h.k > t.last))
                return false;
            return t.state == Track::Candidate || (!t.ended && now < h.k + LOOK);
        });
        if (wait)
            break;
        if (failed.empty())
            if (why = wait_for(h.k + FUSE + MEAN + MEDIAN); !why.empty())
                abandon(why);
        std::vector<face::Light::Patch> patches;
        try
        {
            for (Track& t : tracks)
                if (face::Light::Patch p; t.state == Track::Accepted && compose(t, h.frame, h.k, p))
                    patches.push_back(std::move(p));
        }
        catch (const std::exception& e)  // rien n'est encore écrit dans l'image
        {
            patches.clear();
            abandon(e.what());
        }
        bool changed_frame = false;
        for (const face::Light::Patch& p : patches)
            changed_frame |= light.apply(h.frame.data, p, step, dither, h.k);
        total.frames += changed_frame;
        Frame out = std::move(h.frame);
        const int64_t k = h.k;
        window.pop_front();
        // suivis : mesures gardées pour les doses à venir, images seulement pour la fusion
        for (Track& t : tracks)
        {
            for (Seen& s : t.list)
                if (s.k <= k - FUSE)
                {
                    if (s.work)
                        std::vector<int16_t>().swap(s.work->detail);
                    std::vector<uint16_t>().swap(s.film);
                    s.pyramid.reset();
                }
            while (t.list.size() > 1 && t.list.front().k < k - FUSE - MEAN - 3 * MEDIAN)
                t.list.pop_front();
        }
        tracks.erase(std::remove_if(tracks.begin(), tracks.end(), [&](const Track& t) { return t.ended && t.last <= k; }), tracks.end());
        if (!sink(std::move(out)))
            return false;
    }
    if (!trimmed && now - last_face >= IDLE)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            release_memory = true;
        }
        changed.notify_all();
        trimmed = true;
    }
    return true;
}
