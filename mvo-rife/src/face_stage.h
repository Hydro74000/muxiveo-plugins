// Visages reconstruits (--faces) : étage en flux entre le débruitage et l'interpolation. Chaque visage est suivi dans son
// plan ; le réseau rend le détail qu'il n'a plus, dosé selon le flou mesuré, stabilisé sur ses voisines, puis posé dans la
// luma. Une image sans visage retouché ressort identique à l'octet. Retard : 15 images au plus derrière la dernière reçue.
// Échec du réseau : visages abandonnés, images livrées telles quelles.
//
// Trois fils se recouvrent : détection de la dernière image, réseau et détail des carrés déjà extraits (GPU), suivi,
// fusion et pose (fil appelant).
#pragma once
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "face_math.h"
#include "face_net.h"

class FaceStage
{
public:
    struct Frame
    {
        std::shared_ptr<std::vector<uint8_t>> source;  // image du film, avant débruitage
        std::shared_ptr<void> owner;                   // image débruitée : retouchée sur place
        uint8_t* data = nullptr;
        bool cut = false, marked = false;
    };
    ~FaceStage() { close(); }
    void close();  // fil du réseau arrêté : `stats` définitif
    // sink : image rendue, dans l'ordre ; faux = plus personne n'écoute.
    using Sink = std::function<bool(Frame&&)>;

    bool init(ncnn::VulkanDevice* dev, bool fp16, const std::filesystem::path& dir, const FrameFormat& fmt, const ColorParams& color,
              const std::string& transfer, int step, bool dither, const face::Restorer::Accelerator& trt, Sink sink, std::string& error);
    bool push(Frame&& frame);
    bool finish();

    // Journal.
    struct Stats
    {
        int64_t tracks = 0, frames = 0, networks = 0, drawn = 0;  // drawn : carrés reconnus comme dessinés
        size_t held_bytes = 0;  // au plus
        std::string backend;
    };
    const Stats& stats() const { return total; }  // après close
    const std::string& failure() const { return failed; }  // non vide : visages abandonnés en cours de film

private:
    struct Kind  // visage filmé ou dessiné : avis des dernières images jugées (fil du réseau seul)
    {
        int64_t images = 0;
        std::deque<bool> votes;
    };
    struct Work  // carré confié au fil du réseau
    {
        face::Plane rgb, film;        // source et luma débruitée ; rendus après le calcul
        std::shared_ptr<Kind> kind;   // celui de son suivi
        std::vector<int16_t> detail;  // à ajouter dans la zone de l'ovale
        double softness = 0;          // flou mesuré
        double fitting = 1;           // part du détail qui ne jure pas avec les cheveux et le cou
        bool drawn = false;           // visage dessiné : laissé tel quel
        bool done = false;            // sous `mutex`
    };
    struct Seen  // un visage dans une image
    {
        int64_t k = 0;
        bool seen = false, ready = false;  // ready : carré extrait
        face::Points points{};
        double fit = 0;
        face::Affine to_square;
        std::shared_ptr<Work> work;  // vide : visage non vu
        std::vector<uint16_t> film;  // luma débruitée de la zone
        std::shared_ptr<face::Pyramid> pyramid;
        face::Plane after[2], before[2];  // mouvement vers l'image suivante, vers la précédente
    };
    struct Sight  // recherche des visages dans une image
    {
        std::vector<face::Found> faces;
        std::vector<double> levels;
    };
    struct Track
    {
        enum State { Candidate, Accepted, Rejected } state = Candidate;
        std::deque<Seen> list;  // images consécutives
        int64_t first = 0;      // première image du suivi
        int64_t last = 0;       // dernière où il est vu
        float width = 0.f;
        std::vector<double> levels;
        double exposure = 0;
        std::shared_ptr<Kind> kind = std::make_shared<Kind>();
        double dose = -1;  // niveau posé, tenu sur le plan ; négatif : pas encore décidé
        bool on = false, known = false, moving = false;  // visage traité ; déjà traité dans le plan ; niveau en train de changer
        bool from_cut = false, to_cut = false, ended = false;
        const Seen* at(int64_t k) const { return list.empty() || k < list.front().k || k > list.back().k ? nullptr : &list[(size_t)(k - list.front().k)]; }
    };
    struct Held
    {
        Frame frame;
        int64_t k = 0;
    };

    Sight look(std::shared_ptr<std::vector<uint8_t>> source, double exposure) const;
    void follow(const Sight& sight);
    void settle();
    void end_all(bool at_cut);
    bool advance();
    void extract(Track& t, Seen& s);
    bool sharp(const Track& t, int64_t k);
    void network();
    bool drawn(const Work& work) const;
    std::string wait_for(int64_t until);
    void abandon(const std::string& why);
    double strength(const Track& t, int64_t k) const;
    double frontal(const Track& t, int64_t k) const;
    bool compose(Track& t, const Frame& f, int64_t k, face::Light::Patch& out);
    const Frame* held(int64_t k) const;
    static constexpr size_t QUEUED = 3;  // carrés en attente du réseau au plus

    face::Detector detector;
    face::Judge judge;
    face::Light light;
    ncnn::VulkanDevice* dev = nullptr;
    bool fp16 = true;
    face::Restorer::Accelerator accelerator;
    std::filesystem::path dir;
    FrameFormat fmt;
    int step = 1, reduce = 2;
    bool dither = true;
    Sink sink;
    std::deque<Held> window;
    std::future<Sight> sight;  // recherche en cours dans la dernière image reçue
    std::thread worker;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<std::shared_ptr<Work>> queue;
    std::string trouble;  // échec du fil du réseau, sous `mutex`
    bool stopping = false, release_memory = false;
    std::deque<Track> tracks;
    int64_t now = -1, received = -1, shot = 0, last_face = -1000;
    bool trimmed = true;
    Stats total;
    std::string failed;
};
