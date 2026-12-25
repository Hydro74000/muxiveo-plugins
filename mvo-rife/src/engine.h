// Muxiveo — moteur d'interpolation RIFE v4 sur Vulkan (ncnn), seul ou hybride avec une
// compensation de mouvement par blocs (MC).
// Entrée/sortie : trames YUV brutes au format y4m ; conversion YUV <-> RGB,
// normalisation et quantification faites sur le GPU.

#ifndef MUXIVEO_RIFE_ENGINE_H
#define MUXIVEO_RIFE_ENGINE_H

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "model_fingerprint.h"
#include "selector_weights.h"
#include "y4m.h"

class TrtBackend;

// ncnn
#include "gpu.h"
#include "net.h"

// Allocateur de blobs Vulkan signalant les échecs d'allocation (VRAM saturée).
class TrackedBlobAllocator : public ncnn::VkBlobAllocator
{
public:
    explicit TrackedBlobAllocator(const ncnn::VulkanDevice* vkdev)
        : ncnn::VkBlobAllocator(vkdev), failed(false)
    {
    }

    virtual ncnn::VkBufferMemory* fastMalloc(size_t size)
    {
        ncnn::VkBufferMemory* ptr = ncnn::VkBlobAllocator::fastMalloc(size);
        if (!ptr)
            failed = true;
        return ptr;
    }

    virtual ncnn::VkImageMemory* fastMalloc(int w, int h, int c, size_t elemsize, int elempack)
    {
        ncnn::VkImageMemory* ptr = ncnn::VkBlobAllocator::fastMalloc(w, h, c, elemsize, elempack);
        if (!ptr)
            failed = true;
        return ptr;
    }

    bool failed;
};

struct ColorParams
{
    float kr = 0.2126f;  // BT.709 par défaut
    float kb = 0.0722f;
    bool full_range = false;
    ChromaSiting siting = ChromaSiting::Left;
};

// Moteur d'interpolation : RIFE seul, compensation de mouvement par blocs (MC) seule
// (diagnostic), ou hybride (MC là où sa correspondance est fiable, RIFE ailleurs).
enum class InterpEngine
{
    Rife,
    Mc,
    Hybrid
};

// Passe du réseau RIFE. Main : réseau principal (images réduites en --uhd si le modèle a une fin séparée) ; Wide : graphe
// réécrit, flux à demi-résolution calculé sur les images entières ; Reduced : réseau principal sur images réduites ;
// Extreme : réseau des mouvements extrêmes (extreme.param), calculé au quart puis à la moitié de l'image.
enum class RifePass
{
    Main,
    Wide,
    Reduced,
    Extreme
};

// Trame déjà convertie en RGB paddé et résidente sur le GPU.
struct GpuFrame
{
    ncnn::VkMat rgb;
    ncnn::VkMat lum[4];   // pyramide de luminance 1, 1/2, 1/4, 1/8 (moteurs MC / hybride)
    ncnn::VkMat detail;   // relevé de la netteté adaptative (SharpenStage::record)
    uint64_t id = 0;      // numéro d'envoi : identifie la paire (cache du champ de vecteurs)
    bool ready = false;

    void reset()
    {
        rgb.release();
        detail.release();
        for (ncnn::VkMat& l : lum)
            l.release();
        id = 0;
        ready = false;
    }
};

class SharpenStage;

class RifeEngine
{
public:
    RifeEngine();
    ~RifeEngine();

    bool init(int gpu_index, bool fp32, int num_threads, std::string& error);
    // uhd : flux optique calculé à demi-résolution (voir uhd.h).
    bool load_model(const std::filesystem::path& dir, int padding, bool uhd, std::string& error);
    // Moteur hybride : second réseau à flux demi-résolution, substitué à l'hybride là où le
    // déplacement entre les deux sources est grand (padding du modèle x2 requis).
    bool load_large_motion_model(const std::filesystem::path& dir, std::string& error);
    // Mouvements extrêmes : réseau dédié et choix par zone entre lui et la passe Wide (extreme.*, zone.* du modèle,
    // facultatifs) ; après load_large_motion_model.
    bool load_extreme_motion_model(const std::filesystem::path& dir, std::string& error);
    bool extreme_motion() const { return zoned; }
    // Images lues par ce réseau : moitié des images paddées, multiples de 64.
    int extreme_width() const { return (w_padded / 2 + 63) / 64 * 64; }
    int extreme_height() const { return (h_padded / 2 + 63) / 64 * 64; }
    bool configure(const FrameFormat& fmt, const ColorParams& color, std::string& error);

    // Types de couches ajoutés à ncnn que ce moteur sait exécuter (types admis dans flownet.param).
    static std::vector<std::string> custom_layers();

    // TTA (test-time augmentation) : 1 = désactivé ; 2 = + sens temporel inverse ;
    // 4 = + retournement horizontal ; 8 = + retournements vertical et double.
    // Sorties moyennées (fp32) ; coût x n, VRAM d'une seule variante.
    void set_tta(int n) { tta = n; }
    // Option ncnn : têtes indépendantes du temps, conservées avec une réserve de VRAM.
    void set_feature_cache(bool on) { feature_cache_on = on; }
    void set_feature_cache_reserve(int mib) { head_reserve = (uint64_t)mib << 20; }
    int64_t feature_cache_hits() const { return head_hits; }
    int64_t feature_cache_cross_hits() const { return head_cross_hits; }
    void set_engine(InterpEngine e) { engine_mode = e; }
    // Inférence RIFE par le plugin TensorRT (nul = ncnn Vulkan). Le backend doit survivre aux interpolations.
    void set_trt(RifePass pass, TrtBackend* backend) { trt[(int)pass] = backend; trt_inputs[(int)pass] = {}; }
    // Seuil bas des grands mouvements (px entre les sources) ; remplacement complet à 3x.
    void set_large_motion_threshold(float px) { lm_lo = px; }
    // Moteur hybride : sélecteur appris (choix par bloc entre les candidats RIFE, RIFE demi-résolution, MC,
    // RIFE inversé, NV) ; désactivé = ancienne règle fixe (diagnostic). family : jeu de poids (« v415 », « v46 »),
    // weights : modèles lus par load_selector_weights (vide = sélecteur désactivé).
    // network : réseau correcteur des scores propre au modèle RIFE (vide = modèle linéaire seul).
    void set_selector(bool on, const std::string& family, std::vector<SelectorModel> weights, SelectorNetwork network = {})
    {
        sel_network = std::move(network);
        selector_on = on && !weights.empty();
        sel_family = family;
        sel_weights = std::move(weights);
    }
    bool selector() const { return selector_on && engine_mode == InterpEngine::Hybrid; }
    // Jeu de poids réellement utilisé : sel_family s'il figure dans le fichier, sinon « v415 » (repli).
    std::string selector_weights_family() const;
    // Réseau correcteur des scores en service (selector.txt, section « network »).
    bool selector_network() const { return !sel_network.values.empty(); }
    // Mode Ultra : candidat supplémentaire RIFE inversé (sources échangées, 1 - t).
    void set_ultra(bool on) { ultra = on; }
    // Flux NVIDIA denses de la paire courante (S10.5 à la résolution analysée, grille gw × gh) : candidat NV.
    void set_dense_flow(const int16_t* fwd, const int16_t* bwd, int gw, int gh, float vscale);
    void clear_dense_flow()
    {
        dense_valid = false;
        dense_inc_cache.release();
        dense_maps_cache.release();
        sel_source_stats.release();
        sel_source_pairs.release();
    }
    int64_t selector_frames_nv() const { return sel_frames_nv; }
    bool large_motion() const { return lm_loaded; }
    // Chemin réellement suivi par un réseau : inférences TensorRT, puis Vulkan ; rang de la bascule (−1 : aucune).
    struct NetworkTrace { int64_t trt = 0, vulkan = 0, switched_at = -1; double first_ms = 0.0; };
    const NetworkTrace& network_trace(RifePass pass) const { return traces[(int)pass]; }
    // Empreintes des fichiers de modèle relevées au chargement de chaque réseau (avant load_model).
    void set_fingerprints(bool on) { fingerprints_on = on; }
    const ModelFingerprint& fingerprint(RifePass pass) const { return fingerprints[pass == RifePass::Extreme ? 2 : pass == RifePass::Wide ? 1 : 0]; }
    // Paires (trames source consécutives) traitées / avec grands mouvements.
    int64_t large_motion_pairs_total() const { return lm_pairs_total; }
    int64_t large_motion_pairs_active() const { return lm_pairs_active; }
    bool uses_trt(RifePass pass = RifePass::Main) const { return trt[(int)pass] != nullptr; }
    const ncnn::VulkanDevice* device() const { return vkdev; }
    int padded_width() const { return w_padded; }
    int padded_height() const { return h_padded; }
    // Flux à demi-résolution (--uhd, grands mouvements) avec un modèle à fin séparée (mvo.WarpBlend) : le réseau lit des
    // images réduites de moitié, son flux et son masque sont appliqués aux images entières.
    bool halved() const { return halved_input; }
    // Passe réduite disponible (RifePass::Reduced) : modèle à fin séparée, réseau principal sur images entières.
    bool has_reduced() const { return separable_ending && !halved_input && w_padded % 2 == 0 && h_padded % 2 == 0; }
    InterpEngine engine() const { return engine_mode; }

    // Candidats de flux matériel (NVOF) pour la paire courante : flux aller et retour sur une
    // grille de `grid` px (S10.5, entrelacés), réduits en médianes par bloc de 16.
    void set_flow_hints(const int16_t* fwd, const int16_t* bwd, int gw, int gh, int grid, float vscale = 1.f);
    // même calcul (médianes par bloc) sans toucher à l'état du moteur : appelable depuis un autre fil pendant que le
    // moteur travaille (calcul NVOF de la paire suivante), puis remis par set_flow_hints_host
    void compute_flow_hints(const int16_t* fwd, const int16_t* bwd, int gw, int gh, int grid, float vscale,
                            std::vector<float>& out) const;
    void set_flow_hints_host(std::vector<float>& hints) { hints_host.swap(hints); hints_dirty = true; }
    void clear_flow_hints() { hints_host.clear(); hints_dirty = true; }
    int gpu_index() const { return gpu; }
    uint32_t vendor_id() const;

    // Envoie une trame brute (padded_frame_bytes() octets, alignée sur 16) et la convertit en RGB.
    // sharp_slot ≥ 0 : la même exécution écrit la luma accentuée de la trame dans ce tampon de l'anneau de sortie.
    bool upload(const uint8_t* frame, GpuFrame& out, std::string& error, int sharp_slot = -1);

    // Génère la trame intermédiaire au temps t (0 < t < 1) et l'écrit, au format y4m, dans dst.
    // before_mc : appelé (moteurs MC / hybride) une fois RIFE soumis et terminé, juste avant la
    // recherche de mouvement — permet de recouvrir un calcul externe (flux NVOF) par RIFE.
    bool interpolate(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error,
                     const std::function<void()>& before_mc = {});

    // Sortie différée : anneau de tampons visibles du CPU où le shader d'empaquetage écrit directement l'image ; la
    // copie vers la trame de sortie se fait ensuite dans un autre fil, pendant le calcul de l'image suivante.
    // set_output_slot(s) avant interpolate (dst ignoré) ; output_slot(s) lisible dès le retour d'interpolate.
    bool enable_output_ring(int slots, std::string& error);
    void set_output_slot(int slot) { out_slot = slot; }
    const void* output_slot(int slot) const { return out_ring[slot].mapped_ptr(); }
    // Netteté des images livrées par l'anneau de sortie, faite avant leur rapatriement (nul : aucune).
    void set_sharpen(SharpenStage* stage) { sharpen = stage; }

    // Entrée symétrique : tampons visibles du GPU remplis par le fil de lecture ; upload_slot copie le tampon côté GPU
    // (la copie CPU vers la mémoire de transfert quitte le fil principal).
    bool enable_input_ring(int slots, std::string& error);
    void* input_slot(int slot) { return in_ring[slot].mapped_ptr(); }
    bool upload_slot(int slot, GpuFrame& out, std::string& error, int sharp_slot = -1);

    // Diagnostic : conversion YUV -> RGB -> YUV sans réseau (mesure de la perte de conversion).
    bool roundtrip(const GpuFrame& a, uint8_t* dst, std::string& error);

    std::string device_name() const;
    bool uses_fp16() const { return opt.use_fp16_storage; }
    // Vrai si un échec GPU vient d'une allocation refusée (mémoire vidéo insuffisante).
    bool out_of_memory() const { return blob_vkallocator && blob_vkallocator->failed; }

private:
    ncnn::VkAllocator* out_alloc = nullptr;   // allocateur propre à l'anneau (aucune allocation pendant le traitement)
    std::vector<ncnn::VkMat> out_ring;
    int out_slot = -1;
    SharpenStage* sharpen = nullptr;
    const GpuFrame *pair_a = nullptr, *pair_b = nullptr;   // trames de l'interpolation en cours (netteté adaptative)
    float pair_t = 0.5f;
    ncnn::VkAllocator* in_alloc = nullptr;
    std::vector<ncnn::VkMat> in_ring;
    bool upload_impl(const uint8_t* frame, int slot, GpuFrame& out, std::string& error, int sharp_slot);
    void record_output(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int slot);
    bool convert_and_download(ncnn::VkCompute& cmd, const ncnn::VkMat& rgb, uint8_t* dst, std::string& error);
    bool record_timestep(ncnn::VkCompute& cmd, float t, int w, int h, ncnn::VkMat& timestep, std::string& error);
    bool record_network(ncnn::Net& net, ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1,
                        const ncnn::VkMat& timestep, ncnn::VkMat& out, std::string& error,
                        uint64_t a_id, uint64_t b_id, int flip, int role, ncnn::VkMat* motion = nullptr);
    void record_input(ncnn::VkCompute& cmd, const ncnn::VkMat& src, const ncnn::VkMat& dst);
    bool record_ending(const ncnn::Layer* ending, ncnn::VkCompute& cmd, const std::vector<ncnn::VkMat>& in, ncnn::VkMat& out,
                       std::string& error);
    // Image RIFE au temps t : réseau ncnn enregistré dans cmd, ou plugin TensorRT (cmd soumis et réinitialisé,
    // sortie dans un tampon partagé). Échec du plugin : avertissement puis ncnn pour la suite.
    bool infer_rife(ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1, float t, ncnn::VkMat& out,
                    std::string& error, RifePass pass = RifePass::Main, uint64_t a_id = 0, uint64_t b_id = 0, int flip = 0,
                    ncnn::VkMat* motion_only = nullptr);
    // Mouvement extrême : passe Wide et réseau dédié, choisis par zone de 8 px ; passe Wide seule sans ce réseau.
    bool infer_zoned(ncnn::VkCompute& cmd, const ncnn::VkMat& in0, const ncnn::VkMat& in1, float t, ncnn::VkMat& out,
                     std::string& error, uint64_t a_id, uint64_t b_id);
    bool infer_extreme(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& out, std::string& error)
    {
        return zoned ? infer_zoned(cmd, a.rgb, b.rgb, t, out, error, a.id, b.id)
                     : infer_rife(cmd, a.rgb, b.rgb, t, out, error, RifePass::Wide, a.id, b.id);
    }
    bool record_flip(ncnn::VkCompute& cmd, const ncnn::VkMat& src, int flip, ncnn::VkMat& dst, std::string& error);
    bool interpolate_tta(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error);
    bool rife_tta_rgb(const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& merged, std::string& error);
    bool record_mc(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, const ncnn::VkMat& rife,
                   ncnn::VkMat& out, std::string& error, const ncnn::VkMat* ref = nullptr);
    bool record_large_motion(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& out,
                             std::string& error);
    bool decide_large_motion(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, std::string& error);
    bool interpolate_selector(const GpuFrame& a, const GpuFrame& b, float t, uint8_t* dst, std::string& error,
                              const std::function<void()>& before_mc);
    bool record_nv(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, ncnn::VkMat& nv,
                   ncnn::VkMat& maps, std::string& error);
    bool record_selector(ncnn::VkCompute& cmd, const GpuFrame& a, const GpuFrame& b, float t, const ncnn::VkMat* cand[5],
                         const ncnn::VkMat& maps, ncnn::VkMat& out, std::string& error);
    bool upload_selector_models(std::string& error);
    // Les cartes denses ne restent en cache que si le budget réel laisse une réserve.
    bool cache_headroom(size_t extra = 0, uint64_t minimum_reserve = 1ull << 30) const;
    void identify_head_blobs(ncnn::Net& net, int role);
    void record_filter(ncnn::VkCompute& cmd, const ncnn::VkMat& src, ncnn::VkMat& dst, int r, int axis, int op,
                       int threshold, float thr);
    ncnn::VkMat float_mat(int n);
    int chroma_mode_x() const;
    int chroma_mode_y() const;
    ncnn::Pipeline* make_pipeline(const char* comp_data, int comp_size, int lx, int ly, int lz);

    ncnn::VulkanDevice* vkdev;
    TrackedBlobAllocator* blob_vkallocator;
    ncnn::VkAllocator* staging_vkallocator;
    ncnn::Net flownet;
    ncnn::Net flownet_lm;   // flux demi-résolution (grands mouvements, moteur hybride)
    ncnn::Net flownet_extreme; // mouvements extrêmes
    ncnn::Net zone_net;        // choix par zone
    bool zoned = false;
    ncnn::Pipeline* pipeline_zone_cells = nullptr;
    ncnn::Pipeline* pipeline_zone_index = nullptr;
    ncnn::Pipeline* pipeline_zone_blend = nullptr;
    ncnn::Option opt;

    ncnn::Pipeline* pipeline_yuv_to_rgb;
    ncnn::Pipeline* pipeline_rgb_to_yuv;
    ncnn::Pipeline* pipeline_pack;
    ncnn::Pipeline* pipeline_timestep;
    ncnn::Pipeline* pipeline_tta_flip;
    ncnn::Pipeline* pipeline_tta_accumulate;
    ncnn::Pipeline* pipeline_tta_resolve;
    ncnn::Pipeline* pipeline_mc_luma;
    ncnn::Pipeline* pipeline_mc_down;
    ncnn::Pipeline* pipeline_mc_blur = nullptr;
    ncnn::Pipeline* pipeline_mc_search;
    ncnn::Pipeline* pipeline_mc_median;
    ncnn::Pipeline* pipeline_mc_wide_median = nullptr;
    ncnn::Pipeline* pipeline_mc_island = nullptr;
    ncnn::Pipeline* pipeline_mc_recon;
    ncnn::Pipeline* pipeline_mc_filter;
    ncnn::Pipeline* pipeline_mc_region;
    ncnn::Pipeline* pipeline_mc_blend;
    ncnn::Pipeline* pipeline_mc_motion;
    ncnn::Pipeline* pipeline_nv_flow = nullptr;
    ncnn::Pipeline* pipeline_nv_warp = nullptr;
    ncnn::Pipeline* pipeline_nv_splat = nullptr;
    ncnn::Pipeline* pipeline_sel_stats = nullptr;
    ncnn::Pipeline* pipeline_sel_pairs = nullptr;
    ncnn::Pipeline* pipeline_sel_net = nullptr;
    ncnn::Pipeline* pipeline_sel_firm = nullptr;
    ncnn::Pipeline* pipeline_sel_weights = nullptr;
    ncnn::Pipeline* pipeline_sel_blend = nullptr;
    ncnn::Pipeline* pipeline_net_input;
    // Une identité nulle impose la copie (sources non identifiées). Les deux réseaux
    // possèdent chacun leurs tampons ; une adresse Vulkan recyclée ne sert jamais de clé.
    struct TrtInputs { uint64_t id[2] = {0, 0}; int flip = -1; };
    TrtInputs trt_inputs[4];
    NetworkTrace traces[4];
    bool fingerprints_on = false;
    ModelFingerprint fingerprints[3];   // réseau principal, passe Wide, mouvements extrêmes
    struct HeadCache
    {
        struct Entry
        {
            ncnn::VkMat head;
            uint64_t id = 0;
            int flip = 0;
            int side = 0;
            void release() { head.release(); id = 0; }
        };
        // Deux sources × quatre miroirs. Le premier groupe est commun uniquement
        // après preuve d'identité des opérations et des poids des deux branches.
        Entry entries[2][8];
        int blob[2] = {-1, -1};
        bool warmed = false;
        bool shared = false;
        void release() { for (auto& side : entries) for (Entry& e : side) e.release(); }
        void keep_sources(uint64_t a, uint64_t b)
        {
            for (auto& side : entries)
                for (Entry& e : side)
                    if (e.id != a && e.id != b) e.release();
        }
    };
    HeadCache head_cache[4]; // par passe (RifePass)
    bool feature_cache_on = false;
    uint64_t head_reserve = 1ull << 30;
    int64_t head_hits = 0;
    int64_t head_cross_hits = 0;
    TrtBackend* trt[4] = {nullptr, nullptr, nullptr, nullptr};   // par passe (RifePass)
    bool lm_loaded = false;
    float lm_lo = 16.f;
    float lm_floor = 0.f;   // poids minimal de la paire (mouvement d'ensemble)
    // sélecteur
    bool selector_on = true;
    bool ultra = false;
    std::string sel_family = "v415";
    // Garde-fous du sélecteur (poids nul pour un candidat dans un bloc ; luminance en codes 10 bits / 1023) :
    // - NV écarté si R1 et MC concordent (|MC - R1| < 3 codes, 12 quand l'amplitude NVOF moyenne du bloc reste sous
    //   8 blocs) et si NV s'en écarte nettement (|NV - R1| > 4 codes et > 3 × |MC - R1|) : flux NVIDIA aberrant sur
    //   fonds unis, textes et pluie, ou apparié à la période voisine d'un motif répétitif (grilles, barreaux) ;
    // - NV écarté si l'incohérence aller-retour moyenne du flux NVIDIA dépasse 16 px (changement de plan, fondu) ;
    // - R05 écarté selon la même règle de consensus (structures fines tordues par le flux demi-résolution).
    float nv_guard_abs = 4.f / 1023.f;
    float nv_guard_ratio = 3.f;
    float nv_guard_mc_max = 3.f / 1023.f;
    float nv_guard_mc_max_slow = 12.f / 1023.f;
    float nv_guard_slow_blocks = 8.f;
    float nv_guard_inc_max = 16.f / 64.f;
    float r05_guard_abs = 4.f / 1023.f;
    float r05_guard_ratio = 3.f;
    float r05_guard_mc_max = 3.f / 1023.f;
    // R05 ne sert qu'aux grands mouvements : là où le champ MC (bloc et voisins) reste sous lm_lo × largeur / 3840,
    // sur structure contrastée (texture des sources) ou face à un R05 extrêmement isolé (|R05 - R1| / |MC - R1|),
    // consensus élargi à 12 codes (flux demi-résolution apparié à la période voisine d'un motif répétitif)
    float r05_guard_mc_max_slow = 12.f / 1023.f;
    float r05_guard_slow_tex = 0.015f;
    float r05_guard_slow_ratio = 40.f;
    // Zone de motif répétitif à mouvement modéré (périodicité sous iso_guard_perio, au plus iso_guard_frac des
    // vecteurs MC du bloc et de ses voisins à iso_guard_px (px 4K) ou au-delà) : R05 / NV isolés (écart à R1 au moins
    // r05_guard_iso_ratio / nv_guard_iso_ratio × |MC - R1|) jugés avec le consensus élargi (appariement à la période
    // voisine : dédoublement) ; pour R05, consensus du bloc ou médiane 3 × 3 si plus faible
    float iso_guard_px = 24.f;
    float iso_guard_frac = 0.25f;
    float iso_guard_perio = -0.3f;
    float r05_guard_iso_ratio = 8.f;
    float r05_guard_iso_cons = 40.f / 1023.f;   // consensus R1 / MC exigé pour R05 dans cette zone
    float nv_guard_iso_ratio = 8.f;
    // Hors motif répétitif : R05 au moins r05_guard_lone_ratio × |MC - R1| (consensus médian), au plus iso_guard_frac
    // des vecteurs MC au-delà de lm_lo : même traitement (0 : désactivé)
    float r05_guard_lone_ratio = 20.f;
    // Zone lente consensuelle (aucun vecteur MC voisin au-delà de lm_lo, |MC - R1| du bloc sous r05_guard_clamp_cons) :
    // R05 écrêté par pixel à R1 ± r05_guard_clamp codes 10 bits (0 : désactivé), sauf écart de R05 net (au-delà de
    // r05_guard_clamp_spread), étalé (pire quart de bloc sous r05_guard_clamp_conc × moyenne) et sans structure voisine
    // (texture 3 × 3 sous r05_guard_clamp_tex) : mouvement réel que MC ne voit pas (lueurs sombres), où R05 est juste
    float r05_guard_clamp = 16.f;
    float r05_guard_clamp_spread = 8.f / 1023.f;
    float r05_guard_clamp_conc = 2.f;
    float r05_guard_clamp_tex = 0.0075f;
    float r05_guard_clamp_cons = 20.f / 1023.f;
    // ... ou R05 isolé sur motif répétitif : |R05 - R1| au moins r05_guard_clamp_iso × |MC - R1| (0 : désactivé), périodicité
    // de la source sous r05_guard_clamp_iso_perio (barreaux texturés : R1 et MC s'écartent de 20 à 35 codes sans se tromper,
    // R05 apparié à la période voisine ; hors motif répétitif, R05 y est juste sur un mouvement que MC ne voit pas)
    float r05_guard_clamp_iso = 4.f;
    float r05_guard_clamp_iso_perio = -0.3f;
    // Priorité MC sur motif répétitif (bardage, façade quadrillée) : source périodique (périodicité < -1), champ MC
    // bien expliqué (erreur bilatérale < 10 codes) et RIFE nettement différent (|MC - R1| > 6 codes) sur une zone
    // étendue (au moins 3 blocs du voisinage 3 × 3), MC cohérent avec lui-même (prédictions OBMC des blocs voisins à
    // moins de 2 codes) : RIFE y ondule, MC suit la translation des deux sources.
    float mc_prio_perio = -1.f;
    float mc_prio_q = 10.f;
    float mc_prio_dis = 6.f / 1023.f;
    int mc_prio_nmin = 3;
    float mc_prio_obmc = 2.f;
    // prolongement aux blocs voisins d'une zone retenue (au moins 1), sans condition de périodicité, |MC - R1| > 3 codes
    float mc_prio_dis_ext = 3.f / 1023.f;
    int mc_prio_dil = 1;
    // Candidat MC du sélecteur : là où les prédictions OBMC des blocs voisins se contredisent de plus de 4 codes (blocs
    // sur des périodes différentes d'un motif irrégulier), prédiction voisine la plus proche de RIFE au lieu du mélange.
    float mc_conflict_tau = 4.f;
    // Surcoût des vecteurs NVOF dans la recherche MC pleine résolution (écart bilatéral moyen, codes de luminance) :
    // retenus seulement s'ils battent les candidats hiérarchiques de plus qu'un pixel mal expliqué (MC_Q_THRESHOLD).
    // Sinon, sur un motif périodique, MC reprend l'appariement à la période voisine de NVOF et le confirme.
    float mc_hint_penalty = 20.f;
    std::vector<SelectorModel> sel_weights;
    SelectorNetwork sel_network;     // réseau correcteur des scores (vide : aucun)
    ncnn::VkMat sel_net_values;
    // Garde-fous associés au réseau (sel_weights.comp) : Rbwd aberrant face à R1 et MC concordants, R05 isolé face à
    // R1, MC et NV concordants (écarts en luma 10 bits / 1023, rapports à |MC - R1| et |NV - R1|)
    float net_guard_abs = 4.f / 1023.f;
    float net_guard_rb_ratio = 6.f;
    float net_guard_rb_mc = 12.f / 1023.f;
    float net_guard_r05_ratio = 3.f;
    float net_guard_r05_mc = 9.f / 1023.f;
    float net_guard_r05_nv = 12.f / 1023.f;
    // Priorité MC avec le réseau : périodicité mesurée aussi en pleine résolution, seuil abaissé, erreur bilatérale jugée
    // face à |MC - R1| et à la texture (lames très contrastées : 13 codes d'erreur pour 140 d'écart et 60 de texture)
    float net_prio_perio = -0.8f;
    float net_prio_q_rel = 0.4f;
    // choix d'un seul candidat là où leur mélange effacerait les contours (sel_firm.comp) : part de leur énergie perdue
    float net_firm_lo = 0.05f;
    float net_firm_hi = 0.15f;
    float net_firm_tex = 5.f / 1023.f;   // texture minimale
    float net_firm_mc = 2.f;             // poids des voix de MC là où son champ est cohérent
    float net_firm_seam = 2.5f;          // saut entre vecteurs voisins : couture de MC (px)
    float net_firm_q_rel = 0.6f;         // MC explique le motif : part de |MC - R1| et de la texture
    float net_firm_q_lone = 8.f;         // MC explique une structure isolée (montant) : codes
    int net_firm_radius = 2;             // rayon du vote (blocs)
    // R1 à flux demi-résolution (--uhd), voir half_flow_wrong (sel_weights.comp)
    bool half_flow = false;
    bool halved_input = false;           // voir halved()
    bool separable_ending = false;       // flux et masque du réseau applicables à des images d'une autre taille
    bool fine_warp = false;              // modèle à déformation bicubique : candidats MC et NV déplacés de même
    float half_flow_apart = 12.f;        // écart efficace |MC - R1| (codes)
    float half_flow_q = 10.f;            // erreur bilatérale de MC (codes)
    float half_flow_perio = -0.25f;      // périodicité de la source (log)
    float half_flow_nv = 0.6f;           // |NV - MC| rapporté à |MC - R1|
    float wide_apart = 40.f;             // mouvement extrême : candidats MC et NV écartés (codes), voir sel_weights.comp
    ncnn::VkMat sel_models;          // paramètres des modèles (128 flottants chacun)
    std::vector<float> dense_f, dense_b;
    int dense_gw = 0;
    int dense_gh = 0;
    bool dense_valid = false;
    bool dense_dirty = false;
    ncnn::VkMat dense_f_gpu, dense_b_gpu;
    // Cohérence du flux et cartes du sélecteur : constantes pour toute la paire, quel que soit t.
    ncnn::VkMat dense_inc_cache, dense_maps_cache;
    // Canaux invariants du sélecteur (texture, écart des sources et cartes NVOF).
    ncnn::VkMat sel_source_stats;
    ncnn::VkMat sel_source_pairs;
    uint64_t sel_stats_a = 0;
    uint64_t sel_stats_b = 0;
    bool sel_stats_nv = false;
    int64_t sel_frames_nv = 0;
    // décision « grands mouvements » prise une fois par paire (champ de vecteurs relu)
    bool lm_active = false;
    bool lm_extreme = false;   // mouvement extrême sur la dernière paire analysée
    uint64_t lm_a = 0;
    uint64_t lm_b = 0;
    int64_t lm_pairs_total = 0;
    int64_t lm_pairs_active = 0;
    InterpEngine engine_mode;
    int lw[4];   // dimensions des niveaux de la pyramide
    int lh[4];
    ncnn::VkMat dummy;
    std::vector<float> hints_host;   // (bw × bh) × 2 candidats vec2, vide = aucun
    bool hints_dirty = false;
    ncnn::VkMat hints_gpu;
    // Champ de vecteurs calculé une fois par paire (à t = 0,5), réutilisé pour chaque position t.
    ncnn::VkMat cached_field;
    uint64_t cache_a = 0;
    uint64_t cache_b = 0;
    uint64_t upload_seq = 0;
    int gpu = 0;

    FrameFormat fmt;
    ColorParams color;
    int padding;
    int w_padded;
    int h_padded;
    int words;
    int pack_dispatch_w;
    int tta;
};

#endif // MUXIVEO_RIFE_ENGINE_H
