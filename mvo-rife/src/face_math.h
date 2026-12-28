// Visages reconstruits : calculs du processeur dans le carré 512 × 512 du visage et pose dans l'image (voir face_stage.h).
// Le carré est en lumière d'affichage (exposition du visage, courbe douce, 0 à 1) : le réseau y voit la même image, que
// le film soit en SDR, HLG ou PQ.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine.h"
#include "y4m.h"

namespace face
{

constexpr int SIDE = 512;
constexpr int AREA = SIDE * SIDE;
using Plane = std::vector<float>;
using Points = std::array<double, 10>;  // yeux, nez, coins de la bouche : x, y
struct Affine
{
    double m[6] = {1, 0, 0, 0, 1, 0};  // X = m0 x + m1 y + m2, Y = m3 x + m4 y + m5
    Affine inverse() const;
};

// Similitude des moindres carrés de l'image vers le carré ; residual : écart moyen des repères (profil : élevé).
Affine align(const Points& p, double& residual);

// Flou gaussien séparable, bords répliqués.
void blur(const float* src, int w, int h, double sigma, float* dst);
// Lecture bicubique aux positions (gx, gy) ; border : bords répliqués, sinon zéro au-delà.
void sample(const float* src, int w, int h, const float* gx, const float* gy, int n, bool border, float* dst);

// Conversions du film : codes ↔ lumière d'affichage, par tables.
class Light
{
public:
    void init(const FrameFormat& fmt, const ColorParams& color, const std::string& transfer);
    // image réduite (moyenne par blocs de `step`) : luminance linéaire R'G'B' entrelacée, w × h
    void reduced(const uint8_t* frame, int step, int& w, int& h, Plane& rgb) const;
    // image réduite vue par le détecteur : B, G, R de 0 à 255 (planaire), exposition n
    void view(const Plane& rgb, double n, int w, int h, int pw, int ph, float* bgr) const;
    // carré du visage : trois plans R G B, ou luma seule ; faux si le visage sort de l'image
    bool square(const uint8_t* frame, const Affine& a, double n, bool luma, Plane& out) const;
    // Détail d'un visage (zone du carré, unités d'affichage) ramené dans l'image : écart de luma et code à ne pas dépasser.
    // Calculé pour tous les visages avant la première pose : deux visages voisins gardent chacun la borne de l'image d'origine.
    struct Patch
    {
        int x0 = 0, y0 = 0, w = 0, h = 0;
        Plane delta, high;
    };
    Patch patch(const uint8_t* frame, const float* detail, const Affine& a, double n) const;
    // Pose dans la luma ; step : pas des codes écrits ; index : tramage. Vrai si un pixel a changé.
    bool apply(uint8_t* frame, const Patch& patch, int step, bool dither, int64_t index) const;

private:
    float eotf(float e) const;
    void display(float* rgb) const;
    void scene(float* rgb) const;
    float oetf(float l) const;
    float down(float x) const;  // luminance relative à l'exposition → affichage
    float up(float d) const;
    FrameFormat fmt;
    ColorParams color;
    bool wide = false;  // primaires BT.2020
    bool hlg = false;
    float y_off = 0, y_range = 1, c_off = 0, c_range = 1, code_max = 255;
    std::vector<float> t_eotf, t_oetf, t_down, t_up;
};

// Détail à ajouter (sortie du réseau, luma de l'image débruitée) et flou du visage : rapport des finesses.
void detail(const float* net, const float* film, float* out, double& softness);
// Part du détail à garder (0 à 1) pour que le visage ne devienne pas bien plus net que son entourage (cheveux, cou).
double fitting(const float* net, const float* film);
// Retire du détail ce qui déplacerait les contours du film (part proportionnelle à son gradient, déplacement régulier).
void hold(Plane& detail, const float* film);
// Détail de la zone, avant sa pose : ramené à la finesse d'une image plus petite que le carré (sinon contours en escalier) et
// retiré du contour contre un fond éblouissant (un reflet de l'œil est trop petit pour compter). film : zone de l'image visée.
void temper(Plane& detail, const float* film, const Affine& a);

// Zone du carré couverte par l'ovale : seule recalée et posée.
constexpr int ZONE_X = 80, ZONE_Y = 72, ZONE_W = 352, ZONE_H = 416, ZONE = ZONE_W * ZONE_H;

// Luma de la zone réduite de moitié et ses niveaux : une par image, pour le recalage.
struct Pyramid
{
    std::array<Plane, 4> level;
    void build(const float* zone);
};
// Déplacement a → b (Lucas-Kanade) : b(x + f) = a(x), sur la grille réduite de moitié et dans ses pixels.
void motion(const Pyramid& a, const Pyramid& b, Plane& fx, Plane& fy);
Plane spread(const Plane& half);  // déplacements de motion ramenés à la zone entière

}  // namespace face
