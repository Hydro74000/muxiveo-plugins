// Changements de plan par la structure de l'image, en complément de l'écart de luma (--scene-threshold) : une coupe
// entre deux plans de luminosité voisine (images sombres, PQ) change peu la luma, mais plus rien n'y a de correspondant.
// Vignettes de 240 px environ, blocs de 24 px cherchés à ± 24 px dans la trame précédente (corrélation centrée
// normalisée, insensible à un flash) ; la coupe est la chute de cette ressemblance face à la paire précédente ou, si le
// premier plan est agité, face à la paire suivante.

#ifndef SCENE_CUT_H
#define SCENE_CUT_H

#include <cstdint>
#include <vector>

struct Thumbnail
{
    std::vector<int16_t> y;  // luma, codes 10 bits
    int w = 0, h = 0;
};

Thumbnail luma_thumbnail(const uint8_t* luma, int w, int h, int bytes_per_sample, int bit_depth);

// Ressemblance de b à a, 0 à 1 (moyenne des blocs pondérée par leur contraste) ; négative : trop peu de blocs texturés.
double structure_match(const Thumbnail& a, const Thumbnail& b);

struct CutVerdict
{
    bool cut = false;       // la trame présentée commence un plan
    bool wait = false;      // à décider avec la suivante
    bool previous = false;  // la trame précédente, laissée en attente, commençait un plan
};

// Trames présentées dans l'ordre ; mafd : écart moyen de luma avec la précédente, en % de la pleine échelle.
class SceneCutDetector
{
public:
    CutVerdict push(Thumbnail t, double mafd);

private:
    Thumbnail prev_, before_;
    double prev_mafd_ = 0.0;
    double waiting_ = -1.0;  // ressemblance de la trame en attente, négative : aucune
};

#endif
