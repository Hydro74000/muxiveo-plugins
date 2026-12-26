// Gros tampons du processeur (≥ 1 Mio : trames, lumas, flux rapatriés) recyclés entre les fils. L'allocateur de la glibc
// les découpait dans le tas de chaque fil et ne les rendait pas : mémoire croissante au fil d'un film avec le débruitage.
// Linux seulement ; ailleurs, allocations ordinaires.

#ifndef BIG_BLOCKS_H
#define BIG_BLOCKS_H

namespace ncnn { class Allocator; }

// Allocateur des images rapatriées par ncnn (Option::blob_allocator) : mêmes tampons recyclés ; jamais détruit.
ncnn::Allocator* big_block_allocator();

#endif
