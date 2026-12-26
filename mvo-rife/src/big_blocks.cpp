#include "big_blocks.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#include "allocator.h"

#ifdef __linux__
#include <mutex>
#include <sys/mman.h>

namespace {

constexpr std::size_t BIG = std::size_t(1) << 20, PAGE = 4096;
constexpr std::size_t OFFSET = 64;                          // tampon rendu : début de page + 64 (aligné comme ncnn l'attend)
constexpr std::size_t KEEP_BYTES = std::size_t(256) << 20;  // tampons libres gardés au plus
constexpr int KEEP = 64, LIVE = 2048;

struct Block
{
    void* base;
    std::size_t bytes;
};

// Registres hors des tampons : reconnaître un gros tampon ne lit jamais la mémoire d'un voisin.
struct Pool
{
    std::mutex mutex;
    Block live[LIVE];  // tampons en service ; au-delà, allocations ordinaires
    int live_count;
    Block kept[KEEP];  // tampons libres, du plus ancien au plus récent
    int kept_count;
    std::size_t kept_bytes;
};

Pool& pool()
{
    // jamais détruit : des tampons sont encore rendus pendant la sortie du programme
    alignas(Pool) static unsigned char storage[sizeof(Pool)];
    static Pool* p = new (storage) Pool();
    return *p;
}

Block take_kept(Pool& p, int i)
{
    const Block b = p.kept[i];
    p.kept_bytes -= b.bytes;
    for (p.kept_count--; i < p.kept_count; i++)
        p.kept[i] = p.kept[i + 1];
    return b;
}

void unmap(const Block& b)
{
    if (munmap(b.base, b.bytes) != 0)
        madvise(b.base, b.bytes, MADV_DONTNEED);  // projection impossible à scinder : pages rendues quand même
}

// nullptr : au code appelant de prendre une allocation ordinaire.
void* big_alloc(std::size_t size)
{
    if (size > SIZE_MAX - OFFSET - PAGE)
        return nullptr;
    const std::size_t bytes = (size + OFFSET + PAGE - 1) / PAGE * PAGE;
    Pool& p = pool();
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        if (p.live_count == LIVE)
            return nullptr;
        int best = -1;
        for (int i = 0; i < p.kept_count; i++)  // le plus petit qui convienne, sans gâcher plus d'un quart
            if (p.kept[i].bytes >= bytes && p.kept[i].bytes <= bytes + bytes / 4
                && (best < 0 || p.kept[i].bytes < p.kept[best].bytes))
                best = i;
        if (best >= 0)
        {
            const Block b = take_kept(p, best);
            p.live[p.live_count++] = b;
            return (char*)b.base + OFFSET;
        }
    }
    const Block b{mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0), bytes};
    if (b.base == MAP_FAILED)
        return nullptr;
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        if (p.live_count < LIVE)
        {
            p.live[p.live_count++] = b;
            return (char*)b.base + OFFSET;
        }
    }
    unmap(b);
    return nullptr;
}

// Rend le tampon s'il vient de big_alloc ; faux : allocation ordinaire.
bool big_free(void* ptr)
{
    if (((std::uintptr_t)ptr & (PAGE - 1)) != OFFSET)
        return false;
    Block drop[KEEP + 1];
    int n = 0;
    Pool& p = pool();
    {
        std::lock_guard<std::mutex> lock(p.mutex);
        int i = p.live_count - 1;
        while (i >= 0 && (char*)p.live[i].base + OFFSET != ptr)
            i--;
        if (i < 0)
            return false;
        const Block b = p.live[i];
        p.live[i] = p.live[--p.live_count];
        if (b.bytes > KEEP_BYTES)
            drop[n++] = b;
        else
        {
            while (p.kept_count == KEEP || p.kept_bytes + b.bytes > KEEP_BYTES)
                drop[n++] = take_kept(p, 0);
            p.kept[p.kept_count++] = b;
            p.kept_bytes += b.bytes;
        }
    }
    for (int i = 0; i < n; i++)
        unmap(drop[i]);
    return true;
}

void* allocate(std::size_t size)
{
    for (;;)
    {
        void* p = size >= BIG ? big_alloc(size) : nullptr;
        if (!p)
            p = std::malloc(size ? size : 1);
        if (p)
            return p;
        const std::new_handler handler = std::get_new_handler();
        if (!handler)
            return nullptr;
        handler();
    }
}

void release(void* ptr) noexcept
{
    if (ptr && !big_free(ptr))
        std::free(ptr);
}

}  // namespace

// Remplacement global prévu par la norme : les formes tableau, nothrow et à taille de la bibliothèque passent par ces deux.
void* operator new(std::size_t size)
{
    void* p = allocate(size);
    if (!p)
        throw std::bad_alloc();
    return p;
}

void operator delete(void* ptr) noexcept { release(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { release(ptr); }
#endif

namespace {

class BigBlockAllocator : public ncnn::Allocator
{
public:
    void* fastMalloc(std::size_t size) override
    {
#ifdef __linux__
        if (size >= BIG)
            if (void* p = big_alloc(size + NCNN_MALLOC_OVERREAD))
                return p;
#endif
        return ncnn::fastMalloc(size);
    }
    void fastFree(void* ptr) override
    {
#ifdef __linux__
        if (ptr && big_free(ptr))
            return;
#endif
        ncnn::fastFree(ptr);
    }
};

}  // namespace

ncnn::Allocator* big_block_allocator()
{
    static BigBlockAllocator* a = new BigBlockAllocator();
    return a;
}
