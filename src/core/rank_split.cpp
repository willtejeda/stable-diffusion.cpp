#include "core/rank_split.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef __linux__
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/ggml_extensions.h"
#include "ggml.h"

const SDRankInfo& sd_rank_info() {
    static const SDRankInfo info = [] {
        SDRankInfo r;
        const char* spec = std::getenv("SD_RANK");
        if (spec == nullptr || spec[0] == '\0') {
            return r;
        }
        int rank = 0, count = 0;
        r.shm = std::getenv("SD_RANK_SHM");
        if (std::sscanf(spec, "%d/%d", &rank, &count) != 2 || count != 2 || rank < 0 || rank >= count ||
            r.shm == nullptr || r.shm[0] != '/') {
            GGML_ABORT("SD_RANK must be 0/2 or 1/2, with SD_RANK_SHM=/name (got '%s')", spec);
        }
        r.rank  = rank;
        r.count = count;
        return r;
    }();
    return info;
}

static int outer_axis(const ggml_tensor* x) {
    int axis = GGML_MAX_DIMS - 1;
    while (axis > 0 && x->ne[axis] == 1) {
        --axis;
    }
    return axis;
}

ggml_tensor* sd_rank_rows(ggml_context* ctx, ggml_tensor* x, int64_t n_tokens) {
    const auto& r = sd_rank_info();
    if (!r.active() || x == nullptr) {
        return x;
    }
    GGML_ASSERT(n_tokens >= r.count);
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    const int axis = outer_axis(x);
    GGML_ASSERT(x->ne[axis] % n_tokens == 0);
    const int64_t per   = x->ne[axis] / n_tokens;
    const int64_t begin = r.begin(n_tokens, r.rank);
    int64_t ne[GGML_MAX_DIMS];
    std::memcpy(ne, x->ne, sizeof(ne));
    ne[axis] = per * (r.begin(n_tokens, r.rank + 1) - begin);
    return ggml_view_4d(ctx, x, ne[0], ne[1], ne[2], ne[3], x->nb[1], x->nb[2], x->nb[3], begin * per * x->nb[axis]);
}

ggml_tensor* sd_rank_gather(ggml_context* ctx, ggml_tensor* x, int64_t n_tokens, int axis) {
    const auto& r = sd_rank_info();
    if (!r.active() || x == nullptr) {
        return x;
    }
#ifdef SD_USE_UPSTREAM_GGML
    GGML_ABORT("ranks need the bundled ggml");
#else
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    const SDRankGatherParams params = {n_tokens, r.rank, r.count, axis < 0 ? outer_axis(x) : axis, 0};
    ggml_tensor* out = ggml_ext_op_create(ctx, sd_ggml_rank_gather_op(), &x, 1, &params);
    GGML_ASSERT(out != nullptr);
    return out;
#endif
}

#ifdef __linux__
namespace {
    constexpr size_t HOST_CHUNK  = size_t(4) << 20;
    constexpr uint64_t HOST_RING = 8;
    struct HostRing {
        std::atomic<int32_t> pid[2];
        alignas(64) std::atomic<uint64_t> filled;
        alignas(64) std::atomic<uint64_t> emptied;
        alignas(4096) char data[HOST_RING][HOST_CHUNK];
    };

    HostRing* host_ring() {
        static HostRing* ring = [] {
            const auto& r          = sd_rank_info();
            const std::string name = std::string(r.shm) + "-host";
            // whoever comes first creates it; a new object is all zeros
            const int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
            if (fd < 0 || ftruncate(fd, off_t(sizeof(HostRing))) != 0) {
                if (fd >= 0)
                    close(fd);
                return static_cast<HostRing*>(nullptr);
            }
            void* p = mmap(nullptr, sizeof(HostRing), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            close(fd);
            if (p == MAP_FAILED)
                return static_cast<HostRing*>(nullptr);
            auto* h = static_cast<HostRing*>(p);
            h->pid[r.rank].store(int32_t(getpid()));
            return h;
        }();
        return ring;
    }

    // Waits until ready() holds; false once the other rank has exited.
    template <typename Ready>
    bool host_wait(HostRing* h, const Ready& ready) {
        const int peer = 1 - sd_rank_info().rank;
        for (unsigned i = 0; !ready(); ++i) {
            if (i > 200)
                usleep(200);
            const int32_t pid = h->pid[peer].load();
            if (i % 1000 == 999 && pid != 0 && kill(pid, 0) != 0 && errno == ESRCH)
                return ready();
            // the peer never attached: it stopped before the decoder
            if (pid == 0 && i > 200 + 5 * 600)
                return false;
        }
        return true;
    }
}  // namespace

bool sd_rank_attach() {
    return host_ring() != nullptr;
}

bool sd_rank_send(const void* data, size_t bytes) {
    auto* h = host_ring();
    if (h == nullptr)
        return false;
    const char* src = static_cast<const char*>(data);
    for (size_t at = 0; at < bytes; at += HOST_CHUNK) {
        const uint64_t n = h->filled.load(std::memory_order_relaxed);
        if (!host_wait(h, [&] { return n - h->emptied.load(std::memory_order_acquire) < HOST_RING; }))
            return false;
        std::memcpy(h->data[n % HOST_RING], src + at, std::min(HOST_CHUNK, bytes - at));
        h->filled.store(n + 1, std::memory_order_release);
    }
    return true;
}

bool sd_rank_receive_add(float* data, size_t count) {
    auto* h = host_ring();
    if (h == nullptr)
        return false;
    static const bool unlinked = [&] {  // both sides hold the mapping by now
        return h->pid[1 - sd_rank_info().rank].load() != 0 && shm_unlink((std::string(sd_rank_info().shm) + "-host").c_str()) == 0;
    }();
    (void)unlinked;
    constexpr size_t per = HOST_CHUNK / sizeof(float);
    for (size_t at = 0; at < count; at += per) {
        const uint64_t n = h->emptied.load(std::memory_order_relaxed);
        if (!host_wait(h, [&] { return h->filled.load(std::memory_order_acquire) > n; }))
            return false;
        const float* src = reinterpret_cast<const float*>(h->data[n % HOST_RING]);
        const size_t m   = std::min(per, count - at);
        for (size_t i = 0; i < m; ++i)
            data[at + i] += src[i];
        h->emptied.store(n + 1, std::memory_order_release);
    }
    return true;
}
#else
bool sd_rank_attach() { return false; }
bool sd_rank_send(const void*, size_t) { return false; }
bool sd_rank_receive_add(float*, size_t) { return false; }
#endif
