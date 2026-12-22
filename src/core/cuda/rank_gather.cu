// sd.rank_gather: the exchange between the two processes of a rank split (core/rank_split.h).
//
// Each rank owns one lane of pinned shared memory: a ring of chunks it fills from its card and the peer empties into the
// other card. Both directions run at once on their own streams (the card's two copy engines), so the time is one direction's.
#include "core/cuda/runtime.h"
#include "core/ggml_extensions.h"
#include "core/rank_split.h"

#if !defined(SD_CUDA_VENDOR_HIP) && !defined(SD_CUDA_VENDOR_MUSA) && defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>

namespace sd_cuda {
    namespace {
        constexpr size_t CHUNK    = size_t(8) << 20;
        constexpr uint64_t SLOTS  = 8;
        constexpr uint32_t MAGIC  = 0x53445232;  // "SDR2"
        constexpr size_t HEADER   = 8192;
        constexpr double GIVE_UP  = 1800;  // s without progress: the peer may still be loading weights

        struct alignas(64) Lane {
            alignas(64) std::atomic<uint64_t> filled;   // chunks written by the owner
            alignas(64) std::atomic<uint64_t> emptied;  // chunks the peer has copied out
            struct {
                uint64_t op, bytes;
            } head[SLOTS];
        };
        struct Shared {
            std::atomic<uint32_t> magic;
            std::atomic<uint32_t> failed;
            std::atomic<int32_t> pid[2];
            Lane lane[2];
        };
        static_assert(sizeof(Shared) <= HEADER, "header too large");

        struct Link {
            Shared* shared = nullptr;
            char* data[2]  = {};
            cudaStream_t up = nullptr, down = nullptr;
            cudaEvent_t start = nullptr, up_done[SLOTS] = {}, down_done[SLOTS] = {};
            uint64_t op = 0;
            double seconds = 0, bytes = 0;

            bool open(int device) {
                if (shared)
                    return true;
                const auto& r      = sd_rank_info();
                const size_t size  = HEADER + 2 * SLOTS * CHUNK;
                const auto begun   = std::chrono::steady_clock::now();
                int fd             = -1;
                if (r.rank == 0) {
                    fd = shm_open(r.shm, O_CREAT | O_EXCL | O_RDWR, 0600);
                    if (fd < 0 || ftruncate(fd, off_t(size)) != 0) {
                        std::fprintf(stderr, "rank 0: cannot create %s: errno %d\n", r.shm, errno);
                        return false;
                    }
                } else {
                    struct stat st = {};
                    while (fd < 0 || fstat(fd, &st) != 0 || size_t(st.st_size) < size) {
                        if (fd < 0)
                            fd = shm_open(r.shm, O_RDWR, 0600);
                        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count() > GIVE_UP)
                            return false;
                        usleep(20000);
                    }
                }
                void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (p == MAP_FAILED)
                    return false;
                auto* s = static_cast<Shared*>(p);  // a new shared memory object is all zeros
                if (r.rank == 0)
                    s->magic.store(MAGIC, std::memory_order_release);
                while (s->magic.load(std::memory_order_acquire) != MAGIC)
                    usleep(1000);
                s->pid[r.rank].store(int32_t(getpid()));
                for (int i = 0; i < 2; ++i)
                    data[i] = static_cast<char*>(p) + HEADER + size_t(i) * SLOTS * CHUNK;
                if (cudaHostRegister(data[0], 2 * SLOTS * CHUNK, cudaHostRegisterDefault) != cudaSuccess)
                    return false;
                // both ranks hold the mapping: the name can go
                if (r.rank == 1)
                    shm_unlink(r.shm);
                bool ok = cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking) == cudaSuccess &&
                          cudaStreamCreateWithFlags(&down, cudaStreamNonBlocking) == cudaSuccess &&
                          cudaEventCreateWithFlags(&start, cudaEventDisableTiming) == cudaSuccess;
                for (uint64_t i = 0; i < SLOTS && ok; ++i)
                    ok = cudaEventCreateWithFlags(&up_done[i], cudaEventDisableTiming) == cudaSuccess &&
                         cudaEventCreateWithFlags(&down_done[i], cudaEventDisableTiming) == cudaSuccess;
                if (ok)
                    shared = s;
                (void)device;
                return ok && sd_rank_attach();
            }
        };

        Link g_link;
        std::mutex g_mutex;

        bool gather_supports(ggml_backend_dev_t, const ggml_tensor* dst, void*) {
            SDRankGatherParams params;
            return sd_ggml_rank_gather_describe(dst, &params);
        }

        ggml_status gather_execute(const ggml_ext_execution_context* execution, ggml_tensor* const* nodes, int, void*, void*) {
            ggml_ext_gpu_context context;
            auto* dst = nodes[0];
            SDRankGatherParams params;
            if (!cuda_context(execution->backend, &context) || !sd_ggml_rank_gather_describe(dst, &params))
                return GGML_STATUS_FAILED;
            std::lock_guard<std::mutex> lock(g_mutex);
            auto& l = g_link;
            if (!l.open(context.device))
                return GGML_STATUS_FAILED;
            const auto begun  = std::chrono::steady_clock::now();
            const auto& r     = sd_rank_info();
            const auto main   = static_cast<cudaStream_t>(context.stream);
            const auto* src   = dst->src[0];
            const int me = r.rank, peer = 1 - r.rank;

            // src and dst are contiguous; along the gathered axis each of the `blocks` outer blocks holds the ranks in order
            size_t row = ggml_type_size(dst->type), blocks = 1;
            for (int d = 0; d < params.axis; ++d)
                row *= size_t(dst->ne[d]);
            for (int d = params.axis + 1; d < GGML_MAX_DIMS; ++d)
                blocks *= size_t(dst->ne[d]);
            row *= size_t(dst->ne[params.axis] / params.n_tokens);  // bytes of one token inside one block
            const size_t stride = row * size_t(params.n_tokens);
            const auto part     = [&](int rank) { return row * size_t(r.begin(params.n_tokens, rank + 1) - r.begin(params.n_tokens, rank)); };
            const auto offset   = [&](int rank) { return row * size_t(r.begin(params.n_tokens, rank)); };
            char* out           = static_cast<char*>(dst->data);
            const char* in      = static_cast<const char*>(src->data);

            bool ok = cudaMemcpy2DAsync(out + offset(me), stride, in, part(me), part(me), blocks, cudaMemcpyDeviceToDevice, main) == cudaSuccess &&
                      cudaEventRecord(l.start, main) == cudaSuccess && cudaStreamWaitEvent(l.up, l.start, 0) == cudaSuccess &&
                      cudaStreamWaitEvent(l.down, l.start, 0) == cudaSuccess;

            const uint64_t op       = ++l.op;
            const size_t up_bytes   = part(me) * blocks, down_bytes = part(peer) * blocks;
            const uint64_t n_up     = (up_bytes + CHUNK - 1) / CHUNK, n_down = (down_bytes + CHUNK - 1) / CHUNK;
            auto& mine              = l.shared->lane[me];
            auto& theirs            = l.shared->lane[peer];
            const uint64_t up0      = mine.filled.load(std::memory_order_relaxed);
            const uint64_t down0    = theirs.emptied.load(std::memory_order_relaxed);
            uint64_t sent = 0, posted = 0, taken = 0, freed = 0;
            auto last               = begun;
            unsigned idle           = 0;
            while (ok && (posted < n_up || freed < n_down)) {
                bool moved = false;
                if (sent < n_up && up0 + sent - mine.emptied.load(std::memory_order_acquire) < SLOTS && sent - posted < SLOTS) {
                    const uint64_t slot = (up0 + sent) % SLOTS;
                    const size_t bytes  = std::min(CHUNK, up_bytes - size_t(sent) * CHUNK);
                    mine.head[slot]     = {op, bytes};
                    ok                  = cudaMemcpyAsync(l.data[me] + slot * CHUNK, in + size_t(sent) * CHUNK, bytes, cudaMemcpyDeviceToHost, l.up) == cudaSuccess &&
                         cudaEventRecord(l.up_done[slot], l.up) == cudaSuccess;
                    ++sent;
                    moved = true;
                }
                if (ok && posted < sent) {
                    const auto state = cudaEventQuery(l.up_done[(up0 + posted) % SLOTS]);
                    if (state == cudaSuccess) {
                        mine.filled.store(up0 + ++posted, std::memory_order_release);
                        moved = true;
                    } else if (state != cudaErrorNotReady) {
                        ok = false;
                    }
                }
                if (ok && taken < n_down && theirs.filled.load(std::memory_order_acquire) > down0 + taken) {
                    const uint64_t slot = (down0 + taken) % SLOTS;
                    const size_t bytes  = std::min(CHUNK, down_bytes - size_t(taken) * CHUNK);
                    if (theirs.head[slot].op != op || theirs.head[slot].bytes != bytes) {
                        std::fprintf(stderr, "rank %d: gather %llu does not match the peer's %llu: the ranks ran different graphs\n", me,
                                     (unsigned long long)op, (unsigned long long)theirs.head[slot].op);
                        ok = false;
                        break;
                    }
                    size_t at = size_t(taken) * CHUNK;  // position in the peer's packed stream
                    const char* host = l.data[peer] + slot * CHUNK;
                    for (size_t left = bytes; left > 0 && ok;) {
                        const size_t inside = at % part(peer), n = std::min(left, part(peer) - inside);
                        ok = cudaMemcpyAsync(out + at / part(peer) * stride + offset(peer) + inside, host, n, cudaMemcpyHostToDevice, l.down) == cudaSuccess;
                        at += n, host += n, left -= n;
                    }
                    ok = ok && cudaEventRecord(l.down_done[slot], l.down) == cudaSuccess;
                    ++taken;
                    moved = true;
                }
                if (ok && freed < taken) {
                    const auto state = cudaEventQuery(l.down_done[(down0 + freed) % SLOTS]);
                    if (state == cudaSuccess) {
                        theirs.emptied.store(down0 + ++freed, std::memory_order_release);
                        moved = true;
                    } else if (state != cudaErrorNotReady) {
                        ok = false;
                    }
                }
                if (moved) {
                    idle = 0;
                    continue;
                }
                if (++idle % 64 == 0)
                    sched_yield();
                if (idle % 65536 == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (idle == 65536)
                        last = now;
                    const int32_t pid = l.shared->pid[peer].load();
                    if (l.shared->failed.load() || (pid != 0 && kill(pid, 0) != 0 && errno == ESRCH) ||
                        std::chrono::duration<double>(now - last).count() > GIVE_UP) {
                        std::fprintf(stderr, "rank %d: the other rank stopped during gather %llu\n", me, (unsigned long long)op);
                        ok = false;
                    }
                }
            }
            if (!ok) {
                l.shared->failed.store(1);
                return GGML_STATUS_FAILED;
            }
            l.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count();
            l.bytes += double(up_bytes + down_bytes);
            static const bool log = std::getenv("SD_RANK_LOG") != nullptr;
            if (log && op % 50 == 0)
                std::fprintf(stderr, "rank %d: %llu gathers, %.2f GB, %.2f s in them (waiting for this card's own work included)\n", me,
                             (unsigned long long)op, l.bytes / 1e9, l.seconds);
            return GGML_STATUS_SUCCESS;
        }
    }

    void register_rank_gather(ggml_backend_dev_t device) {
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.rank_gather.cuda.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_rank_gather_op();
        desc.priority             = 100;
        desc.supports             = gather_supports;
        desc.execute              = gather_execute;
        // flags 0: the exchange is host work and must run at every execution, never from a captured graph
        GGML_ASSERT(ggml_ext_register_kernel_ex(device, &desc, 0));
    }
}
#else
namespace SD_CUDA_NAMESPACE {
    void register_rank_gather(ggml_backend_dev_t) {}
}
#endif
