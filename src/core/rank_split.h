#ifndef __SD_CORE_RANK_SPLIT_H__
#define __SD_CORE_RANK_SPLIT_H__

// One clip on two cards as two cooperating processes ("ranks"), one card each. Both run the same program on the same
// inputs. The diffusion model keeps only its own share of the tokens (sd_rank_rows) and the ranks swap what every token
// needs, the attention keys and values and the final output, through pinned shared memory (sd_rank_gather).
//
// Unlike the sequence split over a meta device (tensor_split.h), each rank is an ordinary one-card run: weights can be
// streamed block by block, graphs cut into segments and LoRAs merged, so models whose weights do not fit twice still split.
//
//   SD_RANK="0/2" SD_RANK_SHM="/unique-name" sd-cli ...      and the same command with SD_RANK="1/2" on the other card

#include <cstddef>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

struct SDRankInfo {
    int rank  = 0;
    int count = 1;  // 1: a normal run
    const char* shm = nullptr;
    bool active() const { return count > 1; }
    // tokens [begin(r), begin(r + 1)) of n belong to rank r
    int64_t begin(int64_t n, int r) const { return n * r / count; }
};

const SDRankInfo& sd_rank_info();

// This rank's tokens of x: contiguous, tokens on its outermost axis (that axis may hold a fixed number of rows a token).
ggml_tensor* sd_rank_rows(ggml_context* ctx, ggml_tensor* x, int64_t n_tokens);

// The inverse: every rank's part of x along axis (-1: the outermost), in rank order. All ranks must reach their gathers in
// the same order.
ggml_tensor* sd_rank_gather(ggml_context* ctx, ggml_tensor* x, int64_t n_tokens, int axis = -1);

// Host data from rank 1 to rank 0 (the tiled decoder's canvases), through a second shared memory ring. Blocking; false when
// the other rank is gone, so that rank 0 can do the missing work itself.
bool sd_rank_attach();  // called with the first gather, so that each rank knows the other long before the decoder
bool sd_rank_send(const void* data, size_t bytes);
// Rank 0: adds the floats sent by rank 1 to `data`.
bool sd_rank_receive_add(float* data, size_t count);

#endif
