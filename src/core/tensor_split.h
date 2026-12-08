#ifndef __SD_CORE_TENSOR_SPLIT_H__
#define __SD_CORE_TENSOR_SPLIT_H__

// Tensor parallelism (--split-mode <module>=tensor): one ggml meta device over the module's GPUs. Weights in its
// buffer type are sliced across the cards by sd_tensor_split_state(); graphs computed on its backend are split op by
// op and all-reduced where partial sums meet (ggml/src/ggml-backend-meta.cpp). Everything not named by a rule is
// mirrored (a full copy on every card).

#include <cstddef>
#include <vector>

#include "ggml-backend.h"

// User data for the meta device's split callback: how many cards share a split tensor, and the strategy.
//   tensor split (sequence = false): weights named by the rules are sliced across the cards, activations whole.
//   sequence split (--split-mode <module>=seq): weights whole on every card; the model splits its tokens between the
//   cards (sd_seq_split) and gathers them back where every card needs all of them (sd_seq_gather: attention K/V, the
//   output). Nothing is computed twice, and only K/V cross the PCIe link, in fp16.
struct SDTensorSplitContext {
    size_t n_devices = 0;
    bool sequence    = false;
};

// True for a backend made by sd_tensor_split_backend_init() with a sequence-split context.
bool sd_backend_is_sequence_split(ggml_backend_t backend);

// On a sequence-split backend: x split between the cards by tokens. x is contiguous with its tokens outermost: viewed
// as rows of nelements / n_tokens values, row t belongs to token t (e.g. an activation [features, tokens], or a RoPE
// table [..., tokens * heads] with the heads inner). Elsewhere: x unchanged.
ggml_tensor* sd_seq_split(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, int64_t n_tokens);

// On a sequence-split backend: x (split by sd_seq_split along its outermost axis) whole on every card again.
// Elsewhere: x unchanged.
ggml_tensor* sd_seq_gather(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x);

// Stage B, the video attention split by heads: opt-in with SD_TENSOR_SPLIT_ATTN=1 while its head selection (full Q/K
// transposes) costs more than it saves (Video/tensor-parallel-plan.md).
bool sd_tensor_split_attention_enabled();

// The meta device's split callback (ggml_backend_meta_get_split_state_t).
#ifndef SD_USE_UPSTREAM_GGML
ggml_backend_meta_split_state sd_tensor_split_state(const ggml_tensor* tensor, void* userdata);
#endif

// A meta backend's per-card backends (owned by it).
std::vector<ggml_backend_t> sd_tensor_split_card_backends(ggml_backend_t meta);

// A meta backend over devices, or nullptr. ctx must outlive the backend.
ggml_backend_t sd_tensor_split_backend_init(const std::vector<ggml_backend_dev_t>& devices, SDTensorSplitContext* ctx);

// Release this backend's split metadata and index buffers before freeing the backend.
void sd_tensor_split_release(ggml_backend_t backend);

// True for a backend made by sd_tensor_split_backend_init(): model code must not emit sd.cpp's fused extension ops
// for it (the meta backend cannot split an op it does not know).
bool sd_backend_is_tensor_split(ggml_backend_t backend);

// True for a buffer type of a meta device (a tensor-split backend's weights or compute buffers).
bool sd_buft_is_tensor_split(ggml_backend_buffer_type_t buft);

// A static I32 table 0..n-1 on a tensor-split backend, split across its cards like a column-split projection's
// outputs; cached per backend and n. nullptr for any other backend.
ggml_tensor* sd_tensor_split_feature_index(ggml_backend_t backend, int64_t n);

// On a tensor-split backend: x ([features, tokens, batch], mirrored) reduced to each card's share of the features,
// laid out as a column-split projection's output. Elsewhere: x unchanged.
ggml_tensor* sd_tensor_split_select_features(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x);

#endif
