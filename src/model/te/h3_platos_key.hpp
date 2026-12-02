#ifndef __SD_MODEL_TE_H3_PLATOS_KEY_HPP__
#define __SD_MODEL_TE_H3_PLATOS_KEY_HPP__

#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include "core/file_access.h"
#include "json.hpp"
#include "model/common/ggml_block.hpp"
#include "model_io/safetensors_io.h"

namespace LLM {
    // Hugging Face hidden_states indexes the embedding at zero and the final
    // normalized state at num_layers. sd.cpp uses num_layers+1 for that state.
    struct H3PlatosKeySpec {
        std::vector<int> taps;
        float lora_scale = 0.f;
        int rank = 0;
        bool forced_seg = false;

        static H3PlatosKeySpec load(const std::string& path, int num_layers) {
            sd::require_file_access(path, SD_DGL_FILE_READ_MODEL);
            std::vector<TensorStorage> entries;
            std::map<std::string, std::string> metadata;
            std::string error;
            if (!read_safetensors_file(path, entries, &error, &metadata))
                throw std::runtime_error("Cannot read Plato's Key metadata: " + error);
            const auto value = [&](const char* name) {
                const auto it = metadata.find(name);
                return it == metadata.end() ? std::string() : it->second;
            };
            const auto method = value("method");
            H3PlatosKeySpec spec;
            if (value("has_vision_proj") == "true")
                throw std::runtime_error("This H3 path requires a text-only Plato's Key, not a vision key");
            if (method == "ridge_joint_lora" && value("alignment") == "forced_qwen_seg") {
                spec.forced_seg = true;
                spec.taps = nlohmann::json::parse(value("donor_layers")).get<std::vector<int>>();
                spec.rank = std::stoi(value("lora_rank"));
                if (spec.taps.empty() || spec.rank <= 0)
                    throw std::runtime_error("Invalid Plato's Key LoRA metadata");
                spec.lora_scale = std::stof(value("lora_alpha")) / spec.rank;
                if (!std::isfinite(spec.lora_scale))
                    throw std::runtime_error("Invalid Plato's Key LoRA scale");
            } else if (method == "ridge" && value("align_mode") == "token_span" && value("donor_layer") == "-1") {
                spec.taps = {-1};
            } else {
                throw std::runtime_error("Unsupported Plato's Key method or token alignment");
            }
            for (auto& index : spec.taps) {
                if (index < 0)
                    index += num_layers + 1;
                if (index < 0 || index > num_layers)
                    throw std::runtime_error("Plato's Key tap is outside the donor encoder");
                if (index == num_layers)
                    ++index;
            }
            return spec;
        }
    };

    // Apply the low-rank residual to activations; never merge into the GGUF base.
    struct H3PlatosKey final : WeightAdapter {
        static constexpr auto prefix = "text_encoders.h3_pk.";
        H3PlatosKeySpec spec;
        std::map<std::string, ggml_tensor*> tensors;
        std::unordered_map<std::string, std::pair<ggml_tensor*, ggml_tensor*>> updates;

        H3PlatosKey(ggml_context* ctx, const String2TensorStorage& storage,
                   const std::map<std::string, ggml_tensor*>& donor, int width, H3PlatosKeySpec key)
            : spec(std::move(key)) {
            const int64_t in = width * static_cast<int64_t>(spec.taps.size());
            const auto add = [&](const std::string& name, int64_t x, int64_t y = 1) {
                const auto full_name = prefix + name;
                const auto it = storage.find(full_name);
                if (it == storage.end() || it->second.ne[0] != x || it->second.ne[1] != y ||
                    it->second.ne[2] != 1 || it->second.ne[3] != 1 ||
                    (it->second.type != GGML_TYPE_F16 && it->second.type != GGML_TYPE_F32))
                    throw std::runtime_error("Invalid or missing Plato's Key tensor: " + name);
                auto* tensor = ggml_new_tensor_2d(ctx, it->second.type, x, y);
                tensors.emplace(full_name, tensor);
                return tensor;
            };
            add("R", 5120, in);
            add("donor_mean", in);
            add("target_mean", 5120);
            add("scale", 1);
            add("token0_sink", 5120);

            const std::string lora_prefix = std::string(prefix) + "te_lora.";
            size_t lora_tensor_count = 0;
            for (const auto& [name, item] : storage) {
                if (!starts_with(name, lora_prefix))
                    continue;
                ++lora_tensor_count;
                if (!ends_with(name, ".lora_A"))
                    continue;
                const auto stem = name.substr(lora_prefix.size(), name.size() - lora_prefix.size() - 7);
                const auto layer = "text_encoders.llm.model." + stem + ".";
                const auto base = donor.find(layer + "weight");
                if (base == donor.end() || spec.rank == 0)
                    throw std::runtime_error("Plato's Key LoRA does not match donor layer: " + stem);
                auto* a = add("te_lora." + stem + ".lora_A", base->second->ne[0], spec.rank);
                auto* b = add("te_lora." + stem + ".lora_B", spec.rank, base->second->ne[1]);
                updates.emplace(layer, std::make_pair(a, b));
            }
            if (lora_tensor_count != updates.size() * 2 || (spec.rank != 0 && updates.empty()))
                throw std::runtime_error("Incomplete Plato's Key LoRA tensor pairs");
            LOG_INFO("H3 Plato's Key: %zu donor taps, %zu LoRA pairs", spec.taps.size(), updates.size());
        }

        ggml_tensor* patch_weight(GGMLRunnerContext*, ggml_tensor* w, const std::string&) override { return w; }

        ggml_tensor* forward_with_lora(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* w,
                                       ggml_tensor* b, const std::string& layer, ForwardParams params) override {
            if (params.op_type != ForwardParams::op_type_t::OP_LINEAR)
                throw std::runtime_error("Unexpected non-linear operation in Plato's Key text encoder");
            auto* y = ggml_ext_linear(ctx, x, w, b, params.linear.force_prec_f32, params.linear.scale);
            return add_lora_to_output(ctx, x, w, y, layer, params);
        }

        ggml_tensor* add_lora_to_output(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor*,
                                        ggml_tensor* y, const std::string& layer, ForwardParams) override {
            const auto it = updates.find(layer);
            if (it == updates.end())
                return y;
            auto* low = ggml_mul_mat(ctx->ggml_ctx, it->second.first, x);
            auto* delta = ggml_mul_mat(ctx->ggml_ctx, it->second.second, low);
            if (spec.lora_scale != 1.f)
                delta = ggml_scale(ctx->ggml_ctx, delta, spec.lora_scale);
            return ggml_add_inplace(ctx->ggml_ctx, y, delta);
        }

        size_t get_extra_graph_size() override { return updates.size() * 4; }

        ggml_tensor* param(const char* name) const { return tensors.at(std::string(prefix) + name); }

        ggml_tensor* project(ggml_context* ctx, ggml_tensor* hidden, ggml_tensor* gather) const {
            if (gather)
                hidden = ggml_get_rows(ctx, hidden, gather);
            auto* basis = ggml_cast(ctx, ggml_transpose(ctx, param("R")), GGML_TYPE_F32);
            auto* centered = ggml_sub(ctx, hidden, ggml_cast(ctx, param("donor_mean"), GGML_TYPE_F32));
            auto* projected = ggml_mul_mat(ctx, basis, centered);
            ggml_prec_set_acc(projected, GGML_PREC_F32);
            projected = ggml_mul(ctx, projected, param("scale"));
            projected = ggml_add(ctx, projected, ggml_cast(ctx, param("target_mean"), GGML_TYPE_F32));
            if (projected->ne[1] < 2)
                return projected;
            const auto channels = projected->ne[0];
            auto* first = ggml_view_1d(ctx, projected, channels, 0);
            auto* rest = ggml_view_2d(ctx, projected, channels, projected->ne[1] - 1, projected->nb[1], projected->nb[1]);
            // Fill the position only when RMS is strictly below the release threshold.
            auto* mean_sq = ggml_mean(ctx, ggml_sqr(ctx, first));
            auto* inject = ggml_step(ctx, ggml_scale_bias(ctx, mean_sq, -1.f, 2500.f));
            auto* keep = ggml_scale_bias(ctx, inject, -1.f, 1.f);
            auto* sink = ggml_cast(ctx, param("token0_sink"), GGML_TYPE_F32);
            first = ggml_add(ctx, ggml_mul(ctx, first, keep), ggml_mul(ctx, sink, inject));
            return ggml_concat(ctx, first, rest, 1);
        }
    };
}

#endif  // __SD_MODEL_TE_H3_PLATOS_KEY_HPP__
