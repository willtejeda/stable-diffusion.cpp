#ifndef __SD_MODEL_DIFFUSION_FLUX3_HPP__
#define __SD_MODEL_DIFFUSION_FLUX3_HPP__

#include <array>

#include "core/pe_cache.h"
#include "model/diffusion/flux.hpp"

namespace Flux3 {

    struct Flux3Config {
        int64_t hidden_size = 3072;
        int64_t context_dim = 20480;
        int64_t channels    = 128;
        int64_t mlp_dim     = 9216;
        int heads           = 24;
        int depth           = 5;
        int single_depth    = 28;
        bool flow_map       = false;
        bool fused_qkv      = false;

        static Flux3Config detect_from_weights(const String2TensorStorage& tensors, const std::string& prefix) {
            Flux3Config config;
            int depth = 0, single_depth = 0;
            bool detected = false;
            for (const auto& [name, tensor] : tensors) {
                if (!starts_with(name, prefix + ".")) {
                    continue;
                }
                std::string key = name.substr(prefix.size() + 1);
                if (key == "txt_in.weight") {
                    detected           = true;
                    config.context_dim = tensor.logical_ne0();
                    config.hidden_size = tensor.ne[1];
                } else if (key == "emb_in.image.weight") {
                    config.channels = tensor.logical_ne0();
                } else if (key == "single_blocks.0.mlp_out.weight") {
                    config.mlp_dim = tensor.logical_ne0();
                } else if (key == "single_blocks.0.qkv.weight") {
                    config.fused_qkv = true;
                } else if (key == "ref_time_in.in_layer.weight") {
                    config.flow_map = true;
                }
                if (starts_with(key, "txt_mode_blocks.")) {
                    depth = std::max(depth, atoi(key.substr(16).c_str()) + 1);
                }
                if (starts_with(key, "single_blocks.")) {
                    single_depth = std::max(single_depth, atoi(key.substr(14).c_str()) + 1);
                }
            }
            if (depth > 0)
                config.depth = depth;
            if (single_depth > 0)
                config.single_depth = single_depth;
            config.heads = static_cast<int>(config.hidden_size / 128);
            if (detected) {
                LOG_VERBOSE("flux3: hidden_size = %" PRId64 ", context_dim = %" PRId64 ", depth = %d, single_depth = %d, flow_map = %s",
                            config.hidden_size, config.context_dim, config.depth, config.single_depth, config.flow_map ? "true" : "false");
            }
            return config;
        }
    };

    static ggml_tensor* token_slice(ggml_context* ctx, ggml_tensor* x, int64_t start, int64_t length) {
        return ggml_view_3d(ctx, x, x->ne[0], length, x->ne[2], x->nb[1], x->nb[2], start * x->nb[1]);
    }

    struct Block : public GGMLBlock {
        int heads;
        bool fused_qkv;

        Block(const Flux3Config& config)
            : heads(config.heads), fused_qkv(config.fused_qkv) {
            if (fused_qkv) {
                blocks["qkv"] = std::make_shared<Linear>(config.hidden_size, 3 * config.hidden_size, false);
            } else {
                for (const auto* name : {"q_proj", "k_proj", "v_proj"}) {
                    blocks[name] = std::make_shared<Linear>(config.hidden_size, config.hidden_size, false);
                }
            }
            blocks["attn_out"] = std::make_shared<Linear>(config.hidden_size, config.hidden_size, false);
            blocks["mlp_in"]   = std::make_shared<Linear>(config.hidden_size, 2 * config.mlp_dim, false);
            blocks["mlp_out"]  = std::make_shared<Linear>(config.mlp_dim, config.hidden_size, false);
            blocks["norm"]     = std::make_shared<Flux::QKNorm>(config.hidden_size / heads);
        }

        ggml_tensor* linear(GGMLRunnerContext* ctx, const std::string& name, ggml_tensor* x) {
            return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, x);
        }

        std::array<ggml_tensor*, 3> project_qkv(GGMLRunnerContext* ctx, ggml_tensor* x) {
            auto gc = ctx->ggml_ctx;
            const int64_t head_dim = x->ne[0] / heads;
            if (fused_qkv) {
                auto qkv = linear(ctx, "qkv", x);
                auto select = [&](int i) {
                    return ggml_view_4d(gc, qkv, head_dim, heads, qkv->ne[1], qkv->ne[2],
                                        head_dim * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * x->ne[0] * qkv->nb[0]);
                };
                return {select(0), select(1), select(2)};
            }
            auto reshape = [&](ggml_tensor* projected) {
                return ggml_reshape_4d(gc, projected, head_dim, heads, projected->ne[1], projected->ne[2]);
            };
            return {reshape(linear(ctx, "q_proj", x)), reshape(linear(ctx, "k_proj", x)), reshape(linear(ctx, "v_proj", x))};
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::vector<Flux::ModulationOut>& mods, const std::vector<int64_t>& lengths) {
            auto gc            = ctx->ggml_ctx;
            ggml_tensor* x_mod = nullptr;
            int64_t offset     = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                auto part = token_slice(gc, x, offset, lengths[i]);
                part      = Flux::modulate(ctx, ggml_norm(gc, part, 1e-6f), mods[i].shift, mods[i].scale);
                x_mod     = x_mod ? ggml_concat(gc, x_mod, part, 1) : part;
                offset += lengths[i];
            }
            auto [q, k, v] = project_qkv(ctx, x_mod);
            auto norm        = std::dynamic_pointer_cast<Flux::QKNorm>(blocks["norm"]);
            q                = norm->query_norm(ctx, q);
            k                = norm->key_norm(ctx, k);
            auto attn        = Rope::attention(ctx, q, k, v, pe, nullptr);
            auto mlp         = ggml_ext_silu_act(ctx, linear(ctx, "mlp_in", x_mod));
            auto update      = ggml_add(gc, linear(ctx, "attn_out", attn), linear(ctx, "mlp_out", mlp));
            ggml_tensor* out = nullptr;
            offset           = 0;
            for (size_t i = 0; i < lengths.size(); ++i) {
                auto part = ggml_mul(gc, token_slice(gc, update, offset, lengths[i]), mods[i].gate);
                part      = ggml_add(gc, token_slice(gc, x, offset, lengths[i]), part);
                out       = out ? ggml_concat(gc, out, part, 1) : part;
                offset += lengths[i];
            }
            return out;
        }

        std::pair<ggml_tensor*, ggml_tensor*> forward_sequence(
            GGMLRunnerContext* ctx, ggml_tensor* image, ggml_tensor* text,
            const Flux::ModulationOut& image_mod, const Flux::ModulationOut& text_mod,
            ggml_tensor* local_image_pe, ggml_tensor* image_pe, ggml_tensor* text_pe) {
            auto gc = ctx->ggml_ctx;
            struct Stream {
                ggml_tensor *x, *modulated, *q, *k, *v;
            };
            auto norm = std::dynamic_pointer_cast<Flux::QKNorm>(blocks["norm"]);
            auto prepare = [&](ggml_tensor* x, const Flux::ModulationOut& mod) {
                auto xm = Flux::modulate(ctx, ggml_norm(gc, x, 1e-6f), mod.shift, mod.scale);
                auto [q, k, v] = project_qkv(ctx, xm);
                return Stream{x, xm, norm->query_norm(ctx, q), norm->key_norm(ctx, k), v};
            };
            auto image_stream = prepare(image, image_mod);
            auto image_k = ggml_cast(gc, sd_seq_gather(gc, ctx->backend, ggml_cast(gc, image_stream.k, GGML_TYPE_F16)), GGML_TYPE_F32);
            auto image_v = sd_seq_gather(gc, ctx->backend, ggml_cast(gc, image_stream.v, GGML_TYPE_F16));
            const bool scale_kv = ctx->attn_scale > 0.f && ctx->attn_scale != 1.f;
            if (scale_kv) {
                image_v = ggml_cast(gc, image_v, GGML_TYPE_F32);
            }
            auto image_q = Rope::apply_rope(ctx, image_stream.q, local_image_pe);
            image_k = Rope::apply_rope(ctx, image_k, image_pe);
            ggml_tensor* keys = image_k;
            ggml_tensor* values = image_v;
            Stream text_stream{};
            ggml_tensor* text_q = nullptr;
            if (text) {
                text_stream = prepare(text, text_mod);
                text_q = Rope::apply_rope(ctx, text_stream.q, text_pe);
                auto text_k = Rope::apply_rope(ctx, text_stream.k, text_pe);
                keys = ggml_concat(gc, image_k, text_k, 1);
                auto text_v = scale_kv ? text_stream.v : ggml_cast(gc, text_stream.v, GGML_TYPE_F16);
                values = ggml_concat(gc, image_v, text_v, 2);
            }
            auto finish = [&](const Stream& stream, ggml_tensor* q, const Flux::ModulationOut& mod) {
                auto attn = ggml_ext_attention_ext(ctx, q, keys, values, heads, nullptr, true, ctx->attn_type);
                auto mlp = ggml_ext_silu_act(ctx, linear(ctx, "mlp_in", stream.modulated));
                auto update = ggml_add(gc, linear(ctx, "attn_out", attn), linear(ctx, "mlp_out", mlp));
                return ggml_add(gc, stream.x, ggml_mul(gc, update, mod.gate));
            };
            auto image_out = finish(image_stream, image_q, image_mod);
            auto text_out = text ? finish(text_stream, text_q, text_mod) : nullptr;
            return {image_out, text_out};
        }
    };

    struct Model : public GGMLBlock {
        Flux3Config config;

        Model(const Flux3Config& config)
            : config(config) {
            blocks["txt_in"]  = std::make_shared<Linear>(config.context_dim, config.hidden_size, false);
            blocks["time_in"] = std::make_shared<Flux::MLPEmbedder>(256, config.hidden_size, false);
            if (config.flow_map) {
                blocks["ref_time_in"] = std::make_shared<Flux::MLPEmbedder>(256, config.hidden_size, false);
            }
            for (const std::string mode : {"image", "image_cond", "txt"}) {
                blocks["early_stream_modulations." + mode]  = std::make_shared<Flux::Modulation>(config.hidden_size, false, false);
                blocks["single_stream_modulations." + mode] = std::make_shared<Flux::Modulation>(config.hidden_size, false, false);
                const std::string base                      = mode == "txt" ? "txt_mode_blocks." : "content_mode_blocks." + mode + ".";
                for (int i = 0; i < config.depth; ++i) {
                    blocks[base + std::to_string(i)] = std::make_shared<Block>(config);
                }
                if (mode != "txt") {
                    blocks["emb_in." + mode] = std::make_shared<Linear>(config.channels, config.hidden_size, false);
                }
            }
            for (int i = 0; i < config.single_depth; ++i) {
                blocks["single_blocks." + std::to_string(i)] = std::make_shared<Block>(config);
            }
            blocks["final_layer.image"] = std::make_shared<Flux::LastLayer>(config.hidden_size, 1, config.channels, false, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* image, ggml_tensor* text, ggml_tensor* reference, ggml_tensor* timestep, ggml_tensor* zero, ggml_tensor* target, ggml_tensor* pe) {
            auto gc             = ctx->ggml_ctx;
            const int64_t width = image->ne[0], height = image->ne[1];
            auto time_in   = std::dynamic_pointer_cast<Flux::MLPEmbedder>(blocks["time_in"]);
            auto image_vec = time_in->forward(ctx, ggml_ext_timestep_embedding(ctx, timestep, 256, 10000, 1000.f));
            auto clean_vec = time_in->forward(ctx, ggml_ext_timestep_embedding(ctx, zero, 256, 10000, 1000.f));
            if (config.flow_map) {
                auto ref_time = std::dynamic_pointer_cast<Flux::MLPEmbedder>(blocks["ref_time_in"]);
                auto ref_vec  = ref_time->forward(ctx, ggml_ext_timestep_embedding(ctx, target, 256, 10000, 1000.f));
                image_vec     = ggml_add(gc, image_vec, ref_vec);
                clean_vec     = ggml_add(gc, clean_vec, ref_vec);
            }
            // Keep reference-image edits on the whole-token path. A mirrored
            // text suffix cannot be concatenated onto split image activations.
            if (!reference && sd_backend_is_sequence_split(ctx->backend) &&
                image->ne[3] == 1 && text->ne[2] == 1 && width * height >= 2) {
                const int64_t tokens = width * height;
                auto image_pe = ggml_ext_slice(ctx, pe, 3, 0, tokens, false);
                auto text_pe = ggml_ext_slice(ctx, pe, 3, tokens, pe->ne[3], false);
                auto local_pe = sd_seq_split(gc, ctx->backend, image_pe, tokens);
                auto img = std::dynamic_pointer_cast<Linear>(blocks["emb_in.image"])->forward(ctx, DiT::patchify(ctx, image, 1, 1));
                auto txt = std::dynamic_pointer_cast<Linear>(blocks["txt_in"])->forward(ctx, text);
                img = sd_seq_split(gc, ctx->backend, img, tokens);
                auto modulation = [&](const std::string& stage, const std::string& mode, ggml_tensor* vec) {
                    return std::dynamic_pointer_cast<Flux::Modulation>(blocks[stage + "." + mode])->forward(ctx, vec)[0];
                };
                auto image_early = modulation("early_stream_modulations", "image", image_vec);
                auto text_early = modulation("early_stream_modulations", "txt", clean_vec);
                for (int i = 0; i < config.depth; ++i) {
                    img = std::dynamic_pointer_cast<Block>(blocks["content_mode_blocks.image." + std::to_string(i)])->forward_sequence(
                        ctx, img, nullptr, image_early, text_early, local_pe, image_pe, nullptr).first;
                    txt = std::dynamic_pointer_cast<Block>(blocks["txt_mode_blocks." + std::to_string(i)])->forward(
                        ctx, txt, text_pe, {text_early}, {txt->ne[1]});
                }
                auto image_mod = modulation("single_stream_modulations", "image", image_vec);
                auto text_mod = modulation("single_stream_modulations", "txt", clean_vec);
                for (int i = 0; i < config.single_depth; ++i) {
                    auto out = std::dynamic_pointer_cast<Block>(blocks["single_blocks." + std::to_string(i)])->forward_sequence(
                        ctx, img, txt, image_mod, text_mod, local_pe, image_pe, text_pe);
                    img = out.first;
                    txt = out.second;
                }
                auto out = std::dynamic_pointer_cast<Flux::LastLayer>(blocks["final_layer.image"])->forward(ctx, img, image_vec);
                out = sd_seq_gather(gc, ctx->backend, out);
                return DiT::unpatchify(ctx, out, height, width, 1, 1);
            }
            std::vector<std::string> modes{"image"};
            std::vector<ggml_tensor*> inputs{DiT::patchify(ctx, image, 1, 1)};
            if (reference) {
                modes.push_back("image_cond");
                inputs.push_back(reference);
            }
            modes.push_back("txt");
            inputs.push_back(text);
            std::vector<Flux::ModulationOut> single_mods;
            std::vector<int64_t> lengths;
            ggml_tensor* joint = nullptr;
            int64_t offset     = 0;
            for (size_t m = 0; m < modes.size(); ++m) {
                const auto& mode = modes[m];
                auto vec         = m == 0 ? image_vec : clean_vec;
                auto early       = std::dynamic_pointer_cast<Flux::Modulation>(blocks["early_stream_modulations." + mode])->forward(ctx, vec)[0];
                single_mods.push_back(std::dynamic_pointer_cast<Flux::Modulation>(blocks["single_stream_modulations." + mode])->forward(ctx, vec)[0]);
                lengths.push_back(inputs[m]->ne[1]);
                auto h                 = std::dynamic_pointer_cast<Linear>(blocks[mode == "txt" ? "txt_in" : "emb_in." + mode])->forward(ctx, inputs[m]);
                auto mode_pe           = ggml_view_4d(gc, pe, 2, 2, 64, lengths.back(), pe->nb[1], pe->nb[2], pe->nb[3], offset * pe->nb[3]);
                const std::string base = mode == "txt" ? "txt_mode_blocks." : "content_mode_blocks." + mode + ".";
                for (int i = 0; i < config.depth; ++i) {
                    h = std::dynamic_pointer_cast<Block>(blocks[base + std::to_string(i)])->forward(ctx, h, mode_pe, {early}, {lengths.back()});
                    if (i + 1 < config.depth) {
                        sd::ggml_graph_cut::mark_graph_cut(h, "flux3." + base + std::to_string(i), "h");
                    }
                }
                joint = joint ? ggml_concat(gc, joint, h, 1) : h;
                sd::ggml_graph_cut::mark_graph_cut(joint, "flux3." + base + "joint", "joint");
                offset += lengths.back();
            }
            for (int i = 0; i < config.single_depth; ++i) {
                joint = std::dynamic_pointer_cast<Block>(blocks["single_blocks." + std::to_string(i)])->forward(ctx, joint, pe, single_mods, lengths);
                sd::ggml_graph_cut::mark_graph_cut(joint, "flux3.single_blocks." + std::to_string(i), "joint");
            }
            auto out = std::dynamic_pointer_cast<Flux::LastLayer>(blocks["final_layer.image"])->forward(ctx, token_slice(gc, joint, 0, lengths[0]), image_vec);
            return DiT::unpatchify(ctx, out, height, width, 1, 1);
        }
    };

    struct Flux3Runner : public DiffusionModelRunner {
        sd::PECache pe_cache_;
        Flux3Config config;
        Model model;
        sd::Tensor<float> zero = sd::Tensor<float>::zeros({1});

        Flux3Runner(ggml_backend_t backend, const String2TensorStorage& tensors, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager),
              config(Flux3Config::detect_from_weights(tensors, prefix)),
              model(config) {
            model.init(params_ctx, tensors, prefix);
        }

        std::string get_desc() override { return "flux3"; }
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& params) override {
            if (params.ref_latents && params.ref_latents->size() > 10) {
                LOG_ERROR("FLUX.3 supports at most 10 reference images");
                return {};
            }
            const auto* extra = diffusion_extra_as<Flux3DiffusionExtra>(params);
            GGML_ASSERT(params.x && params.context && params.timesteps);
            GGML_ASSERT(!config.flow_map || extra->target_timestep);
            auto get_graph = [&]() {
                auto gf         = new_graph_custom(FLUX_GRAPH_SIZE);
                auto runner_ctx = get_context();
                auto x          = make_input(*params.x);
                auto text       = make_input(*params.context);
                GGML_ASSERT(x->ne[3] == 1 && text->ne[2] == 1);
                std::vector<ggml_tensor*> refs;
                ggml_tensor* references = nullptr;
                if (params.ref_latents) {
                    for (const auto& ref : *params.ref_latents) {
                        auto r = make_input(ref);
                        refs.push_back(r);
                        r          = DiT::patchify(&runner_ctx, r, 1, 1);
                        references = references ? ggml_concat(compute_ctx, references, r, 1) : r;
                    }
                }
                sd::PECacheKey pe_key("flux3.pe");
                pe_key.add_shape(x).add_shape(text).add_shapes(refs).add(circular_x_enabled).add(circular_y_enabled);
                auto pe  = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                    Rope::Embedding embedding;
                    auto append_image = [&](int64_t w, int64_t h, float index) {
                        embedding.positions.append_image(static_cast<int>(h), static_cast<int>(w), 1, 0.5f, 0.5f);
                        for (int64_t y = 0; y < h; ++y) {
                            for (int64_t x = 0; x < w; ++x) {
                                embedding.ids.push_back({0.f, y * 0.5f, x * 0.5f, index});
                            }
                        }
                    };
                    append_image(x->ne[0], x->ne[1], 0.f);
                    for (size_t i = 0; i < refs.size(); ++i) {
                        append_image(refs[i]->ne[0], refs[i]->ne[1], -float(i + 1));
                    }
                    for (int64_t i = 0; i < text->ne[1]; ++i) {
                        embedding.ids.push_back({0.f, 0.f, 0.f, static_cast<float>(i)});
                    }
                    embedding.positions.append_tokens(text->ne[1]);
                    embedding.values     = Rope::embed_nd(embedding.ids, 1, 10000.f, {32, 32, 32, 32}, embedding.layout, &embedding.frequencies);
                    auto values          = finish_rope_pe(std::move(embedding));
                    const int64_t tokens = static_cast<int64_t>(values.size() / 256);
                    return sd::Tensor<float>({2, 2, 64, tokens}, std::move(values));
                }));
                auto out = model.forward(&runner_ctx, x, text, references, make_input(*params.timesteps), make_input(zero),
                                         config.flow_map ? make_input(*extra->target_timestep) : nullptr, pe);
                ggml_build_forward_expand(gf, out);
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(get_graph, n_threads, false), params.x->dim());
        }
    };

}  // namespace Flux3

#endif  // __SD_MODEL_DIFFUSION_FLUX3_HPP__
