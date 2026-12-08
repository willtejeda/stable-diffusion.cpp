#undef NDEBUG
#include "common/common.h"
#include "json.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static void test_request_values() {
    SDGenerationParams request;
    assert(!request.ref_max_side.has_value());
    assert(request.from_json_str("{\"ref_max_side\":8192}"));
    for (const char* bad : {"-1", "8193", "1.0", "true", "null", "\"768\"", "999999999999999999999"}) {
        assert(!request.from_json_str(std::string("{\"ref_max_side\":") + bad + "}"));
        assert(request.ref_max_side == 8192);
    }
    assert(request.from_json_str("{\"width\":1152}"));
    assert(request.ref_max_side == 8192);
    assert(request.from_json_str("{\"ref_max_side\":0}"));
    assert(request.ref_max_side == 0);

    for (const char* bad : {"-1", "8193", "1.0", "768junk", "999999999999999999999"}) {
        SDGenerationParams cli;
        const char* args[] = {"test", "--ref-max-side", bad};
        assert(!parse_options(3, args, {cli.get_options()}));
    }
    SDGenerationParams cli;
    const char* args[] = {"test", "--ref-max-side", "768"};
    assert(parse_options(3, args, {cli.get_options()}));
    assert(cli.ref_max_side == 768);

    SDOptPtr image_options(sd_img_gen_opt_create());
    SDOptPtr video_options(sd_vid_gen_opt_create());
    assert(sd_opt_set_int(image_options.get(), "ref_max_side", 0) == SD_STATUS_OK);
    assert(sd_opt_set_int(image_options.get(), "ref_max_side", 8192) == SD_STATUS_OK);
    assert(sd_opt_set_int(image_options.get(), "ref_max_side", -1) == SD_STATUS_OUT_OF_RANGE);
    assert(sd_opt_set_int(image_options.get(), "ref_max_side", 8193) == SD_STATUS_OUT_OF_RANGE);
    assert(sd_opt_set_int(video_options.get(), "ref_max_side", 768) != SD_STATUS_OK);
}

using DGLResult = std::unique_ptr<sd_dgl_result_t, decltype(&sd_dgl_result_free)>;

static DGLResult cap_image(sd_dgl_ctx_t* ctx, const sd_tensor_t* image, int cap, int alignment) {
    const auto source = "fn main(ref) { return {image = image::cap_reference(ref, max_side = " +
                        std::to_string(cap) + ", alignment = " + std::to_string(alignment) + ")} }";
    sd_dgl_input_t input{};
    input.name = "ref";
    input.kind = SD_DGL_INPUT_TENSOR;
    input.value.tensor = image;
    sd_dgl_result_t* result = nullptr;
    if (sd_dgl_run(ctx, source.c_str(), &input, 1, &result) != SD_STATUS_OK)
        return {nullptr, sd_dgl_result_free};
    return {result, sd_dgl_result_free};
}

static void test_reference_pixels(sd_dgl_ctx_t* ctx) {
    constexpr int64_t width = 765, height = 385, channels = 4;
    const int64_t shape[] = {channels, width, height};
    std::vector<uint8_t> bytes(width * height * channels);
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<uint8_t>(i % 251);
    std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> source(
        sd_tensor_create(SD_TENSOR_U8, 3, shape, bytes.data(), bytes.size()), sd_tensor_free);
    assert(source);

    // A reference already below the cap keeps every RGBA sample, including the
    // replicated right and bottom edges. Qwen Image 2.1 aligns to 32, not 16.
    for (const int alignment : {16, 32}) {
        auto result = cap_image(ctx, source.get(), 1024, alignment);
        assert(result);
        const auto* pixels = sd_dgl_result_tensor(result.get(), "image");
        constexpr int padded_width = 768;
        const auto padded_height = alignment == 16 ? 400 : 416;
        assert(sd_tensor_dim(pixels, 0) == channels);
        assert(sd_tensor_dim(pixels, 1) == padded_width);
        assert(sd_tensor_dim(pixels, 2) == padded_height);
        const auto* data = static_cast<const uint8_t*>(sd_tensor_data(pixels));
        for (int64_t y = 0; y < height; ++y) {
            const auto* row = data + y * padded_width * channels;
            const auto* original = bytes.data() + y * width * channels;
            assert(std::memcmp(row, original, width * channels) == 0);
            for (int64_t x = width; x < padded_width; ++x)
                assert(std::memcmp(row + x * channels, original + (width - 1) * channels, channels) == 0);
        }
        for (int64_t y = height; y < padded_height; ++y)
            assert(std::memcmp(data + y * padded_width * channels, data + (height - 1) * padded_width * channels,
                               padded_width * channels) == 0);
    }

    auto result = cap_image(ctx, source.get(), 767, 32);
    assert(result);
    const auto* pixels = sd_dgl_result_tensor(result.get(), "image");
    assert(sd_tensor_dim(pixels, 1) == 736);
    assert(sd_tensor_dim(pixels, 2) == 384);
    assert(std::memcmp(sd_tensor_data(source.get()), bytes.data(), bytes.size()) == 0);

    assert(!cap_image(ctx, source.get(), 31, 32));
    auto uncapped = cap_image(ctx, source.get(), 0, 32);
    assert(uncapped);
    const auto* full = sd_dgl_result_tensor(uncapped.get(), "image");
    assert(sd_tensor_dim(full, 1) == width && sd_tensor_dim(full, 2) == height);
    assert(std::memcmp(sd_tensor_data(full), bytes.data(), bytes.size()) == 0);
}

static void test_antialias_and_aspect_ratio(sd_dgl_ctx_t* ctx) {
    const int64_t shape[] = {1, 1200, 600};
    std::vector<uint8_t> stripes(1200 * 600);
    for (size_t i = 0; i < stripes.size(); ++i)
        stripes[i] = i % 2 ? 255 : 0;
    std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> source(
        sd_tensor_create(SD_TENSOR_U8, 3, shape, stripes.data(), stripes.size()), sd_tensor_free);
    assert(source);
    auto result = cap_image(ctx, source.get(), 383, 1);
    assert(result);
    const auto* pixels = sd_dgl_result_tensor(result.get(), "image");
    assert(sd_tensor_dim(pixels, 0) == 1);
    assert(sd_tensor_dim(pixels, 1) == 383);
    assert(sd_tensor_dim(pixels, 2) == 192);
    const auto* data = static_cast<const uint8_t*>(sd_tensor_data(pixels));
    for (int x = 10; x < 373; ++x)
        assert(std::abs(int(data[x]) - 128) <= 2);
}

static void test_transparent_edges(sd_dgl_ctx_t* ctx) {
    const int64_t shape[] = {4, 1200, 1};
    std::vector<uint8_t> stripes(4 * 1200);
    for (int i = 0; i < 1200; ++i) {
        stripes[4 * i]     = i % 2 ? 0 : 255;  // fully transparent red
        stripes[4 * i + 2] = i % 2 ? 255 : 0;  // opaque blue
        stripes[4 * i + 3] = i % 2 ? 255 : 0;
    }
    std::unique_ptr<sd_tensor_t, decltype(&sd_tensor_free)> source(
        sd_tensor_create(SD_TENSOR_U8, 3, shape, stripes.data(), stripes.size()), sd_tensor_free);
    assert(source);
    auto result = cap_image(ctx, source.get(), 383, 1);
    assert(result);
    const auto* pixels = sd_dgl_result_tensor(result.get(), "image");
    assert(sd_tensor_dim(pixels, 1) == 383 && sd_tensor_dim(pixels, 2) == 1);
    const auto* data = static_cast<const uint8_t*>(sd_tensor_data(pixels));
    for (int x = 10; x < 373; ++x) {
        assert(data[4 * x] == 0 && data[4 * x + 2] == 255);
        assert(std::abs(int(data[4 * x + 3]) - 128) <= 2);
    }
}

static void test_replay_metadata() {
    for (const int cap : {0, 767}) {
        const auto source = "var { ref_max_side = " + std::to_string(cap) + " }\n"
                            "fn main() { denoised = sample() }";
        const auto* info = sd_get_generation_metadata(source.c_str());
        assert(info);
        const auto metadata = nlohmann::json::parse(info);
        assert(metadata.at("ref_max_side") == cap);
    }
}

int main() {
    test_request_values();
    std::unique_ptr<sd_dgl_ctx_t, decltype(&sd_dgl_ctx_free)> ctx(sd_dgl_ctx_create_once(), sd_dgl_ctx_free);
    assert(ctx);
    test_reference_pixels(ctx.get());
    test_antialias_and_aspect_ratio(ctx.get());
    test_transparent_edges(ctx.get());
    test_replay_metadata();
}
