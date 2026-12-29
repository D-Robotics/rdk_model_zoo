#pragma once
// RDK X5 BPU backend for the Qwen3.5 vision encoder.
// Enabled by MTMD_BPU_VIT=<a.bin>[,<b.bin>...]: each .bin is the encoder compiled for one fixed image size.
// Images are stretched to the compiled size with the closest aspect ratio. Anything that cannot run on the
// BPU (variable set but library or model missing, video frame pairs, ...) falls back to the CPU encoder.
#include <utility>
#include <vector>

struct mtmd_bpu_vit {
    // nullptr when disabled or when initialisation failed
    static mtmd_bpu_vit * get();

    // (width, height) to resize an image of this size to
    std::pair<int, int> pick_size(int w, int h) const;
    bool supports(int w, int h) const;

    // rgb: normalised float, interleaved [h][w][3]; out: [n_tokens][n_embd]
    bool encode(const float * rgb, int w, int h, int n_embd, std::vector<float> & out);

    struct impl;
    impl * p = nullptr;
};
