#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/models/breeze_tts/assets.h"
#include "engine/models/breeze_tts/tokenizer_text.h"

#include <memory>
#include <vector>

namespace engine::models::breeze_tts {

struct BreezeProjectedText {
    int64_t tokens = 0;
    std::vector<float> values;
};

// With a host_backend (a CPU backend), the weights stay in host memory: the
// embedding rows are looked up on the CPU and, for prompts of the device's
// offload batch size or more, the layers' matmuls run on the device with their
// weights copied over; shorter prompts run on the CPU.
class BreezeT5Gemma2TextEncoderRuntime {
public:
    BreezeT5Gemma2TextEncoderRuntime(
        std::shared_ptr<const BreezeTTSAssets> assets,
        engine::core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        engine::assets::TensorStorageType storage_type,
        ggml_backend_t host_backend = nullptr);
    ~BreezeT5Gemma2TextEncoderRuntime();

    BreezeProjectedText encode(const std::vector<int32_t> & input_ids);
    void release_runtime_graphs();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::breeze_tts
