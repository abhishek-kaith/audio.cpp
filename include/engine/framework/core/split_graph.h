#pragma once

#include <ggml-backend.h>

#include <memory>
#include <string_view>
#include <vector>

namespace engine::core {

// Pinned host memory when the device offers it, else the host backend's own
// buffer type. The CPU reads either at the same speed; the device copies from
// pinned memory faster when it offloads an op on host weights.
ggml_backend_buffer_type_t host_weight_buffer_type(ggml_backend_t device_backend, ggml_backend_t host_backend);

// A graph whose ops on host weights run on the CPU and the rest on a device,
// through a ggml_backend_sched. The tensors a caller writes or reads between
// computes (the context's inputs, outputs and caches: tensors with no op, no
// view source and no storage yet) get fixed storage, host_tensors in host
// memory and the rest on the device. The scheduler allocates everything else
// once. The graph is split exactly once: ggml rewrites node sources to its own
// copies when it splits, so splitting it again would read freed copies.
class SplitGraph {
public:
    // With offload_batches, ops of the device's offload batch size (32 rows on
    // CUDA) or more on host weights run on the device, which copies those
    // weights over first; row lookups always stay on the CPU.
    SplitGraph(
        std::string_view trace_name,
        ggml_backend_t backend,
        ggml_backend_t host_backend,
        int threads,
        ggml_context * context,
        ggml_cgraph * graph,
        const std::vector<const ggml_tensor *> & host_tensors,
        bool offload_batches);
    ~SplitGraph();
    SplitGraph(const SplitGraph &) = delete;
    SplitGraph & operator=(const SplitGraph &) = delete;

    ggml_status compute(ggml_cgraph * graph) const;

private:
    struct BufferDeleter {
        void operator()(ggml_backend_buffer_t buffer) const noexcept;
    };
    struct SchedulerDeleter {
        void operator()(ggml_backend_sched_t sched) const noexcept;
    };

    ggml_backend_t host_backend_ = nullptr;
    int threads_ = 1;
    std::unique_ptr<ggml_backend_buffer, BufferDeleter> fixed_;
    std::unique_ptr<ggml_backend_buffer, BufferDeleter> host_fixed_;
    std::unique_ptr<ggml_backend_sched, SchedulerDeleter> sched_;
};

}  // namespace engine::core
