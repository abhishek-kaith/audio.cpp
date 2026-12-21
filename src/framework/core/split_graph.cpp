#include "engine/framework/core/split_graph.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace engine::core {
namespace {

ggml_backend_buffer_t allocate_fixed_tensors(ggml_backend_buffer_type_t type, const std::vector<ggml_tensor *> & tensors) {
    if (tensors.empty()) {
        return nullptr;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    size_t bytes = alignment;
    for (const ggml_tensor * tensor : tensors) {
        bytes += GGML_PAD(ggml_backend_buft_get_alloc_size(type, tensor), alignment);
    }
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(type, bytes);
    if (buffer == nullptr) {
        throw std::runtime_error("failed to allocate split graph fixed tensors");
    }
    ggml_tallocr allocator = ggml_tallocr_new(buffer);
    for (ggml_tensor * tensor : tensors) {
        if (ggml_tallocr_alloc(&allocator, tensor) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            throw std::runtime_error("failed to place a split graph fixed tensor");
        }
    }
    return buffer;
}

// Room for every tensor the graph touches; ggml sizes several of the
// scheduler's arrays from this, so the 65536-node graph capacity would cost
// gigabytes of address space per scheduler.
size_t scheduler_graph_size(ggml_cgraph * graph) {
    std::unordered_set<const ggml_tensor *> tensors;
    const auto insert = [&tensors](const ggml_tensor * tensor) {
        if (tensor != nullptr) {
            tensors.insert(tensor);
            if (tensor->view_src != nullptr) {
                tensors.insert(tensor->view_src);
            }
        }
    };
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        insert(node);
        for (const ggml_tensor * source : node->src) {
            insert(source);
        }
    }
    return std::max<size_t>(GGML_DEFAULT_GRAPH_SIZE, 2 * tensors.size());
}

}  // namespace

ggml_backend_buffer_type_t host_weight_buffer_type(ggml_backend_t device_backend, ggml_backend_t host_backend) {
    ggml_backend_dev_t device = ggml_backend_get_device(device_backend);
    ggml_backend_buffer_type_t pinned = device != nullptr ? ggml_backend_dev_host_buffer_type(device) : nullptr;
    return pinned != nullptr ? pinned : ggml_backend_get_default_buffer_type(host_backend);
}

void SplitGraph::BufferDeleter::operator()(ggml_backend_buffer_t buffer) const noexcept {
    ggml_backend_buffer_free(buffer);
}

void SplitGraph::SchedulerDeleter::operator()(ggml_backend_sched_t sched) const noexcept {
    ggml_backend_sched_free(sched);
}

SplitGraph::SplitGraph(
    std::string_view trace_name,
    ggml_backend_t backend,
    ggml_backend_t host_backend,
    int threads,
    ggml_context * context,
    ggml_cgraph * graph,
    const std::vector<const ggml_tensor *> & host_tensors,
    bool offload_batches)
    : host_backend_(host_backend), threads_(std::max(1, threads)) {
    if (!is_host_backend(host_backend)) {
        throw std::runtime_error("split graph requires a CPU host backend");
    }
    std::vector<ggml_tensor *> fixed;
    std::vector<ggml_tensor *> host_fixed;
    for (ggml_tensor * tensor = ggml_get_first_tensor(context); tensor != nullptr;
         tensor = ggml_get_next_tensor(context, tensor)) {
        if (tensor->op != GGML_OP_NONE || tensor->view_src != nullptr || tensor->data != nullptr) {
            continue;
        }
        const bool host = std::find(host_tensors.begin(), host_tensors.end(), tensor) != host_tensors.end();
        (host ? host_fixed : fixed).push_back(tensor);
    }
    fixed_.reset(allocate_fixed_tensors(ggml_backend_get_default_buffer_type(backend), fixed));
    host_fixed_.reset(allocate_fixed_tensors(ggml_backend_get_default_buffer_type(host_backend), host_fixed));
    ggml_backend_t backends[] = {backend, host_backend};
    sched_.reset(ggml_backend_sched_new(backends, nullptr, 2, scheduler_graph_size(graph), false, offload_batches));
    if (sched_ == nullptr || !ggml_backend_sched_alloc_graph(sched_.get(), graph)) {
        throw std::runtime_error("failed to schedule " + std::string(trace_name) + " across the device and the CPU");
    }
    debug::trace_log_scalar(std::string(trace_name) + ".host.splits",
        static_cast<int64_t>(ggml_backend_sched_get_n_splits(sched_.get())));
}

SplitGraph::~SplitGraph() = default;

ggml_status SplitGraph::compute(ggml_cgraph * graph) const {
    set_backend_threads(host_backend_, threads_);
    return ggml_backend_sched_graph_compute(sched_.get(), graph);
}

}  // namespace engine::core
