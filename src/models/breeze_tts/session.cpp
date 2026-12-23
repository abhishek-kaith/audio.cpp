#include "engine/models/breeze_tts/session.h"

#include "engine/framework/core/attention_fallback.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/runtime/options.h"
#include "engine/framework/runtime/spec_backed_model.h"
#include "engine/framework/text/chunking.h"
#include "engine/models/breeze_tts/generator.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace engine::models::breeze_tts {
namespace {

constexpr const char * kFamily = "breeze_tts";
constexpr const char * kModelName = "BreezeTTS";
constexpr int64_t kDefaultTextChunkSize = 600;
constexpr int64_t kDefaultReferenceCacheSlots = 1;

std::shared_ptr<const BreezeTTSAssets> require_assets(std::shared_ptr<const BreezeTTSAssets> assets) {
    if (assets == nullptr) {
        throw std::runtime_error("BreezeTTS session requires assets");
    }
    return assets;
}

std::shared_ptr<const engine::model_spec::ModelContract> require_contract(
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    if (contract == nullptr) {
        throw std::runtime_error("BreezeTTS session requires a model contract");
    }
    return contract;
}

std::vector<runtime::TaskRequest> split_request(const runtime::TaskRequest & request) {
    const int64_t text_chunk_size =
        engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
    if (text_chunk_size <= 0) {
        throw runtime::InvalidRequestError("BreezeTTS text_chunk_size must be positive");
    }
    const auto text_chunk_mode =
        engine::text::parse_text_chunk_mode_override(request.options).value_or(engine::text::TextChunkMode::Default);
    return runtime::chunk_text_request(request, text_chunk_size, text_chunk_mode);
}

core::AttentionPreference attention_preference_from_options(const runtime::SessionOptions & options) {
    if (const auto value = runtime::find_option(options.options, {"breeze_tts.attention"})) {
        return core::parse_attention_preference(*value, "breeze_tts.attention");
    }
    return core::AttentionPreference::Auto;
}

Bf16ActivationMode bf16_activation_mode_from_options(const runtime::SessionOptions & options) {
    const auto value = runtime::find_option(options.options, {"bf16_activations", "breeze_tts.bf16_activations"});
    if (!value.has_value()) {
        return Bf16ActivationMode::Auto;
    }
    if (*value == "auto") {
        return Bf16ActivationMode::Auto;
    }
    if (*value == "on") {
        return Bf16ActivationMode::On;
    }
    if (*value == "off") {
        return Bf16ActivationMode::Off;
    }
    throw std::runtime_error("BreezeTTS bf16_activations must be auto, on or off (got '" + *value + "')");
}

struct PerfPreset {
    std::string_view name;
    BreezePerfOptions options;
};

constexpr PerfPreset kPerfPresets[] = {
    {"off", {true, true, true, false}},
    {"cuda_perf", {true, true, true, true}},
};

// perf_mode picks the defaults; explicit options override the preset.
BreezePerfOptions perf_options_from_options(const runtime::SessionOptions & options) {
    const auto perf_mode = runtime::find_option(options.options, {"breeze_tts.perf_mode"}).value_or("off");
    const auto * preset = std::find_if(std::begin(kPerfPresets), std::end(kPerfPresets),
        [&](const PerfPreset & entry) { return entry.name == perf_mode; });
    if (preset == std::end(kPerfPresets)) {
        throw std::runtime_error("BreezeTTS perf_mode must be off or cuda_perf (got '" + perf_mode + "')");
    }
    auto perf = preset->options;
    const std::pair<const char *, bool BreezePerfOptions::*> flags[] = {
        {"breeze_tts.fused_depth", &BreezePerfOptions::fused_depth},
        {"breeze_tts.direct_prefill", &BreezePerfOptions::direct_prefill},
        {"breeze_tts.skip_cache_round", &BreezePerfOptions::skip_cache_round},
        {"breeze_tts.batched_cfg", &BreezePerfOptions::batched_cfg},
    };
    for (const auto & [key, member] : flags) {
        if (const auto value = runtime::find_option(options.options, {key})) {
            perf.*member = runtime::parse_bool_option(*value, key);
        }
    }
    engine::debug::trace_log_scalar("breeze_tts.perf_mode", std::string_view(preset->name));
    return perf;
}

void trace_attention_preference(core::AttentionPreference preference) {
    const char * name = "auto";
    if (preference == core::AttentionPreference::Flash) {
        name = "flash";
    } else if (preference == core::AttentionPreference::Eager) {
        name = "eager";
    }
    engine::debug::trace_log_scalar("breeze_tts.attention.preference", std::string_view(name));
}

void validate_session_options(
    const runtime::SessionOptions & options,
    const engine::model_spec::ModelContract & contract) {
    auto validation_options = options;
    // Older standalone GGUF packages embed a v1 contract that predates this
    // backend-compatibility option; keep them usable while still validating
    // the option value in attention_preference_from_options().
    // bf16_activations and the performance controls are handled the same way.
    for (const char * key : {"breeze_tts.attention", "bf16_activations", "breeze_tts.bf16_activations",
                             "breeze_tts.perf_mode", "breeze_tts.fused_depth",
                             "breeze_tts.direct_prefill", "breeze_tts.skip_cache_round",
                             "breeze_tts.round_bf16_fusion", "breeze_tts.batched_cfg",
                             "breeze_tts.gpu_layers", "breeze_tts.text_on_host",
                             "breeze_tts.batch_lines", "breeze_tts.batch_decode_as_lines_end",
                             "breeze_tts.reference_cache_dir",
                             "breeze_tts.codec_window_frames", "breeze_tts.codec_window_context_frames"}) {
        if (contract.session_option_keys.find(key) == contract.session_option_keys.end()) {
            validation_options.options.erase(key);
        }
    }
    runtime::validate_spec_backed_session_options(validation_options, contract, kFamily, kModelName);
}

void validate_request_options(
    const std::unordered_map<std::string, std::string> & options,
    const engine::model_spec::ModelContract & contract) {
    auto validation_options = options;
    validation_options.erase("instruct");
    validation_options.erase("instruction");
    (void)runtime::find_option(options, {"instruct", "instruction"});
    for (const char * key : {"stream_frames_per_event", "stream_lookahead_margin", "stream_chunk_policy"}) {
        if (contract.request_option_keys.find(key) == contract.request_option_keys.end()) {
            validation_options.erase(key);
        }
    }
    runtime::validate_spec_backed_request_options(validation_options, contract, kModelName);
}

std::size_t reference_cache_slots_from_options(const runtime::SessionOptions & options) {
    const int64_t slots = runtime::parse_i64_option(
        options.options,
        {"breeze_tts.reference_cache_slots", "reference_cache_slots"})
        .value_or(kDefaultReferenceCacheSlots);
    if (slots < 0) {
        throw std::runtime_error("breeze_tts.reference_cache_slots must be non-negative");
    }
    if (static_cast<uint64_t>(slots) > static_cast<uint64_t>(std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("breeze_tts.reference_cache_slots is too large");
    }
    return static_cast<std::size_t>(slots);
}

// Opt-in CUDA fusion of the bf16-reference rounding into its producing
// kernels; bit-identical to the unfused graph, ignored on other backends.
bool round_bf16_fusion_from_options(const runtime::SessionOptions & options) {
    const auto it = options.options.find("breeze_tts.round_bf16_fusion");
    const bool enabled = it != options.options.end() && runtime::parse_bool_option(it->second, it->first);
    engine::debug::trace_log_scalar("breeze_tts.round_bf16_fusion", enabled);
    return enabled;
}

BreezePlacement placement_from_options(const runtime::SessionOptions & options) {
    BreezePlacement placement;
    placement.gpu_layers = runtime::parse_i64_option(options.options, {"breeze_tts.gpu_layers"});
    if (placement.gpu_layers.has_value() && *placement.gpu_layers < 0) {
        throw std::runtime_error("breeze_tts.gpu_layers must be non-negative");
    }
    if (const auto value = runtime::find_option(options.options, {"breeze_tts.text_on_host"})) {
        placement.text_on_host = runtime::parse_bool_option(*value, "breeze_tts.text_on_host");
    }
    placement.codec_window_frames = runtime::parse_i64_option(options.options, {"breeze_tts.codec_window_frames"});
    if (placement.codec_window_frames.has_value() && *placement.codec_window_frames < 0) {
        throw std::runtime_error("breeze_tts.codec_window_frames must be non-negative");
    }
    placement.codec_window_context_frames =
        runtime::parse_i64_option(options.options, {"breeze_tts.codec_window_context_frames"});
    if (placement.codec_window_context_frames.has_value() && *placement.codec_window_context_frames < 0) {
        throw std::runtime_error("breeze_tts.codec_window_context_frames must be non-negative");
    }
    if (const auto value = runtime::find_option(options.options, {"breeze_tts.batch_decode_as_lines_end"})) {
        placement.batch_decode_as_lines_end =
            runtime::parse_bool_option(*value, "breeze_tts.batch_decode_as_lines_end");
    }
    return placement;
}

uint64_t fnv1a_mix(uint64_t hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

uint64_t hash_audio_samples(const runtime::AudioBuffer & audio) {
    uint64_t hash = 1469598103934665603ull;
    for (const float sample : audio.samples) {
        uint32_t bits = 0;
        std::memcpy(&bits, &sample, sizeof(bits));
        hash = fnv1a_mix(hash, &bits, sizeof(bits));
    }
    return hash;
}

// A reference's codes kept between sessions: its frames and code groups, then the codes.
constexpr char kReferenceMagic[8] = {'B', 'R', 'Z', 'R', 'E', 'F', '0', '1'};

std::string reference_file_name(const runtime::AudioBuffer & audio, uint64_t sample_hash) {
    std::ostringstream name;
    name << std::hex << std::setw(16) << std::setfill('0') << sample_hash << std::dec << '-' << audio.samples.size()
         << '-' << audio.sample_rate << '-' << audio.channels << ".codes";
    return name.str();
}

// Nothing for a file that is missing, cut short or not what this model's codec gives.
std::optional<BreezeSpeechCodes> read_reference_codes(
    const std::filesystem::path & path,
    int64_t code_groups,
    int64_t vocab_size) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::nullopt;
    }
    const auto size = static_cast<int64_t>(in.tellg());
    in.seekg(0);
    char magic[sizeof(kReferenceMagic)];
    BreezeSpeechCodes codes;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char *>(&codes.frames), sizeof(codes.frames));
    in.read(reinterpret_cast<char *>(&codes.code_groups), sizeof(codes.code_groups));
    const auto head = static_cast<int64_t>(sizeof(magic) + sizeof(codes.frames) + sizeof(codes.code_groups));
    if (!in || std::memcmp(magic, kReferenceMagic, sizeof(magic)) != 0 || codes.code_groups != code_groups ||
        codes.frames <= 0 || codes.frames > size ||
        size != head + codes.frames * codes.code_groups * static_cast<int64_t>(sizeof(int32_t))) {
        return std::nullopt;
    }
    codes.codes.resize(static_cast<size_t>(codes.frames * codes.code_groups));
    in.read(reinterpret_cast<char *>(codes.codes.data()),
            static_cast<std::streamsize>(codes.codes.size() * sizeof(int32_t)));
    const bool known = std::all_of(codes.codes.begin(), codes.codes.end(), [&](int32_t code) {
        return code >= 0 && code < vocab_size;
    });
    if (!in || !known) {
        return std::nullopt;
    }
    return codes;
}

// Whole or not at all; a folder that can't be written only means encoding again next time.
void write_reference_codes(const std::filesystem::path & path, const BreezeSpeechCodes & codes) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    auto part = path;
    part += ".part";
    {
        std::ofstream out(part, std::ios::binary | std::ios::trunc);
        out.write(kReferenceMagic, sizeof(kReferenceMagic));
        out.write(reinterpret_cast<const char *>(&codes.frames), sizeof(codes.frames));
        out.write(reinterpret_cast<const char *>(&codes.code_groups), sizeof(codes.code_groups));
        out.write(reinterpret_cast<const char *>(codes.codes.data()),
                  static_cast<std::streamsize>(codes.codes.size() * sizeof(int32_t)));
        if (!out) {
            engine::debug::trace_log_scalar("breeze_tts.reference_cache.write_failed", 1);
            out.close();
            std::filesystem::remove(part, error);
            return;
        }
    }
    std::filesystem::rename(part, path, error);
}

std::unique_ptr<runtime::IVoiceTaskSession> create_breeze_tts_session(
    const runtime::TaskSpec & task,
    const runtime::SessionOptions & options,
    std::shared_ptr<const BreezeTTSAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract) {
    return std::make_unique<BreezeTTSSession>(task, options, std::move(assets), std::move(contract));
}

}  // namespace

BreezeTTSSession::BreezeTTSSession(
    runtime::TaskSpec task,
    runtime::SessionOptions options,
    std::shared_ptr<const BreezeTTSAssets> assets,
    std::shared_ptr<const engine::model_spec::ModelContract> contract)
    : runtime::RuntimeSessionBase(options),
      task_(task),
      assets_(require_assets(std::move(assets))),
      contract_(require_contract(std::move(contract))),
      reference_cache_(reference_cache_slots_from_options(options)) {
    validate_session_options(options, *contract_);
    if (const auto lines = runtime::parse_i64_option(options.options, {"breeze_tts.batch_lines"})) {
        if (*lines <= 0) {
            throw std::runtime_error("BreezeTTS batch_lines must be positive");
        }
        batch_lines_ = static_cast<size_t>(*lines);
    }
    if (const auto dir = runtime::find_option(options.options, {"breeze_tts.reference_cache_dir"})) {
        reference_cache_dir_ = std::filesystem::path(*dir);
    }
    if (task_.task != runtime::VoiceTaskKind::Tts &&
        task_.task != runtime::VoiceTaskKind::VoiceCloning &&
        task_.task != runtime::VoiceTaskKind::VoiceDesign) {
        throw std::runtime_error("BreezeTTS supports tts, clone, and voice design tasks");
    }
    if (task_.mode != runtime::RunMode::Offline &&
        task_.mode != runtime::RunMode::Streaming) {
        throw std::runtime_error("BreezeTTS supports offline and streaming sessions");
    }
    using T = engine::assets::TensorStorageType;
    const auto storage_option = runtime::find_option_match(
        options.options, {"breeze_tts.weight_type", "weight_type"});
    const auto storage_type = runtime::parse_tensor_storage_option(
        options.options,
        storage_option ? storage_option->key : "breeze_tts.weight_type",
        T::Native,
        {T::Native, T::F32, T::F16, T::BF16, T::Q8_0, T::Q4_0, T::Q4_K});
    const auto graph_arena_bytes = runtime::parse_size_mb_option(
        options.options,
        {"breeze_tts.graph_arena_mb", "graph_arena_mb"},
        32ull * 1024ull * 1024ull);
    const auto weight_context_bytes = runtime::parse_size_mb_option(
        options.options,
        {"breeze_tts.weight_context_mb", "weight_context_mb"},
        4ull * 1024ull * 1024ull);
    const auto attention_preference = attention_preference_from_options(options);
    trace_attention_preference(attention_preference);
    const auto bf16_activations = bf16_activation_mode_from_options(options);
    const auto perf = perf_options_from_options(options);
    core::set_backend_round_bf16_fusion(execution_context().backend(), round_bf16_fusion_from_options(options));
    generator_ = std::make_unique<BreezeGeneratorRuntime>(
        assets_,
        execution_context(),
        graph_arena_bytes,
        weight_context_bytes,
        storage_type,
        attention_preference,
        bf16_activations,
        perf,
        placement_from_options(options));
}

BreezeTTSSession::~BreezeTTSSession() = default;

std::string BreezeTTSSession::family() const {
    return kFamily;
}

runtime::VoiceTaskKind BreezeTTSSession::task_kind() const {
    return task_.task;
}

runtime::RunMode BreezeTTSSession::run_mode() const {
    return task_.mode;
}

void BreezeTTSSession::prepare(const runtime::SessionPreparationRequest & request) {
    validate_request_options(request.options, *contract_);
    mark_prepared();
}

BreezeSpeechCodes BreezeTTSSession::resolve_reference_codes(const runtime::AudioBuffer & audio) {
    ReferenceCacheKey key;
    key.sample_rate = audio.sample_rate;
    key.channels = audio.channels;
    key.sample_count = static_cast<uint64_t>(audio.samples.size());
    key.sample_hash = hash_audio_samples(audio);
    if (const auto * cached = reference_cache_.find(key)) {
        engine::debug::trace_log_scalar("breeze_tts.reference_cache.hit", 1);
        engine::debug::trace_log_scalar("breeze_tts.reference_cache.slots", static_cast<int64_t>(reference_cache_.capacity()));
        engine::debug::trace_log_scalar("breeze_tts.reference_cache.entries", static_cast<int64_t>(reference_cache_.size()));
        return cached->codes;
    }
    const auto start = std::chrono::steady_clock::now();
    ReferenceCacheEntry entry;
    const auto kept = reference_cache_dir_.empty()
        ? std::filesystem::path()
        : reference_cache_dir_ / reference_file_name(audio, key.sample_hash);
    const auto groups = assets_->config.num_codebooks;
    if (auto codes = kept.empty() ? std::nullopt : read_reference_codes(kept, groups, assets_->config.vocab_size)) {
        entry.codes = std::move(*codes);
    } else {
        entry.codes = generator_->encode_reference(audio);
        if (!kept.empty()) {
            write_reference_codes(kept, entry.codes);
        }
    }
    engine::debug::trace_log_scalar("breeze_tts.reference.frames", entry.codes.frames);
    engine::debug::trace_log_scalar("breeze_tts.reference.codebooks", entry.codes.code_groups);
    if (reference_cache_.capacity() == 0) {
        uncached_reference_ = std::move(entry);
    } else {
        reference_cache_.put(key, std::move(entry));
    }
    engine::debug::trace_log_scalar("breeze_tts.reference_cache.hit", 0);
    engine::debug::trace_log_scalar("breeze_tts.reference_cache.slots", static_cast<int64_t>(reference_cache_.capacity()));
    engine::debug::trace_log_scalar("breeze_tts.reference_cache.entries", static_cast<int64_t>(reference_cache_.size()));
    engine::debug::timing_log_scalar("breeze_tts.reference_encode_ms", engine::debug::elapsed_ms(start));
    if (reference_cache_.capacity() == 0) {
        return uncached_reference_->codes;
    }
    const auto * cached = reference_cache_.find(key);
    if (cached == nullptr) {
        throw std::runtime_error("BreezeTTS reference cache insert failed");
    }
    return cached->codes;
}

runtime::TaskResult BreezeTTSSession::run(const runtime::TaskRequest & request) {
    const auto wall_start = std::chrono::steady_clock::now();
    validate_request_options(request.options, *contract_);
    require_prepared("BreezeTTS run");
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("BreezeTTS run requires an offline session");
    }
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw std::runtime_error("BreezeTTS requires text input");
    }
    runtime::AudioBuffer merged;
    auto chunks = split_request(request);
    const int64_t text_chunk_size =
        engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
    const auto text_chunk_mode =
        engine::text::parse_text_chunk_mode_override(request.options).value_or(engine::text::TextChunkMode::Default);
    engine::debug::trace_log_scalar("breeze_tts.text_chunk_mode", engine::text::text_chunk_mode_name(text_chunk_mode));
    engine::debug::trace_log_scalar("breeze_tts.text_chunk_size", text_chunk_size);
    engine::debug::trace_log_scalar("breeze_tts.text.chunk_count", static_cast<int64_t>(chunks.size()));
    std::optional<BreezeSpeechCodes> reference_codes;
    if (request.voice.has_value() &&
        request.voice->speaker.has_value() &&
        request.voice->speaker->audio.has_value()) {
        reference_codes = resolve_reference_codes(*request.voice->speaker->audio);
    }
    const bool anchor_voice = chunks.size() > 1 && !reference_codes.has_value();
    for (size_t index = 0; index < chunks.size(); ++index) {
        auto generation = build_generation_request(chunks[index], reference_codes, index);
        if (anchor_voice && index > 0) {
            generation.reference_text = chunks.front().text_input->text;
        }
        BreezeSpeechCodes first_codes;
        runtime::append_audio_buffer(merged, generator_->generate(
            generation, anchor_voice && index == 0 ? &first_codes : nullptr));
        if (anchor_voice && index == 0) {
            reference_codes = std::move(first_codes);
        }
    }
    runtime::TaskResult result;
    result.audio_output = std::move(merged);
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(wall_start));
    return result;
}

std::vector<runtime::TaskResult> BreezeTTSSession::run_batch(const std::vector<runtime::TaskRequest> & requests) {
    std::vector<runtime::TaskResult> results(requests.size());
    run_batch(requests, [&](size_t index, runtime::TaskResult result) { results[index] = std::move(result); });
    return results;
}

void BreezeTTSSession::run_batch(
    const std::vector<runtime::TaskRequest> & requests,
    const ResultCallback & on_result) {
    require_prepared("BreezeTTS run_batch");
    if (task_.mode != runtime::RunMode::Offline) {
        throw std::runtime_error("BreezeTTS run_batch requires an offline session");
    }
    struct Line {
        size_t index;
        BreezeGenerationRequest generation;
    };
    std::vector<Line> lines;
    std::vector<size_t> alone;
    for (size_t index = 0; index < requests.size(); ++index) {
        const auto & request = requests[index];
        validate_request_options(request.options, *contract_);
        if (!request.text_input.has_value() || request.text_input->text.empty()) {
            throw std::runtime_error("BreezeTTS requires text input");
        }
        const auto chunks = split_request(request);
        if (chunks.size() != 1) {
            alone.push_back(index);
            continue;
        }
        std::optional<BreezeSpeechCodes> codes;
        if (request.voice.has_value() && request.voice->speaker.has_value() &&
            request.voice->speaker->audio.has_value()) {
            codes = resolve_reference_codes(*request.voice->speaker->audio);
        }
        lines.push_back({index, build_generation_request(chunks.front(), codes, 0)});
    }
    // What lines spoken together share; a plain line goes with any guidance.
    const auto together = [](const BreezeGenerationRequest & line) {
        return std::make_tuple(line.depth_temperature, line.top_k, line.top_p);
    };
    // The longest first, so the last places to empty hold short ones.
    std::stable_sort(lines.begin(), lines.end(), [](const Line & a, const Line & b) {
        return a.generation.text.size() > b.generation.text.size();
    });
    while (!lines.empty()) {
        std::vector<Line> rest;
        std::vector<size_t> indexes;
        std::vector<BreezeGenerationRequest> group;
        std::optional<float> guidance;
        for (auto & line : lines) {
            const float scale = line.generation.guidance_scale;
            const bool fits = group.empty() || (together(line.generation) == together(group.front()) &&
                                                (scale == 1.0F || !guidance.has_value() || scale == *guidance));
            if (!fits) {
                rest.push_back(std::move(line));
                continue;
            }
            if (scale != 1.0F) {
                guidance = scale;
            }
            indexes.push_back(line.index);
            group.push_back(std::move(line.generation));
        }
        if (group.size() == 1 || batch_lines_ == 1) {
            alone.insert(alone.end(), indexes.begin(), indexes.end());
        } else {
            generator_->generate_batch(group, batch_lines_, [&](size_t i, runtime::AudioBuffer audio) {
                runtime::TaskResult result;
                result.audio_output = std::move(audio);
                on_result(indexes[i], std::move(result));
            });
        }
        lines = std::move(rest);
    }
    for (const size_t index : alone) {
        on_result(index, run(requests[index]));
    }
}

runtime::TaskResult BreezeTTSSession::generate_stream(const runtime::TaskRequest & request) {
    validate_request_options(request.options, *contract_);
    require_prepared("BreezeTTS streaming");
    if (!request.text_input.has_value() || request.text_input->text.empty()) {
        throw std::runtime_error("BreezeTTS streaming requires text input");
    }
    const auto started_at = std::chrono::steady_clock::now();
    const auto chunks = split_request(request);
    const int64_t text_chunk_size =
        engine::text::parse_text_chunk_size_override(request.options).value_or(kDefaultTextChunkSize);
    const auto text_chunk_mode =
        engine::text::parse_text_chunk_mode_override(request.options).value_or(engine::text::TextChunkMode::Default);
    engine::debug::trace_log_scalar("breeze_tts.streaming.text_chunk_mode", engine::text::text_chunk_mode_name(text_chunk_mode));
    engine::debug::trace_log_scalar("breeze_tts.streaming.text_chunk_size", text_chunk_size);
    engine::debug::trace_log_scalar("breeze_tts.streaming.text.chunk_count", static_cast<int64_t>(chunks.size()));
    std::optional<BreezeSpeechCodes> reference_codes;
    if (request.voice.has_value() &&
        request.voice->speaker.has_value() &&
        request.voice->speaker->audio.has_value()) {
        reference_codes = resolve_reference_codes(*request.voice->speaker->audio);
    }
    const auto frames_per_event = runtime::parse_i64_option(request.options, {"stream_frames_per_event"})
        .value_or(16);
    if (frames_per_event <= 0) {
        throw runtime::InvalidRequestError("BreezeTTS stream_frames_per_event must be positive");
    }
    const auto lookahead = runtime::parse_i64_option(request.options, {"stream_lookahead_margin"}).value_or(0);
    if (lookahead < 0) {
        throw runtime::InvalidRequestError("BreezeTTS stream_lookahead_margin must be non-negative");
    }
    runtime::StreamingAudioConfig config;
    config.frames_per_chunk = static_cast<size_t>(frames_per_event);
    config.right_context_frames = static_cast<size_t>(lookahead);
    config.policy = runtime::parse_streaming_audio_chunk_policy(
        runtime::find_option(request.options, {"stream_chunk_policy"}).value_or("grow"));
    engine::debug::trace_log_scalar(
        "breeze_tts.streaming.frames_per_event", frames_per_event);
    engine::debug::trace_log_scalar("breeze_tts.streaming.lookahead_margin", lookahead);
    runtime::AudioBuffer merged{24000, 1, {}};
    const bool anchor_voice = chunks.size() > 1 && !reference_codes.has_value();
    for (size_t index = 0; index < chunks.size(); ++index) {
        auto generation = build_generation_request(chunks[index], reference_codes, index);
        if (anchor_voice && index > 0) {
            generation.reference_text = chunks.front().text_input->text;
        }
        BreezeSpeechCodes first_codes;
        runtime::append_audio_buffer(merged, generator_->generate_stream(
            generation, config, stream_event_sink(), anchor_voice && index == 0 ? &first_codes : nullptr));
        if (anchor_voice && index == 0) {
            reference_codes = std::move(first_codes);
        }
    }
    runtime::TaskResult result;
    result.audio_output = std::move(merged);
    engine::debug::timing_log_scalar("session.wall_ms", engine::debug::elapsed_ms(started_at));
    return result;
}

void BreezeTTSSession::reset_stream_state() {
    generator_->end_stream();
}

BreezeGenerationRequest BreezeTTSSession::build_generation_request(
    const runtime::TaskRequest & request,
    const std::optional<BreezeSpeechCodes> & reference_codes,
    size_t chunk_index) const {
    BreezeGenerationRequest generation;
    generation.text = request.text_input->text;
    generation.instruction = runtime::find_option(request.options, {"instruct", "instruction"}).value_or("");
    generation.reference_text = runtime::find_option(request.options, {"reference_text"}).value_or("");
    generation.guidance_scale = runtime::parse_finite_float_option(request.options, {"guidance_scale"}).value_or(generation.guidance_scale);
    if (generation.guidance_scale < 0.0F) {
        throw runtime::InvalidRequestError("BreezeTTS guidance_scale must be non-negative");
    }
    generation.temperature = runtime::parse_positive_finite_float_option(request.options, {"temperature"}).value_or(generation.temperature);
    generation.depth_temperature = runtime::parse_positive_finite_float_option(request.options, {"depth_temperature"}).value_or(generation.depth_temperature);
    generation.top_k = runtime::parse_i64_option(request.options, {"top_k"}).value_or(generation.top_k);
    generation.top_p = runtime::parse_positive_finite_float_option(request.options, {"top_p"}).value_or(generation.top_p);
    generation.max_tokens = runtime::parse_positive_i64_option(request.options, {"max_tokens"}, generation.max_tokens);
    generation.seed = runtime::parse_u64_option(request.options, {"seed"}).value_or(generation.seed);
    generation.reference_codes = reference_codes;
    if (chunk_index > 0) {
        ++generation.seed;
    }
    return generation;
}

bool BreezeTTSSession::ReferenceCacheKeyEqual::operator()(
    const ReferenceCacheKey & lhs,
    const ReferenceCacheKey & rhs) const noexcept {
    return lhs.sample_rate == rhs.sample_rate &&
        lhs.channels == rhs.channels &&
        lhs.sample_count == rhs.sample_count &&
        lhs.sample_hash == rhs.sample_hash;
}

std::shared_ptr<runtime::IVoiceModelLoader> make_breeze_tts_loader() {
    runtime::SpecBackedVoiceModelConfig<BreezeTTSAssets> config;
    config.family = kFamily;
    config.load_assets = load_breeze_tts_assets;
    config.create_session = create_breeze_tts_session;
    return runtime::make_spec_backed_voice_loader(std::move(config));
}

}  // namespace engine::models::breeze_tts
