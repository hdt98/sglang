// A rocprofiler-sdk tool that samples kernels' program counters only in
// windows the compiler opens and closes (sonle5/nexus-compiler#643 G36). The
// engine loads it at its boot (ROCP_TOOL_LIBRARIES): no attach to a running
// engine, which hung one in G36 trial v7, and nothing written at exit.
//
// Stochastic PC sampling, not dispatch counting: the SDK's dispatch counting
// serializes every kernel the process dispatches while its context runs, and
// a forward whose kernels depend on one another running at once then never
// completes (G36 trial v12: a rank hung mid-window). Sampling reads the waves
// as they run, with nothing serialized; each sample is attributed to its
// kernel through the dispatch the window saw it start.
//
// - KC_PCS_INTERVAL: the sampling interval in cycles (default 1048576 = 2^20),
//   the vendor file's: a power of two of at least 2^16 (kc_interval_ok).
//   Another value leaves the tool unready, and every window says so.
// - KC_WINDOW_MAX_DISPATCHES: the dispatches a window maps to their kernels
//   (200000; G36 probe 5's 3 s decode windows enqueued 72-76 thousand); a
//   sample of a dispatch past it is counted as unattributed.
// - kc_window_start(): opens a window; the first also starts sampling, which
//   then runs until the process exits (KcPhase: a stop then a start hung a
//   rank on the image's ROCr). 0, or < 0 (KC_NOT_READY: no sampling
//   configured, or no SDK; KC_NOT_CLOSED: a window is open).
// - kc_window_stop(dir): closes the window, waits out its dispatches' samples
//   (flushing, for as long as kc_settle_ms gives its samples), and writes the
//   window under dir (kc_window_csv.hpp): per kernel, folded as the samples
//   arrived, so the write is small and the rank keeps serving. 0, or < 0
//   (KC_NOT_READY: no sampling configured; KC_SDK_FAILED: the SDK refused a
//   flush, so the window closes and nothing is written; KC_WRITE_FAILED;
//   KC_NOT_OPEN: no window is open).
//
// Each rank process configures every GPU agent at its boot with the same
// configuration: the SDK lets processes share an agent that way, and each
// receives only its own kernels' samples. The compiler adapter's route calls
// the two functions in each rank's own process (attach.py's calls). Its vendor
// file names this library and its functions, and its boot env alone loads it.
#include "kc_window_csv.hpp"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#define KC_API extern "C" __attribute__((visibility("default")))

namespace {
constexpr int KC_NOT_READY = -1, KC_SDK_FAILED = -2, KC_WRITE_FAILED = -3;
constexpr int KC_SETTLE_POLL_MS = 100;

std::mutex lock; // guards everything below once the tool is initialized
std::unordered_map<uint64_t, KcSymbol> symbols;    // by kernel id
std::unordered_map<uint64_t, uint64_t> dispatches; // the open window's
KcIdRange range;                                   // the open window's
std::map<uint64_t, KcKernelSamples> kernels;       // the open window's
KcWindowCounts counts;                             // the open window's
KcPhase phase = KcPhase::closed;
bool sampling = false; // the window context started: it never stops
uint64_t opened = 0, sampling_from = 0; // windows opened; the one that began it
size_t cap = 200000;
uint64_t interval = 1ull << 20;
rocprofiler_context_id_t kernels_context{}, window_context{};
rocprofiler_buffer_id_t buffer{};
std::vector<rocprofiler_agent_id_t> gpus;
bool ready = false;

bool ok(rocprofiler_status_t status) {
  return status == ROCPROFILER_STATUS_SUCCESS;
}

// The window's dispatches as they are enqueued: each one's kernel.
void on_dispatch(rocprofiler_callback_tracing_record_t record,
                 rocprofiler_user_data_t *, void *) {
  if (record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH ||
      record.operation != ROCPROFILER_KERNEL_DISPATCH_ENQUEUE)
    return;
  auto *data =
      static_cast<rocprofiler_callback_tracing_kernel_dispatch_data_t *>(
          record.payload);
  std::lock_guard<std::mutex> guard(lock);
  if (!kc_notes_dispatches(phase))
    return;
  range.note(data->dispatch_info.dispatch_id);
  if (!kc_note_dispatch(dispatches, data->dispatch_info.dispatch_id,
                        data->dispatch_info.kernel_id, cap))
    ++counts.over_cap;
}

void on_records(rocprofiler_context_id_t, rocprofiler_buffer_id_t,
                rocprofiler_record_header_t **headers, size_t count, void *,
                uint64_t) {
  std::lock_guard<std::mutex> guard(lock);
  for (size_t i = 0; i < count; ++i) {
    rocprofiler_record_header_t *header = headers[i];
    if (header->category != ROCPROFILER_BUFFER_CATEGORY_PC_SAMPLING)
      continue;
    if (header->kind == ROCPROFILER_PC_SAMPLING_RECORD_INVALID_SAMPLE) {
      // no dispatch to place it by: counted while a window is open or settles
      if (kc_takes_sample(phase, true))
        ++counts.invalid;
      continue;
    }
    if (header->kind != ROCPROFILER_PC_SAMPLING_RECORD_STOCHASTIC_V0_SAMPLE)
      continue;
    auto *sample =
        static_cast<rocprofiler_pc_sampling_record_stochastic_v0_t *>(
            header->payload);
    auto found = dispatches.find(sample->dispatch_id);
    if (!kc_takes_sample(phase, range.holds(sample->dispatch_id)))
      continue;
    ++counts.samples;
    if (found == dispatches.end()) {
      ++counts.unattributed;
      continue;
    }
    KcKernelSamples &kernel = kernels[found->second];
    ++kernel.samples;
    if (sample->wave_issued) {
      ++kernel.issued;
      const char *type = rocprofiler_get_pc_sampling_instruction_type_name(
          static_cast<rocprofiler_pc_sampling_instruction_type_t>(
              sample->inst_type));
      ++kernel.types[type ? type : "unknown"];
    } else {
      const char *reason =
          rocprofiler_get_pc_sampling_instruction_not_issued_reason_name(
              static_cast<
                  rocprofiler_pc_sampling_instruction_not_issued_reason_t>(
                  sample->snapshot.reason_not_issued));
      ++kernel.reasons[reason ? reason : "unknown"];
    }
  }
}

// Each kernel's name and registers, at its code object's load: always on, so a
// window names kernels loaded before it opened.
void on_code_object(rocprofiler_callback_tracing_record_t record,
                    rocprofiler_user_data_t *, void *) {
  if (record.kind != ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT ||
      record.operation !=
          ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER ||
      record.phase != ROCPROFILER_CALLBACK_PHASE_LOAD)
    return;
  auto *data = static_cast<
      rocprofiler_callback_tracing_code_object_kernel_symbol_register_data_t *>(
      record.payload);
  std::lock_guard<std::mutex> guard(lock);
  symbols[data->kernel_id] =
      KcSymbol{kc_kernel_name(data->kernel_name), data->arch_vgpr_count,
               data->accum_vgpr_count, data->sgpr_count};
}

rocprofiler_status_t note_gpus(rocprofiler_agent_version_t, const void **agents,
                               size_t count, void *) {
  for (size_t i = 0; i < count; ++i) {
    auto *agent = static_cast<const rocprofiler_agent_v0_t *>(agents[i]);
    if (agent->type == ROCPROFILER_AGENT_TYPE_GPU)
      gpus.push_back(agent->id);
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

// Whether the agent offers stochastic sampling in cycles at `interval` now.
rocprofiler_status_t
offers(const rocprofiler_pc_sampling_configuration_t *configs, size_t count,
       void *data) {
  for (size_t i = 0; i < count; ++i)
    if (configs[i].method == ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC &&
        configs[i].unit == ROCPROFILER_PC_SAMPLING_UNIT_CYCLES &&
        configs[i].min_interval <= interval &&
        interval <= configs[i].max_interval)
      *static_cast<bool *>(data) = true;
  return ROCPROFILER_STATUS_SUCCESS;
}

// Stochastic sampling on `agent`, asked again once if another process
// configured the agent first (the SDK then offers only its configuration,
// which is this one when every rank asks for the same). Returns the SDK's
// answer: success, or why not (ERROR_NOT_IMPLEMENTED when the SDK's PC
// sampling beta is not enabled in the process's env, G36 probe 2).
rocprofiler_status_t sample_on(rocprofiler_agent_id_t agent) {
  rocprofiler_status_t status = ROCPROFILER_STATUS_ERROR;
  for (int attempt = 0; attempt < 2; ++attempt) {
    bool offered = false;
    status = rocprofiler_query_pc_sampling_agent_configurations(agent, offers,
                                                                &offered);
    if (!ok(status))
      return status;
    if (!offered)
      return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    status = rocprofiler_configure_pc_sampling_service(
        window_context, agent, ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC,
        ROCPROFILER_PC_SAMPLING_UNIT_CYCLES, interval, buffer, 0);
    if (status != ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE)
      return status;
  }
  return status;
}

int initialize(rocprofiler_client_finalize_t, void *) {
  if (const char *text = std::getenv("KC_WINDOW_MAX_DISPATCHES"))
    if (long value = std::atol(text); value > 0)
      cap = size_t(value);
  if (const char *text = std::getenv("KC_PCS_INTERVAL"))
    interval = std::strtoull(text, nullptr, 10);
  counts.interval = interval;
  if (!kc_interval_ok(interval)) {
    std::fprintf(stderr,
                 "kc_window: KC_PCS_INTERVAL %llu is not a power of two of at "
                 "least %llu cycles; no window samples\n",
                 (unsigned long long)interval,
                 (unsigned long long)KC_FINEST_INTERVAL);
    return 0; // loaded, never ready: every window reads not ready
  }
  rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                     note_gpus, sizeof(rocprofiler_agent_v0_t),
                                     nullptr);
  if (!ok(rocprofiler_create_context(&kernels_context)) ||
      !ok(rocprofiler_configure_callback_tracing_service(
          kernels_context, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0,
          on_code_object, nullptr)) ||
      !ok(rocprofiler_start_context(kernels_context)))
    return -1;
  // LOSSLESS: the SDK allocates the second half of a buffer, which takes the
  // records that arrive while the first is flushed, only for this policy.
  // Under DISCARD a flush while sampling runs sends the next record to an
  // empty half, which the image's SDK treats as fatal (buffer.hpp's "too
  // small (size=0)": G36 probe 4 aborted a rank at its first window's close).
  // A full buffer then waits for the flush, which on_records keeps short.
  if (!ok(rocprofiler_create_context(&window_context)) ||
      !ok(rocprofiler_create_buffer(window_context, 64u << 20, 32u << 20,
                                    ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                    on_records, nullptr, &buffer)) ||
      !ok(rocprofiler_configure_callback_tracing_service(
          window_context, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH, nullptr,
          0, on_dispatch, nullptr)))
    return -1;
  size_t sampled = 0;
  rocprofiler_status_t why = ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
  for (rocprofiler_agent_id_t agent : gpus) {
    rocprofiler_status_t status = sample_on(agent);
    if (ok(status))
      ++sampled;
    else
      why = status;
  }
  if (sampled == 0) {
    const char *name = rocprofiler_get_status_name(why);
    std::fprintf(stderr,
                 "kc_window: no GPU agent takes stochastic PC sampling in "
                 "cycles at %llu (%s); no window samples\n",
                 (unsigned long long)interval, name ? name : "unknown");
    return 0;
  }
  ready = true; // the window context starts at the first kc_window_start
  return 0;
}

void finalize(void *) {
} // nothing at exit: every window was written at its stop
} // namespace

KC_API int kc_window_start() {
  if (!ready)
    return KC_NOT_READY;
  int start;
  {
    std::lock_guard<std::mutex> guard(lock);
    start = kc_open(phase, sampling);
    if (start < 0)
      return start;
    dispatches.clear();
    range = KcIdRange{};
    kernels.clear();
    counts = KcWindowCounts{};
    counts.interval = interval;
    counts.window = ++opened;
  }
  // Outside the lock: the SDK may run this tool's callbacks as it starts.
  bool started = start == 0 || ok(rocprofiler_start_context(window_context));
  std::lock_guard<std::mutex> guard(lock);
  if (!started) {
    phase = KcPhase::closed;
    return KC_SDK_FAILED;
  }
  if (start == 1) {
    sampling = true;
    sampling_from = counts.window;
  }
  counts.sampling_from = sampling_from;
  return 0;
}

KC_API int kc_window_stop(const char *dir) {
  if (!ready)
    return KC_NOT_READY;
  uint64_t sampled;
  {
    std::lock_guard<std::mutex> guard(lock);
    int closed = kc_close(phase);
    if (closed < 0)
      return closed;
    sampled = counts.samples;
  }
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(kc_settle_ms(sampled));
  bool flushed = true; // a failed flush leaves the window's records partial
  for (uint64_t seen = UINT64_MAX;;) {
    flushed = ok(rocprofiler_flush_buffer(buffer)) && flushed;
    uint64_t now_seen;
    {
      std::lock_guard<std::mutex> guard(lock);
      now_seen = counts.samples;
    }
    if (now_seen == seen || std::chrono::steady_clock::now() > deadline)
      break;
    seen = now_seen;
    std::this_thread::sleep_for(std::chrono::milliseconds(KC_SETTLE_POLL_MS));
  }
  std::map<uint64_t, KcKernelSamples> window;
  std::unordered_map<uint64_t, KcSymbol> names;
  KcWindowCounts seen;
  {
    std::lock_guard<std::mutex> guard(lock);
    window.swap(kernels);
    names = symbols;
    seen = counts;
    seen.dispatches = dispatches.size();
    dispatches.clear();
    phase = KcPhase::closed;
  }
  if (!flushed)
    return KC_SDK_FAILED;
  return kc_write_samples(dir ? dir : ".", window, names, seen, nullptr)
             ? 0
             : KC_WRITE_FAILED;
}

KC_API rocprofiler_tool_configure_result_t *
rocprofiler_configure(uint32_t, const char *, uint32_t,
                      rocprofiler_client_id_t *client) {
  client->name = "kc_window";
  static rocprofiler_tool_configure_result_t result{
      sizeof(rocprofiler_tool_configure_result_t), &initialize, &finalize,
      nullptr};
  return &result;
}
