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
// - kc_count_start(names), kc_count_stop(dir): with KC_COUNT=1, a counting
//   window of the GPU's own counters (device counting, totals for the whole
//   GPU), on the GPUs this process dispatches to; only before the first
//   sampling window, never beside one (README; kc_count_may_start).
//
// Each rank process configures every GPU agent at its boot with the same
// configuration: the SDK lets processes share an agent that way, and each
// receives only its own kernels' samples. The compiler adapter's route calls
// the two functions in each rank's own process (attach.py's calls). Its vendor
// file names this library and its functions, and its boot env alone loads it.
#include "kc_window_csv.hpp"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <atomic>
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

// Device counting (KC_COUNT=1 in the boot env): one counting context per GPU,
// started only on the GPUs this process dispatched to, so two ranks never
// count one GPU; never beside sampling (kc_count_may_start).
bool counting_ready = false, counting = false;
rocprofiler_context_id_t agents_context{};
std::vector<rocprofiler_context_id_t> count_contexts; // one per gpus[i]
std::atomic<uint64_t> used_gpus{0}; // bit i: this process dispatched to gpus[i]
std::unordered_map<uint64_t, rocprofiler_counter_config_id_t> count_configs;
std::vector<size_t> counting_on; // the open count's gpus
// (GPU, counter instance) -> (counter id, its value at the open)
std::map<std::pair<uint64_t, uint64_t>, std::pair<uint64_t, double>>
    count_baseline;
std::map<uint64_t, std::string> count_names; // counter id -> name
std::chrono::steady_clock::time_point count_opened;
uint64_t count_windows = 0;
bool config_refused = false; // a GPU's counting context took no counter set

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

// The GPUs this process dispatches to: the GPUs its counting may start on.
void on_agent_dispatch(rocprofiler_callback_tracing_record_t record,
                       rocprofiler_user_data_t *, void *) {
  if (record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH ||
      record.operation != ROCPROFILER_KERNEL_DISPATCH_ENQUEUE)
    return;
  auto *data =
      static_cast<rocprofiler_callback_tracing_kernel_dispatch_data_t *>(
          record.payload);
  for (size_t i = 0; i < gpus.size() && i < 64; ++i)
    if (gpus[i].handle == data->dispatch_info.agent_id.handle) {
      used_gpus.fetch_or(uint64_t(1) << i, std::memory_order_relaxed);
      return;
    }
}

// At a counting context's start: the counters the open count asked for.
void on_count_config(rocprofiler_context_id_t context,
                     rocprofiler_agent_id_t agent,
                     rocprofiler_device_counting_agent_cb_t set_config,
                     void *) {
  std::lock_guard<std::mutex> guard(lock);
  auto found = count_configs.find(agent.handle);
  if (found == count_configs.end() || !ok(set_config(context, found->second)))
    config_refused = true; // the count fails: no window of zeros (#47 review)
}

struct KcWanted {
  const std::vector<std::string> *names;
  std::vector<rocprofiler_counter_id_t> ids;
  std::map<uint64_t, std::string> found;
};

rocprofiler_status_t note_counters(rocprofiler_agent_id_t,
                                   rocprofiler_counter_id_t *counters,
                                   size_t count, void *data) {
  auto *wanted = static_cast<KcWanted *>(data);
  for (size_t i = 0; i < count; ++i) {
    rocprofiler_counter_info_v0_t info{};
    if (!ok(rocprofiler_query_counter_info(
            counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info)) ||
        !info.name)
      continue;
    for (const std::string &name : *wanted->names)
      if (name == info.name) {
        wanted->ids.push_back(counters[i]);
        wanted->found[counters[i].handle] = name;
      }
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

// Whether `context` is confirmed not counting after a stop: stopped now, or
// never active (the SDK answers a context it holds no started state for
// with NOT_FOUND or NOT_STARTED, context/context.cpp; every context here was
// created at boot, so neither means a lost one).
bool stop_confirmed(rocprofiler_context_id_t context) {
  rocprofiler_status_t status = rocprofiler_stop_context(context);
  return ok(status) || status == ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND ||
         status == ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_STARTED;
}

// Every counter instance's value, read now on `context`'s GPU, by (GPU,
// instance), with its counter.
using KcReading =
    std::map<std::pair<uint64_t, uint64_t>, std::pair<uint64_t, double>>;
bool read_counts(rocprofiler_context_id_t context, KcReading &values) {
  std::vector<rocprofiler_counter_record_t> records(4096);
  for (int attempt = 0; attempt < 4; ++attempt) {
    size_t count = records.size();
    rocprofiler_status_t status = rocprofiler_sample_device_counting_service(
        context, rocprofiler_user_data_t{}, ROCPROFILER_COUNTER_FLAG_NONE,
        records.data(), &count);
    if (status == ROCPROFILER_STATUS_ERROR_OUT_OF_RESOURCES) {
      records.resize(records.size() * 4);
      continue;
    }
    if (!ok(status))
      return false;
    for (size_t i = 0; i < count; ++i) {
      rocprofiler_counter_id_t id{};
      if (ok(rocprofiler_query_record_counter_id(records[i].id, &id)))
        values[{records[i].agent_id.handle, records[i].id}] = {
            id.handle, records[i].counter_value};
    }
    return true;
  }
  return false;
}

void set_up_counting() {
  const char *wanted = std::getenv("KC_COUNT");
  if (!wanted || std::string(wanted) != "1" || gpus.empty() || gpus.size() > 64)
    return;
  if (!ok(rocprofiler_create_context(&agents_context)) ||
      !ok(rocprofiler_configure_callback_tracing_service(
          agents_context, ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH, nullptr,
          0, on_agent_dispatch, nullptr)) ||
      !ok(rocprofiler_start_context(agents_context)))
    return;
  for (rocprofiler_agent_id_t agent : gpus) {
    rocprofiler_context_id_t context{};
    if (!ok(rocprofiler_create_context(&context)) ||
        !ok(rocprofiler_configure_device_counting_service(
            context, rocprofiler_buffer_id_t{.handle = 0}, agent,
            on_count_config, nullptr)))
      return;
    count_contexts.push_back(context);
  }
  counting_ready = true;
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
  set_up_counting();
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
    if (int refused = kc_window_may_start(counting); refused < 0)
      return refused;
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

// Opens a counting window on this process's GPUs with the counters `names`
// names (commas or spaces). 0, or < 0: KC_NOT_READY (no KC_COUNT=1), the
// sampling or counting that refuses it (kc_count_may_start), KC_NO_AGENT (no
// dispatch seen yet), KC_NO_COUNTER (a GPU offers no counter of that name),
// KC_SDK_FAILED.
KC_API int kc_count_start(const char *names) {
  if (!counting_ready)
    return KC_NOT_READY;
  std::vector<std::string> wanted = kc_names(names);
  std::vector<size_t> on;
  {
    std::lock_guard<std::mutex> guard(lock);
    if (int refused =
            kc_count_may_start(sampling || phase != KcPhase::closed, counting);
        refused < 0)
      return refused;
    uint64_t used = used_gpus.load(std::memory_order_relaxed);
    for (size_t i = 0; i < count_contexts.size(); ++i)
      if (used & (uint64_t(1) << i))
        on.push_back(i);
    if (on.empty())
      return KC_NO_AGENT;
    if (wanted.empty())
      return KC_NO_COUNTER;
    counting = true; // held from here: no window opens meanwhile
    count_configs.clear();
    count_names.clear();
    count_baseline.clear();
  }
  auto fail = [&](int code, size_t started) {
    bool stopped = true;
    for (size_t k = 0; k < started; ++k)
      stopped = stop_confirmed(count_contexts[on[k]]) && stopped;
    std::lock_guard<std::mutex> guard(lock);
    counting = kc_still_counting(stopped);
    return code;
  };
  for (size_t i : on) {
    KcWanted found{&wanted, {}, {}};
    if (!ok(rocprofiler_iterate_agent_supported_counters(gpus[i], note_counters,
                                                         &found)) ||
        found.found.size() != wanted.size())
      return fail(KC_NO_COUNTER, 0);
    rocprofiler_counter_config_id_t config{};
    if (!ok(rocprofiler_create_counter_config(gpus[i], found.ids.data(),
                                              found.ids.size(), &config)))
      return fail(KC_SDK_FAILED, 0);
    std::lock_guard<std::mutex> guard(lock);
    count_configs[gpus[i].handle] = config;
    count_names.insert(found.found.begin(), found.found.end());
  }
  {
    std::lock_guard<std::mutex> guard(lock);
    config_refused = false;
  }
  KcReading baseline;
  for (size_t k = 0; k < on.size(); ++k) {
    bool started = ok(rocprofiler_start_context(count_contexts[on[k]]));
    bool configured;
    {
      std::lock_guard<std::mutex> guard(lock);
      configured = !config_refused;
    }
    if (!started || !configured ||
        !read_counts(count_contexts[on[k]], baseline))
      // k too: the SDK marks a context active before its services start,
      // so a failed start may leave it counting; stop_confirmed reads one
      // never active as stopped (#47 review, round 3)
      return fail(KC_SDK_FAILED, k + 1);
  }
  std::lock_guard<std::mutex> guard(lock);
  count_baseline = baseline;
  counting_on = on;
  count_opened = std::chrono::steady_clock::now();
  ++count_windows;
  return 0;
}

// Closes the counting window: reads each counter again, stops the counting
// (before any sampling window may open), and writes the totals under dir.
// 0, or < 0: KC_NOT_READY, KC_NOT_OPEN (none open), KC_SDK_FAILED (a read or
// stop failed: nothing is written), KC_WRITE_FAILED.
KC_API int kc_count_stop(const char *dir) {
  if (!counting_ready)
    return KC_NOT_READY;
  std::vector<size_t> on;
  {
    std::lock_guard<std::mutex> guard(lock);
    if (!counting || counting_on.empty())
      return KC_NOT_OPEN;
    on = counting_on;
  }
  KcReading now;
  bool read = true, stopped = true;
  for (size_t i : on)
    read = read_counts(count_contexts[i], now) && read;
  double seconds = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - count_opened)
                       .count();
  for (size_t i : on)
    stopped = stop_confirmed(count_contexts[i]) && stopped;
  std::vector<std::pair<std::string, KcCounted>> totals;
  uint64_t window;
  {
    std::lock_guard<std::mutex> guard(lock);
    std::map<uint64_t, KcCounted> by_counter;
    for (const auto &[instance, reading] : now) {
      auto opened = count_baseline.find(instance);
      kc_fold(by_counter[reading.first],
              reading.second -
                  (opened == count_baseline.end() ? 0 : opened->second.second));
    }
    for (const auto &[id, name] : count_names)
      totals.emplace_back(name, by_counter[id]);
    window = count_windows;
    counting_on.clear();
    counting = kc_still_counting(stopped);
  }
  if (!read || !stopped)
    return KC_SDK_FAILED;
  return kc_write_counts(dir ? dir : ".", totals, seconds, on.size(), window,
                         nullptr)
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
