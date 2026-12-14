// A rocprofiler-sdk tool that counts kernels only in windows the compiler
// opens and closes (sonle5/nexus-compiler#643 G36). The engine loads it at its
// boot (ROCP_TOOL_LIBRARIES): no attach to a running engine, which hung one in
// G36 trial v7, and nothing written at exit.
//
// - KC_WINDOW_MAX_DISPATCHES: the dispatches a window keeps (50000). A
//   dispatch past it is dropped and counted (kc_window_summary.txt), so a
//   window's output stays bounded.
// - kc_window_start(counters): starts counting the window's counters,
//   space-separated (each agent counts those it has), so each rank's call
//   can name its own set. 0, or < 0 (KC_NOT_READY: no counters, or no SDK).
// - kc_window_stop(dir): stops counting, waits out the records of dispatches
//   counted before the stop (flushing, without syncing a queue, at most
//   KC_SETTLE_MS), and writes the window under dir (kc_window_csv.hpp). 0, or
//   < 0.
//
// The compiler adapter's route calls the two functions in each rank's own
// process (attach.py's calls). Its vendor file names this library, its
// functions and its counters, and its boot env alone loads it.
#include "kc_window_csv.hpp"

#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <vector>

#define KC_API extern "C" __attribute__((visibility("default")))

namespace {
constexpr int KC_NOT_READY = -1, KC_SDK_FAILED = -2, KC_WRITE_FAILED = -3;
constexpr int KC_SETTLE_MS = 5000, KC_SETTLE_POLL_MS = 100;

std::mutex lock; // guards everything below once the tool is initialized
std::unordered_map<uint64_t, KcSymbol> symbols;
std::map<uint64_t, KcDispatch> dispatches; // the open window's
// by agent and counter set, made once each
std::map<std::pair<uint64_t, std::string>, rocprofiler_counter_config_id_t>
    configs;
std::unordered_map<uint64_t, std::string> counter_names; // by counter
std::unordered_map<uint64_t, uint32_t> agent_nodes;      // agent -> KFD node
std::string window_set;       // the open window's counters, as its start named
std::set<std::string> wanted; // the same, one name each
// the records the buffer delivered: the stop waits until they settle
uint64_t records = 0;
// KC_WINDOW_MAX_DISPATCHES, and the dispatches the open window dropped past it
size_t cap = 50000;
uint64_t over_cap = 0;
rocprofiler_context_id_t kernels_context{}, window_context{};
rocprofiler_buffer_id_t buffer{};
bool ready = false;

bool ok(rocprofiler_status_t status) {
  return status == ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t pick(rocprofiler_agent_id_t,
                          rocprofiler_counter_id_t *counters, size_t count,
                          void *data) {
  auto *ids = static_cast<std::vector<rocprofiler_counter_id_t> *>(data);
  for (size_t i = 0; i < count; ++i) {
    rocprofiler_counter_info_v0_t info{};
    if (ok(rocprofiler_query_counter_info(
            counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info)) &&
        info.name && wanted.count(info.name)) {
      ids->push_back(counters[i]);
      counter_names[counters[i].handle] = info.name;
    }
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

// Each dispatch in an open window: its agent's config for the window's set,
// made once per agent and set.
void on_dispatch(rocprofiler_dispatch_counting_service_data_t data,
                 rocprofiler_counter_config_id_t *config,
                 rocprofiler_user_data_t *, void *) {
  std::lock_guard<std::mutex> guard(lock);
  rocprofiler_agent_id_t agent = data.dispatch_info.agent_id;
  auto key = std::make_pair(agent.handle, window_set);
  auto found = configs.find(key);
  if (found == configs.end()) {
    std::vector<rocprofiler_counter_id_t> ids;
    rocprofiler_iterate_agent_supported_counters(agent, pick, &ids);
    rocprofiler_counter_config_id_t made{};
    if (ids.empty() || !ok(rocprofiler_create_counter_config(
                           agent, ids.data(), ids.size(), &made)))
      made.handle = 0;
    found = configs.emplace(key, made).first;
  }
  if (found->second.handle != 0)
    *config = found->second;
}

void on_records(rocprofiler_context_id_t, rocprofiler_buffer_id_t,
                rocprofiler_record_header_t **headers, size_t count, void *,
                uint64_t) {
  std::lock_guard<std::mutex> guard(lock);
  for (size_t i = 0; i < count; ++i) {
    rocprofiler_record_header_t *header = headers[i];
    if (header->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS)
      continue;
    ++records;
    if (header->kind ==
        ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER) {
      auto *record =
          static_cast<rocprofiler_dispatch_counting_service_record_t *>(
              header->payload);
      const rocprofiler_kernel_dispatch_info_t &info = record->dispatch_info;
      KcDispatch *slot = kc_slot(dispatches, info.dispatch_id, cap);
      if (slot == nullptr) { // the window is full: one dispatch dropped
        ++over_cap;
        continue;
      }
      KcDispatch &d = *slot;
      d.has_header = true;
      d.dispatch_id = info.dispatch_id;
      d.kernel_id = info.kernel_id;
      d.correlation_id = record->correlation_id.internal;
      d.queue_id = info.queue_id.handle;
      d.start = record->start_timestamp;
      d.end = record->end_timestamp;
      auto node = agent_nodes.find(info.agent_id.handle);
      d.agent_node = node != agent_nodes.end() ? node->second : 0;
      d.lds = info.group_segment_size;
      d.scratch = info.private_segment_size;
      d.grid[0] = info.grid_size.x, d.grid[1] = info.grid_size.y,
      d.grid[2] = info.grid_size.z;
      d.block[0] = info.workgroup_size.x, d.block[1] = info.workgroup_size.y,
      d.block[2] = info.workgroup_size.z;
    } else if (header->kind == ROCPROFILER_COUNTER_RECORD_VALUE) {
      auto *record =
          static_cast<rocprofiler_counter_record_t *>(header->payload);
      rocprofiler_counter_id_t counter{};
      if (!ok(rocprofiler_query_record_counter_id(record->id, &counter)))
        continue;
      auto name = counter_names.find(counter.handle);
      if (name == counter_names.end())
        continue;
      if (KcDispatch *d = kc_slot(dispatches, record->dispatch_id, cap))
        d->counters[name->second] += record->counter_value;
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
      KcSymbol{data->kernel_name ? data->kernel_name : "",
               data->arch_vgpr_count, data->accum_vgpr_count, data->sgpr_count};
}

rocprofiler_status_t note_agents(rocprofiler_agent_version_t,
                                 const void **agents, size_t count, void *) {
  for (size_t i = 0; i < count; ++i) {
    auto *agent = static_cast<const rocprofiler_agent_v0_t *>(agents[i]);
    agent_nodes[agent->id.handle] = agent->node_id;
  }
  return ROCPROFILER_STATUS_SUCCESS;
}

int initialize(rocprofiler_client_finalize_t, void *) {
  if (const char *text = std::getenv("KC_WINDOW_MAX_DISPATCHES"))
    if (long value = std::atol(text); value > 0)
      cap = size_t(value);
  rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                     note_agents,
                                     sizeof(rocprofiler_agent_v0_t), nullptr);
  if (!ok(rocprofiler_create_context(&kernels_context)) ||
      !ok(rocprofiler_configure_callback_tracing_service(
          kernels_context, ROCPROFILER_CALLBACK_TRACING_CODE_OBJECT, nullptr, 0,
          on_code_object, nullptr)) ||
      !ok(rocprofiler_start_context(kernels_context)))
    return -1;
  if (!ok(rocprofiler_create_context(&window_context)) ||
      !ok(rocprofiler_create_buffer(window_context, 16u << 20, 8u << 20,
                                    ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                    on_records, nullptr, &buffer)) ||
      !ok(rocprofiler_configure_buffer_dispatch_counting_service(
          window_context, buffer, on_dispatch, nullptr)))
    return -1;
  ready = true; // the window context stays stopped until kc_window_start
  return 0;
}

void finalize(void *) {
} // nothing at exit: every window was written at its stop
} // namespace

KC_API int kc_window_start(const char *counters) {
  std::istringstream names(counters ? counters : "");
  std::set<std::string> asked;
  for (std::string name; names >> name;)
    asked.insert(name);
  if (!ready || asked.empty())
    return KC_NOT_READY;
  {
    std::lock_guard<std::mutex> guard(lock);
    wanted = asked;
    window_set.clear();
    for (const std::string &name : asked)
      window_set += name + " ";
    dispatches.clear();
    over_cap = 0;
  }
  return ok(rocprofiler_start_context(window_context)) ? 0 : KC_SDK_FAILED;
}

KC_API int kc_window_stop(const char *dir) {
  if (!ready)
    return KC_NOT_READY;
  if (!ok(rocprofiler_stop_context(window_context)))
    return KC_SDK_FAILED;
  auto deadline = std::chrono::steady_clock::now() +
                  std::chrono::milliseconds(KC_SETTLE_MS);
  for (uint64_t seen = UINT64_MAX;;) {
    rocprofiler_flush_buffer(buffer);
    uint64_t now_seen;
    {
      std::lock_guard<std::mutex> guard(lock);
      now_seen = records;
    }
    if (now_seen == seen || std::chrono::steady_clock::now() > deadline)
      break;
    seen = now_seen;
    std::this_thread::sleep_for(std::chrono::milliseconds(KC_SETTLE_POLL_MS));
  }
  std::map<uint64_t, KcDispatch> window;
  std::unordered_map<uint64_t, KcSymbol> names;
  uint64_t dropped = 0;
  {
    std::lock_guard<std::mutex> guard(lock);
    window.swap(dispatches);
    names = symbols;
    dropped = over_cap;
    over_cap = 0;
  }
  return kc_write_window(dir ? dir : ".", window, names, uint64_t(getpid()),
                         dropped, nullptr)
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
