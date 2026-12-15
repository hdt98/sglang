// One sampling window's records (sonle5/nexus-compiler#643 G36): each
// kernel's program-counter samples, written as kc_pc_kernels.csv (one row per
// kernel: its samples, how many issued an instruction, its registers) and
// kc_pc_reasons.csv (one row per kernel and reason: a sampled wave's
// instruction type, or why it issued none), with kc_window_summary.txt. A
// kernel whose symbol is unknown is named by its kernel id, its registers left
// empty (unknown, not 0); a sample whose dispatch the window never saw is
// counted as unattributed, never guessed. No profiler here: kc_window.cpp
// fills the records from its SDK.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cxxabi.h>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// A kernel's name as a kernel trace gives it: the SDK's symbol without its
// descriptor suffix (".kd"), demangled where it is a mangled C++ name, else as
// it is. The SDK's own code-object sample does the same; without it a window's
// rows read "_ZN5aiter13allgather_vec...kd" where the trace reads "void
// aiter::allgather_vec<std::bfloat16_t, 2>(...)" (#44 review, finding 1).
inline std::string kc_kernel_name(const char *raw) {
  std::string name = raw ? raw : "";
  if (name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0)
    name.resize(name.size() - 3);
  int status = 0;
  char *demangled =
      abi::__cxa_demangle(name.c_str(), nullptr, nullptr, &status);
  if (status == 0 && demangled)
    name = demangled;
  std::free(demangled);
  return name;
}

struct KcSymbol {
  std::string name;
  uint32_t vgpr = 0, agpr = 0, sgpr = 0;
  bool known = true;
};

struct KcKernelSamples {
  uint64_t samples = 0, issued = 0;
  std::map<std::string, uint64_t> types;   // each sampled instruction's type
  std::map<std::string, uint64_t> reasons; // why a sampled wave issued none
};

// What one window saw apart from its kernels.
// `window` is its number in the process, and `sampling_from` the number of
// the window whose start began the sampling that runs until exit (KcPhase).
struct KcWindowCounts {
  uint64_t samples = 0, unattributed = 0, invalid = 0, dispatches = 0,
           over_cap = 0, interval = 0, window = 0, sampling_from = 0;
};

// The window's record of the dispatch `id`'s kernel, kept if the window holds
// fewer than `cap` dispatches: a window's memory stays bounded, and a sample
// of a dispatch past the cap is unattributed.
inline bool kc_note_dispatch(std::unordered_map<uint64_t, uint64_t> &dispatches,
                             uint64_t id, uint64_t kernel, size_t cap) {
  if (dispatches.count(id) == 0 && dispatches.size() >= cap)
    return false;
  dispatches[id] = kernel;
  return true;
}

// The dispatch ids a window enqueued, first to last, those past its cap
// included. The SDK numbers a process's dispatches from one counter, so a
// sample is the window's when its dispatch id falls in the range, whenever it
// arrives: most arrive at the close's flush (G36 probe 5).
struct KcIdRange {
  uint64_t first = UINT64_MAX, last = 0;
  void note(uint64_t id) {
    first = id < first ? id : first;
    last = id > last ? id : last;
  }
  bool holds(uint64_t id) const { return first <= id && id <= last; }
};

// Where the tool is between and in windows. The sampling context starts at
// the first window and never stops: before ROCm/rocm-systems#10691 (not in
// the image's ROCr) a stop then a start left ROCr's PC-sampling buffers out
// of step, and the next flush spun forever (G36 probe 3: the second window's
// start hung its rank). An open window notes its dispatches; a settling one
// (from its stop) notes none. Both take the samples of their range; a closed
// window takes none.
enum class KcPhase { closed, open, settling };
inline bool kc_notes_dispatches(KcPhase phase) {
  return phase == KcPhase::open;
}
inline bool kc_takes_sample(KcPhase phase, bool in_window) {
  return phase != KcPhase::closed && in_window;
}
constexpr int KC_NOT_CLOSED = -4, KC_NOT_OPEN = -5;
// Opens a window: KC_NOT_CLOSED while one is open, else 1 when its start must
// begin sampling (no window began it yet), 0 when sampling runs already.
inline int kc_open(KcPhase &phase, bool sampling) {
  if (phase != KcPhase::closed)
    return KC_NOT_CLOSED;
  phase = KcPhase::open;
  return sampling ? 0 : 1;
}
// Closes the open window to new dispatches (KC_NOT_OPEN when none is open);
// its stop sets it closed once its samples are written.
inline int kc_close(KcPhase &phase) {
  if (phase != KcPhase::open)
    return KC_NOT_OPEN;
  phase = KcPhase::settling;
  return 0;
}

// A sampling interval the tool runs: a power of two of at least 2^16 cycles.
// On MI350X 2^20 cost a matmul loop 7% (2.4M samples a minute) and 2^16
// 2.06x (27M), and both ran to the end (G36's probes of 2026-12-15); the
// vendor file picks one, finer is untested.
constexpr uint64_t KC_FINEST_INTERVAL = 1ull << 16;
inline bool kc_interval_ok(uint64_t interval) {
  return interval >= KC_FINEST_INTERVAL && (interval & (interval - 1)) == 0;
}

// How long a window's stop waits for its samples to settle: 5 s, and 1 ms
// more per 1000 samples it has seen (a finer interval delivers more), at most
// 25 s so the stop answers within the route's 30 s call.
inline int kc_settle_ms(uint64_t samples) {
  uint64_t wait = 5000 + samples / 1000;
  return int(wait < 25000 ? wait : 25000);
}

inline std::string kc_quote(const std::string &text) {
  std::string out = "\"";
  for (char c : text)
    out += c == '"' ? std::string("\"\"") : std::string(1, c);
  return out + "\"";
}

// Writes the window under `dir`; false, with why, when it can't.
inline bool
kc_write_samples(const std::string &dir,
                 const std::map<uint64_t, KcKernelSamples> &kernels,
                 const std::unordered_map<uint64_t, KcSymbol> &symbols,
                 const KcWindowCounts &counts, std::string *why) {
  std::ofstream table(dir + "/kc_pc_kernels.csv"),
      reasons(dir + "/kc_pc_reasons.csv"),
      summary(dir + "/kc_window_summary.txt");
  if (!table || !reasons || !summary) {
    if (why)
      *why = "can't write under " + dir;
    return false;
  }
  table << "\"Kernel_Id\",\"Kernel_Name\",\"Samples\",\"Issued\","
           "\"VGPR_Count\",\"Accum_VGPR_Count\",\"SGPR_Count\"\n";
  reasons << "\"Kernel_Id\",\"Kernel_Name\",\"Kind\",\"Name\",\"Samples\"\n";
  uint64_t unnamed = 0;
  for (const auto &[id, kernel] : kernels) {
    auto found = symbols.find(id);
    KcSymbol symbol = found != symbols.end() ? found->second : KcSymbol{};
    if (found == symbols.end())
      symbol.known = false, ++unnamed;
    if (symbol.name.empty())
      symbol.name = "kernel " + std::to_string(id);
    std::string registers = symbol.known ? std::to_string(symbol.vgpr) + "," +
                                               std::to_string(symbol.agpr) +
                                               "," + std::to_string(symbol.sgpr)
                                         : std::string(",,");
    std::string name = kc_quote(symbol.name);
    table << id << "," << name << "," << kernel.samples << "," << kernel.issued
          << "," << registers << "\n";
    for (const auto &[type, n] : kernel.types)
      reasons << id << "," << name << ",\"instruction\"," << kc_quote(type)
              << "," << n << "\n";
    for (const auto &[reason, n] : kernel.reasons)
      reasons << id << "," << name << ",\"not_issued\"," << kc_quote(reason)
              << "," << n << "\n";
  }
  summary << "samples " << counts.samples << "\nunattributed "
          << counts.unattributed << "\ninvalid " << counts.invalid
          << "\nkernels " << kernels.size() << "\nwithout_symbol " << unnamed
          << "\ndispatches " << counts.dispatches << "\nover_cap "
          << counts.over_cap << "\ninterval " << counts.interval << "\nwindow "
          << counts.window << "\nsampling_from_window " << counts.sampling_from
          << "\n";
  table.flush();
  reasons.flush();
  summary.flush();
  if (!table || !reasons || !summary) {
    if (why)
      *why = "a write under " + dir + " failed";
    return false;
  }
  return true;
}

// Device counting (sonle5/nexus-compiler#643 G36, the window's achieved rates):
// the GPU's own counters read over a window, totals for the whole GPU, never
// per kernel and never per dispatch (the SDK's device counting service
// serializes nothing). It never overlaps sampling: the SDK warns that counting
// beside PC sampling can hang the GPU, so counting opens only before the first
// sampling window, and no sampling window opens while counting runs.
constexpr int KC_SAMPLING_RAN = -6, KC_COUNTING = -7, KC_NO_COUNTER = -8,
              KC_NO_AGENT = -9;
inline int kc_count_may_start(bool sampled, bool counting) {
  return sampled ? KC_SAMPLING_RAN : counting ? KC_COUNTING : 0;
}
// Whether the count still holds the guard after its contexts were asked to
// stop: a context that did not confirm its stop may still be counting, so
// the guard stays for the rest of the process (no sampling window, no count;
// #47 review).
inline bool kc_still_counting(bool all_stopped) { return !all_stopped; }
inline int kc_window_may_start(bool counting) {
  return counting ? KC_COUNTING : 0;
}

// The counter names a call names, split on commas or spaces; empty ones
// dropped.
inline std::vector<std::string> kc_names(const char *text) {
  std::vector<std::string> names;
  std::string name;
  for (const char *c = text ? text : "";; ++c) {
    if (*c == ',' || *c == ' ' || *c == '\0') {
      if (!name.empty())
        names.push_back(name);
      name.clear();
      if (*c == '\0')
        break;
    } else {
      name += *c;
    }
  }
  return names;
}

// A counter over a window, from each of its instances' change: their sum,
// their largest, and how many. Counts of work (bytes, operations) add over
// instances; a busy-cycle counter such as GRBM_GUI_ACTIVE runs once per die
// and is read as its largest (the SDK's own formulas reduce it with max), so
// the sum alone would multiply it by the dies (DC1: 8 on MI350X).
struct KcCounted {
  double sum = 0, max = 0;
  size_t instances = 0;
};
inline void kc_fold(KcCounted &counted, double change) {
  counted.sum += change;
  counted.max = counted.instances ? std::max(counted.max, change) : change;
  ++counted.instances;
}

// One counting window as kc_counts.csv (each counter's Value, the sum of its
// instances' changes over the window and the rank's GPUs, in the counter's
// own unit; Max, the largest instance's; Instances) and kc_counts_summary.txt
// (its seconds, GPUs and number in the process).
inline bool
kc_write_counts(const std::string &dir,
                const std::vector<std::pair<std::string, KcCounted>> &totals,
                double seconds, size_t gpus, uint64_t window,
                std::string *why) {
  std::ofstream table(dir + "/kc_counts.csv"),
      summary(dir + "/kc_counts_summary.txt");
  if (!table || !summary) {
    if (why)
      *why = "can't write under " + dir;
    return false;
  }
  table << "\"Counter\",\"Value\",\"Max\",\"Instances\"\n";
  char value[64], max[64];
  for (const auto &[name, total] : totals) {
    std::snprintf(value, sizeof(value), "%.17g", total.sum);
    std::snprintf(max, sizeof(max), "%.17g", total.max);
    table << kc_quote(name) << "," << value << "," << max << ","
          << total.instances << "\n";
  }
  std::snprintf(value, sizeof(value), "%.9f", seconds);
  summary << "seconds " << value << "\ngpus " << gpus << "\ncount_window "
          << window << "\ncounters " << totals.size() << "\n";
  table.flush();
  summary.flush();
  if (!table || !summary) {
    if (why)
      *why = "a write under " + dir + " failed";
    return false;
  }
  return true;
}
