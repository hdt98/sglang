// One counting window's records, written in rocprofv3's own CSV columns: a
// kernel trace (one row per dispatch) and a counter collection (one row per
// dispatch and counter, the counter summed over its instances, as rocprofv3
// writes it). A reader of rocprofv3's CSV output reads these unchanged. A
// kernel whose symbol is unknown has its registers left empty (unknown, not 0),
// and a dispatch whose header record never came (no time, no launch shape) is
// left out and counted in kc_window_summary.txt, as are the dispatches a full
// window dropped (kc_slot). No profiler here: kc_window.cpp fills the records
// from its SDK.
#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>

struct KcSymbol {
  std::string name;
  uint32_t vgpr = 0, agpr = 0, sgpr = 0;
  bool known = true;
};

struct KcDispatch {
  uint64_t dispatch_id = 0, kernel_id = 0, correlation_id = 0, queue_id = 0;
  uint64_t start = 0, end = 0;
  uint32_t agent_node = 0, lds = 0, scratch = 0;
  uint32_t grid[3] = {0, 0, 0}, block[3] = {0, 0, 0};
  std::map<std::string, double> counters; // each summed over its instances
  bool has_header = false;                // its time and launch shape came
};

// The window's record of dispatch `id`, made if the window holds fewer than
// `cap` dispatches, or null once it is full: a window's output stays bounded,
// and a dispatch past the cap loses its header and its counters alike. Its
// caller counts the dispatches it dropped, once each, at their header.
inline KcDispatch *kc_slot(std::map<uint64_t, KcDispatch> &window, uint64_t id,
                           size_t cap) {
  auto found = window.find(id);
  if (found != window.end())
    return &found->second;
  if (window.size() >= cap)
    return nullptr;
  return &window[id];
}

inline std::string kc_quote(const std::string &text) {
  std::string out = "\"";
  for (char c : text)
    out += c == '"' ? std::string("\"\"") : std::string(1, c);
  return out + "\"";
}

inline std::string kc_value(double value) {
  char text[64];
  std::snprintf(text, sizeof(text), "%.6f", value);
  return text;
}

// Writes <dir>/kc_kernel_trace.csv and <dir>/kc_counter_collection.csv; false,
// with why, when it can't. A dispatch whose kernel has no symbol is named by
// its kernel id.
inline bool
kc_write_window(const std::string &dir,
                const std::map<uint64_t, KcDispatch> &dispatches,
                const std::unordered_map<uint64_t, KcSymbol> &symbols,
                uint64_t pid, uint64_t over_cap, std::string *why) {
  std::ofstream trace(dir + "/kc_kernel_trace.csv"),
      counts(dir + "/kc_counter_collection.csv"),
      summary(dir + "/kc_window_summary.txt");
  if (!trace || !counts || !summary) {
    if (why)
      *why = "can't write under " + dir;
    return false;
  }
  trace
      << "\"Kind\",\"Agent_Id\",\"Queue_Id\",\"Stream_Id\",\"Thread_Id\","
         "\"Dispatch_Id\","
         "\"Kernel_Id\",\"Kernel_Name\",\"Correlation_Id\",\"Start_Timestamp\","
         "\"End_Timestamp\",\"LDS_Block_Size\",\"Scratch_Size\",\"VGPR_Count\","
         "\"Accum_VGPR_Count\",\"SGPR_Count\",\"Workgroup_Size_X\",\"Workgroup_"
         "Size_Y\","
         "\"Workgroup_Size_Z\",\"Grid_Size_X\",\"Grid_Size_Y\",\"Grid_Size_"
         "Z\"\n";
  counts << "\"Correlation_Id\",\"Dispatch_Id\",\"Agent_Id\",\"Queue_Id\","
            "\"Process_Id\","
            "\"Thread_Id\",\"Grid_Size\",\"Kernel_Id\",\"Kernel_Name\","
            "\"Workgroup_Size\","
            "\"LDS_Block_Size\",\"Scratch_Size\",\"VGPR_Count\",\"Accum_VGPR_"
            "Count\","
            "\"SGPR_Count\",\"Counter_Name\",\"Counter_Value\",\"Start_"
            "Timestamp\","
            "\"End_Timestamp\"\n";
  uint64_t written = 0, headless = 0, unnamed = 0;
  for (const auto &[id, d] : dispatches) {
    if (!d.has_header) {
      ++headless;
      continue;
    }
    ++written;
    auto found = symbols.find(d.kernel_id);
    KcSymbol symbol = found != symbols.end() ? found->second : KcSymbol{};
    if (found == symbols.end())
      symbol.known = false, ++unnamed;
    if (symbol.name.empty())
      symbol.name = "kernel " + std::to_string(d.kernel_id);
    std::string agent = kc_quote("Agent " + std::to_string(d.agent_node));
    std::string registers = symbol.known ? std::to_string(symbol.vgpr) + "," +
                                               std::to_string(symbol.agpr) +
                                               "," + std::to_string(symbol.sgpr)
                                         : std::string(",,");
    std::string resources = std::to_string(d.lds) + "," +
                            std::to_string(d.scratch) + "," + registers;
    trace << kc_quote("KERNEL_DISPATCH") << "," << agent << "," << d.queue_id
          << ",0," << pid << "," << d.dispatch_id << "," << d.kernel_id << ","
          << kc_quote(symbol.name) << "," << d.correlation_id << "," << d.start
          << "," << d.end << "," << resources << "," << d.block[0] << ","
          << d.block[1] << "," << d.block[2] << "," << d.grid[0] << ","
          << d.grid[1] << "," << d.grid[2] << "\n";
    uint64_t grid = uint64_t(d.grid[0]) * d.grid[1] * d.grid[2];
    uint64_t block = uint64_t(d.block[0]) * d.block[1] * d.block[2];
    for (const auto &[name, value] : d.counters)
      counts << d.correlation_id << "," << d.dispatch_id << "," << agent << ","
             << d.queue_id << "," << pid << "," << pid << "," << grid << ","
             << d.kernel_id << "," << kc_quote(symbol.name) << "," << block
             << "," << resources << "," << kc_quote(name) << ","
             << kc_value(value) << "," << d.start << "," << d.end << "\n";
  }
  summary << "dispatches " << written << "\nwithout_header " << headless
          << "\nwithout_symbol " << unnamed << "\nover_cap " << over_cap
          << "\n";
  trace.flush();
  counts.flush();
  summary.flush();
  if (!trace || !counts || !summary) {
    if (why)
      *why = "a write under " + dir + " failed";
    return false;
  }
  return true;
}
