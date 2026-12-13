# The kernel-counter window tool (AMD)

A rocprofiler-sdk tool that counts kernels only in windows the compiler opens and closes (sonle5/nexus-compiler#643 G36). The engine loads it at its boot through `ROCP_TOOL_LIBRARIES`, so nothing ever attaches to a running engine: G36 trial v7 showed an attach can hang one. Only that env loads it: an image built with it but booted without it never maps it.

- **`KC_WINDOW_COUNTERS`:** the counters to collect, space-separated. Each agent counts those it has. The compiler's vendor file names the set.
- **`KC_WINDOW_MAX_DISPATCHES`:** the dispatches a window keeps (50,000, about 90 MB of CSV with six counters). A dispatch past it is dropped, its header and its counters alike, and counted in `kc_window_summary.txt` (`over_cap`), so a window's output stays bounded.
- **`kc_window_start()`:** starts counting. Returns 0, or < 0: -1 when no counters are set or the SDK never initialized the tool, -2 when the SDK refused.
- **`kc_window_stop(dir)`:** stops counting, then flushes until no new record arrives, at most 5 s, without syncing a queue. It then writes the window under `dir`:
  - `kc_kernel_trace.csv`;
  - `kc_counter_collection.csv`.
  Both use rocprofv3's own columns, each counter summed over its instances (`kc_window_csv.hpp`). Returns 0, or < 0 (-3 when the write failed).
- **Always on:** the tool records each kernel's name and registers at its code object's load, so a window names kernels loaded before it opened. It writes nothing at exit.

The compiler adapter's attach route calls the two functions in each rank's own process (`attach.py`, a request's `calls`). The Containerfile builds the tool against the SDK the engine's torch loads (core), with that tree as its RPATH.
