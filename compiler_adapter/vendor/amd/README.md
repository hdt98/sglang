# The kernel window tool (AMD)

A rocprofiler-sdk tool that samples kernels' program counters only in windows the compiler opens and closes (sonle5/nexus-compiler#643 G36). The engine loads it at its boot through `ROCP_TOOL_LIBRARIES`, so nothing ever attaches to a running engine: G36 trial v7 showed an attach can hang one. Only that env loads it: an image built with it but booted without it never maps it.

**It samples; it doesn't count dispatches.** The SDK's dispatch counting serializes every kernel the process dispatches while its context runs, and an engine whose kernels depend on one another running at once hung mid-window (G36 trial v12). Stochastic PC sampling reads the waves as they run and serializes nothing. Host-trap is never used: it wedged an SR-IOV VF in ROCm/rocm-systems#13505.

- **`KC_PCS_INTERVAL`:** the sampling interval in cycles, the vendor file's, default 1048576 (2^20). It must be a power of two of at least 2^16. On MI350X, 2^20 cost a matmul loop 7% (2.4M samples a minute) and 2^16 cost 2.06x (27M), and both ran to the end (G36's probes of 2026-12-15). Finer is untested. Any other value leaves the tool unready, and every window then reads not ready.
- **`ROCPROFILER_PC_SAMPLING_BETA_ENABLED=1`:** the SDK refuses PC sampling without it (`ERROR_NOT_IMPLEMENTED`, G36 probe 2), so the vendor file's boot env sets it. The tool names the SDK's refusal at boot when no GPU takes its sampling.
- **`KC_WINDOW_MAX_DISPATCHES`:** how many dispatches a window maps to their kernels (200,000; G36 probe 5's 3 s decode windows enqueued 72,000-76,000). A sample of a dispatch past the cap counts as unattributed, so a window's memory stays bounded.
- **Which samples are a window's:** those of the dispatches it enqueued, by id range (`KcIdRange`): the SDK numbers a process's dispatches from one counter. Most samples arrive at the close's flush, after the window stopped noting dispatches, and are still placed. Invalid samples carry no dispatch and count while a window is open or settles.
- **`kc_window_start()`:** opens a window. The first also starts sampling, which then runs until the process exits: on the image's ROCr, which predates ROCm/rocm-systems#10691, a stop then a start left its PC-sampling buffers out of step, and the second window's start hung its rank (G36 probe 3). Between windows samples are dropped. Its buffer is LOSSLESS: the SDK allocates the half that takes records during a flush only for that policy, and under DISCARD a flush while sampling ran aborted a rank (G36 probe 4). It returns 0, or < 0: -1 when sampling never configured, -2 when the SDK refused, -4 when a window is already open.
- **`kc_window_stop(dir)`:** closes the window: no new dispatch joins it, and only its own dispatches' samples still count. It flushes until no new one arrives, waiting 5 s plus 1 ms per 1,000 samples the window has seen, at most 25 s (`kc_settle_ms`), within the route's 30 s call. Samples are folded per kernel as they arrive, so the write is small and the rank keeps serving. It then writes the window under `dir` (`kc_window_csv.hpp`). It returns 0, -2 when the SDK refused a flush (the window is closed and nothing is written), -3 when the write failed, or -5 when no window is open. The files:
  - `kc_pc_kernels.csv`: one row per kernel, with its samples, how many issued an instruction, and its registers;
  - `kc_pc_reasons.csv`: one row per kernel and reason, either a sampled instruction's type or why a sampled wave issued none;
  - `kc_window_summary.txt`: the window's samples, unattributed, invalid, dispatches, over-cap and interval, then `window` (its number in the process) and `sampling_from_window` (the window whose start began the sampling, which has run since then and runs until the process exits).
- **Device counting** (`KC_COUNT=1` in the boot env; sonle5/nexus-compiler#643 G36, a window's achieved rates):
  - **What it reads:** the GPU's own counters over a window, through the SDK's device counting service. That service reads them on its own profile queue and serializes no kernel, unlike dispatch counting, which hung an engine in trial v12. The values are totals for the whole GPU, never per kernel.
  - **Where:** each rank counts only the GPUs it has dispatched to (it traces its dispatches' agents), so two ranks never count one GPU.
  - **`kc_count_start(names)`** opens a count with the counters `names` names (commas or spaces; the vendor file's, never the tool's). It returns 0, or < 0:
    - -1: no `KC_COUNT=1`;
    - -6: sampling has run in this process;
    - -7: a count is open;
    - -9: no dispatch has been seen yet;
    - -8: a GPU offers no counter of that name;
    - -2: the SDK refused.
  - **`kc_count_stop(dir)`** reads the counters again and stops the count. It writes `kc_counts.csv` (per counter: `Value`, the sum of its instances' changes over the window, in its own unit; `Max`, the largest instance's change; `Instances`). A count of work, such as bytes or operations, is its `Value`. A busy-cycle counter that runs once per die, such as GRBM_GUI_ACTIVE, is its `Max`, as the SDK's own formulas reduce it; DC1's sum was 8 dies' worth on MI350X and `kc_counts_summary.txt` (`seconds`, `gpus`, `count_window`, `counters`). It returns 0, or < 0:
    - -5: no count is open;
    - -2: a read or stop failed, and nothing is written;
    - -3: the write failed.
  - **Never beside sampling.** The SDK warns that counting beside PC sampling can hang the GPU. A count opens only before the process's first sampling window, and while a count is open, `kc_window_start` answers -7. If a counting context doesn't confirm its stop, it may still be counting, so the guard stays for the rest of the process: no sampling window, no count. If the SDK refuses a GPU's counter set, the count fails (-2) rather than writing a window of zeros.
- **Always on:** the tool records each kernel's name and registers when its code object loads, so a window names kernels loaded before it opened. A name is the trace's form (`kc_kernel_name`): the SDK's `.kd` suffix dropped, a mangled C++ name demangled, as the SDK's own code-object sample does. It writes nothing at exit.
- **Every rank configures every GPU the same way** when it boots. The SDK lets processes share a GPU on one configuration, and each process gets only its own kernels' samples.

The compiler adapter's attach route calls the two functions in each rank's own process (`attach.py`, a request's `calls`). The Containerfile builds the tool against the SDK the engine's torch loads (core), with that tree as its RPATH.
