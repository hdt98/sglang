"""The kernel window tool (vendor/amd, sonle5/nexus-compiler#643 G36): each window's program-counter
samples, per kernel. A small driver of kc_window_csv.hpp, the tool's writer with no profiler in it,
writes them here; the tool itself builds against the image's SDK (the Containerfile) and samples
only on a GPU.
"""

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "amd"
KERNELS = [
    "Kernel_Id",
    "Kernel_Name",
    "Samples",
    "Issued",
    "VGPR_Count",
    "Accum_VGPR_Count",
    "SGPR_Count",
]
REASONS = ["Kernel_Id", "Kernel_Name", "Kind", "Name", "Samples"]
NAME = 'void gemm<float, 2>("x", int)'
DRIVER = r"""
#include "kc_window_csv.hpp"
int main(int, char** argv) {
    // the window's dispatches: past the cap, a dispatch is refused (its samples unattributed)
    std::unordered_map<uint64_t, uint64_t> dispatches;
    if (!kc_note_dispatch(dispatches, 7, 42, 2) || !kc_note_dispatch(dispatches, 8, 99, 2)) return 2;
    if (kc_note_dispatch(dispatches, 9, 42, 2)) return 3;
    if (!kc_note_dispatch(dispatches, 7, 42, 2)) return 4;  // one it holds is never refused
    // the interval the tool runs: a power of two, never finer than 2^16
    if (!kc_interval_ok(1048576) || !kc_interval_ok(65536) || !kc_interval_ok(1ull << 24)) return 5;
    if (kc_interval_ok(32768) || kc_interval_ok(1048575) || kc_interval_ok(3ull << 20)) return 6;
    // the stop's wait grows with the samples it has seen, within the route's call
    if (kc_settle_ms(0) != 5000 || kc_settle_ms(1350000) != 6350) return 7;
    if (kc_settle_ms(1ull << 40) != 25000) return 8;
    // between windows nothing is kept; a closing window keeps only its own dispatches' samples
    if (kc_notes_dispatches(KcPhase::closed) || !kc_notes_dispatches(KcPhase::open)) return 9;
    if (kc_notes_dispatches(KcPhase::settling)) return 10;
    if (kc_takes_sample(KcPhase::closed, true) || kc_takes_sample(KcPhase::closed, false)) return 11;
    if (!kc_takes_sample(KcPhase::open, true) || kc_takes_sample(KcPhase::open, false)) return 12;
    if (!kc_takes_sample(KcPhase::settling, true) || kc_takes_sample(KcPhase::settling, false)) return 13;
    // a kernel is named as the trace names it: no ".kd", demangled (probe 6's row, trial v6's trace)
    if (kc_kernel_name("_ZN5aiter13allgather_vecIDF16bLi2EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii.kd") !=
        "void aiter::allgather_vec<std::bfloat16_t, 2>(aiter::RankData*, aiter::RankSignals, aiter::Signal*, std::bfloat16_t*, int, int)")
        return 23;
    if (kc_kernel_name("mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1_fp8q_sort_async_gui_v2out_v33.kd") !=
        "mfma_moe1_silu_mul_afp8_wfp4_fp8_t32x128x256_pm1_fp8q_sort_async_gui_v2out_v33")
        return 24;
    if (kc_kernel_name("Cijk_Alik_Bljk_MT256x112x64") != "Cijk_Alik_Bljk_MT256x112x64" || kc_kernel_name(nullptr) != "" ||
        kc_kernel_name("x.kd.y") != "x.kd.y")
        return 25;
    // a window's samples are its dispatch ids', first to last, past the cap too
    KcIdRange range;
    if (range.holds(0) || range.holds(UINT64_MAX)) return 20;
    range.note(12), range.note(10);
    if (!range.holds(10) || !range.holds(11) || !range.holds(12)) return 21;
    if (range.holds(9) || range.holds(13)) return 22;
    // the first window's start begins sampling; a window after a close never starts it again
    KcPhase phase = KcPhase::closed;
    if (kc_close(phase) != KC_NOT_OPEN || phase != KcPhase::closed) return 14;
    if (kc_open(phase, false) != 1 || phase != KcPhase::open) return 15;
    if (kc_open(phase, true) != KC_NOT_CLOSED || phase != KcPhase::open) return 16;
    if (kc_close(phase) != 0 || phase != KcPhase::settling) return 17;
    if (kc_open(phase, true) != KC_NOT_CLOSED || kc_close(phase) != KC_NOT_OPEN) return 18;
    phase = KcPhase::closed;  // the stop, once the window is written
    if (kc_open(phase, true) != 0 || phase != KcPhase::open) return 19;
    // counting never beside sampling: only before the first sampling window, and no window while it runs
    if (kc_count_may_start(false, false) != 0) return 26;
    if (kc_count_may_start(true, false) != KC_SAMPLING_RAN || kc_count_may_start(true, true) != KC_SAMPLING_RAN) return 27;
    if (kc_count_may_start(false, true) != KC_COUNTING) return 28;
    if (kc_window_may_start(true) != KC_COUNTING || kc_window_may_start(false) != 0) return 29;
    // a count whose contexts did not all confirm their stop keeps the guard (#47 review)
    if (kc_still_counting(true) || !kc_still_counting(false)) return 35;
    std::vector<std::string> names = kc_names("FETCH_SIZE, SQ_INSTS_VALU_MFMA_MOPS_F8,,GRBM_GUI_ACTIVE ");
    if (names != std::vector<std::string>{"FETCH_SIZE", "SQ_INSTS_VALU_MFMA_MOPS_F8", "GRBM_GUI_ACTIVE"}) return 30;
    if (!kc_names(nullptr).empty() || !kc_names(" , ").empty()) return 31;
    std::string counted;
    // each counter's instances fold to their sum, largest and count (DC1: GRBM runs once per die)
    KcCounted fetch, busy;
    kc_fold(fetch, 1234567.5);
    kc_fold(busy, 5e9), kc_fold(busy, 7e9), kc_fold(busy, 6e9);
    if (busy.sum != 18e9 || busy.max != 7e9 || busy.instances != 3) return 33;
    KcCounted idle;
    kc_fold(idle, -2.0);
    if (idle.max != -2.0) return 34;  // the first instance sets the largest, whatever its sign
    if (!kc_write_counts(argv[1], {{"FETCH_SIZE", fetch}, {"GRBM_GUI_ACTIVE", busy}},
                         3.0012345678, 1, 2, &counted)) {
        std::fprintf(stderr, "%s\n", counted.c_str());
        return 1;
    }
    std::map<uint64_t, KcKernelSamples> kernels;
    KcKernelSamples &a = kernels[42];
    a.samples = 10, a.issued = 6;
    a.types["MATRIX"] = 4, a.types["VALU"] = 2;
    a.reasons["WAITCNT"] = 3, a.reasons["ARBITER_NOT_WIN"] = 1;
    KcKernelSamples &b = kernels[99];  // no symbol: named by its kernel id
    b.samples = 2, b.issued = 0, b.reasons["OTHER_WAIT"] = 2;
    std::unordered_map<uint64_t, KcSymbol> symbols;
    symbols[42] = KcSymbol{"void gemm<float, 2>(\"x\", int)", 48, 216, 112};
    KcWindowCounts counts;
    counts.samples = 15, counts.unattributed = 3, counts.invalid = 1;
    counts.dispatches = 2, counts.over_cap = 1, counts.interval = 1048576;
    counts.window = 2, counts.sampling_from = 1;
    std::string why;
    if (kc_write_samples(argv[1], kernels, symbols, counts, &why)) return 0;
    std::fprintf(stderr, "%s\n", why.c_str());
    return 1;
}
"""


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    compiler = shutil.which("c++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler here")
    directory = tmp_path_factory.mktemp("kc_window")
    (directory / "driver.cpp").write_text(DRIVER)
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            f"-I{VENDOR}",
            "-o",
            str(directory / "driver"),
            str(directory / "driver.cpp"),
        ],
        check=True,
    )
    return directory / "driver"


def rows(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_a_window_is_written_per_kernel_with_its_reasons(driver, tmp_path):
    subprocess.run([str(driver), str(tmp_path)], check=True)
    fields, kernels = rows(tmp_path / "kc_pc_kernels.csv")
    assert fields == KERNELS and [row["Kernel_Id"] for row in kernels] == ["42", "99"]
    gemm = kernels[0]
    assert gemm["Kernel_Name"] == NAME
    assert (gemm["Samples"], gemm["Issued"]) == ("10", "6")
    assert (gemm["VGPR_Count"], gemm["Accum_VGPR_Count"], gemm["SGPR_Count"]) == (
        "48",
        "216",
        "112",
    )
    assert kernels[1]["Kernel_Name"] == "kernel 99"
    assert (kernels[1]["VGPR_Count"], kernels[1]["SGPR_Count"]) == (
        "",
        "",
    )  # unknown, not 0
    fields, reasons = rows(tmp_path / "kc_pc_reasons.csv")
    assert fields == REASONS
    assert {
        (row["Kernel_Id"], row["Kind"], row["Name"]): int(row["Samples"])
        for row in reasons
    } == {
        ("42", "instruction", "MATRIX"): 4,
        ("42", "instruction", "VALU"): 2,
        ("42", "not_issued", "ARBITER_NOT_WIN"): 1,
        ("42", "not_issued", "WAITCNT"): 3,
        ("99", "not_issued", "OTHER_WAIT"): 2,
    }
    assert (tmp_path / "kc_window_summary.txt").read_text() == (
        "samples 15\nunattributed 3\ninvalid 1\nkernels 2\nwithout_symbol 1\n"
        "dispatches 2\nover_cap 1\ninterval 1048576\nwindow 2\nsampling_from_window 1\n"
    )


def test_a_counting_window_is_written_as_its_totals(driver, tmp_path):
    """#643 G36 rates: each counter's total over the window and the window's
    seconds, GPUs and number; values in full precision, never rounded away."""
    subprocess.run([str(driver), str(tmp_path)], check=True)
    fields, counted = rows(tmp_path / "kc_counts.csv")
    assert fields == ["Counter", "Value", "Max", "Instances"]
    assert [
        (row["Counter"], float(row["Value"]), float(row["Max"]), int(row["Instances"]))
        for row in counted
    ] == [("FETCH_SIZE", 1234567.5, 1234567.5, 1), ("GRBM_GUI_ACTIVE", 18e9, 7e9, 3)]
    assert (tmp_path / "kc_counts_summary.txt").read_text() == (
        "seconds 3.001234568\ngpus 1\ncount_window 2\ncounters 2\n"
    )


def test_counting_never_runs_beside_sampling():
    """The SDK warns that counting beside PC sampling can hang the GPU
    (counters/controller.cpp, pc_sampling/service.cpp at rocm-systems
    6b0e43f): the tool opens a count only before any sampling window and
    while none is open, opens no sampling window while it counts, stops
    the count before its window ends, counts only on its own GPUs, only
    with KC_COUNT=1, and names no counter itself."""
    code = re.sub(r"//[^\n]*", "", (VENDOR / "kc_window.cpp").read_text())
    start = code[code.index("KC_API int kc_count_start") :]
    start = start[: start.index("KC_API", 1)]
    stop = code[code.index("KC_API int kc_count_stop") :]
    stop = stop[: stop.index("KC_API", 1)]
    window = code[code.index("KC_API int kc_window_start") :]
    window = window[: window.index("KC_API", 1)]
    assert re.search(
        r"kc_count_may_start\(sampling \|\| phase != KcPhase::closed, counting\)",
        start,
    )
    assert window.index("kc_window_may_start(counting)") < window.index("kc_open(")
    assert re.search(r"stop_confirmed\(count_contexts\[i\]\)", stop)
    # a stop, or a failed start, that a context did not confirm keeps the guard: no sampling
    # window may open beside a context still counting (#47 review)
    assert "counting = false;" not in start + stop
    assert re.search(
        r"stopped\s*=\s*stop_confirmed\(count_contexts\[i\]\)\s*&&\s*stopped;", stop
    )
    assert re.search(
        r"stopped\s*=\s*stop_confirmed\(count_contexts\[on\[k\]\]\)\s*&&\s*stopped;",
        start,
    )
    # a failed start stops every context it asked to start, the failed one too (the SDK marks
    # it active before its services start, #47 review round 3); stop_confirmed reads one
    # never active as stopped, so a transient failure does not latch the guard (round 2)
    assert "fail(KC_SDK_FAILED, k + 1)" in start and "started ? k + 1 : k" not in start
    confirmed = code[code.index("bool stop_confirmed") :]
    confirmed = confirmed[: confirmed.index("\n}\n")]
    assert (
        "ok(status)" in confirmed
        and "ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND" in confirmed
    )
    assert "ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_STARTED" in confirmed
    assert "counting = kc_still_counting(stopped);" in stop
    assert "counting = kc_still_counting(stopped);" in start
    # a counter set the SDK refuses fails the count, never a window of zeros (#47 review)
    config = code[code.index("void on_count_config") : code.index("struct KcWanted")]
    assert re.search(
        r"!ok\(set_config\(context, found->second\)\)\)\s*config_refused = true;",
        config,
    )
    assert re.search(r"if \(!started \|\| !configured \|\|", start)
    assert "used_gpus.load(" in start and "KC_NO_AGENT" in start
    assert re.search(
        r"if \(used & \(uint64_t\(1\) << i\)\)\s*on\.push_back\(i\);", start
    )
    assert re.search(r'std::getenv\("KC_COUNT"\)', code) and '!= "1"' in code
    # each instance is kept apart and folded per counter (DC1: a sum alone multiplied GRBM by 8)
    assert re.search(
        r"values\[\{records\[i\]\.agent_id\.handle, records\[i\]\.id\}\]", code
    )
    assert "kc_fold(by_counter[reading.first]," in code
    assert "rocprofiler_configure_device_counting_service" in code
    assert "rocprofiler_sample_device_counting_service" in code
    for export in (
        r"KC_API\s+int\s+kc_count_start\(\s*const\s+char\s*\*\s*names\s*\)",
        r"KC_API\s+int\s+kc_count_stop\(\s*const\s+char\s*\*\s*dir\s*\)",
    ):
        assert re.search(export, code), export


def test_a_window_it_can_t_write_says_why(driver, tmp_path):
    found = subprocess.run(
        [str(driver), str(tmp_path / "missing")], capture_output=True, text=True
    )
    assert found.returncode == 1 and "can't write under" in found.stderr


def test_the_tool_samples_and_never_counts_dispatches():
    """G36 trial v12: the SDK's dispatch counting serializes every kernel the process dispatches
    while its context runs, and an engine whose kernels depend on one another running at once hung
    mid-window. The tool samples with the stochastic method only (host-trap wedged an SR-IOV VF,
    ROCm/rocm-systems#13505), at the interval its env names, checked by kc_interval_ok; it exports
    its start, stop and the SDK's entry, and names no counter."""
    source = (VENDOR / "kc_window.cpp").read_text()
    code = re.sub(r"//[^\n]*", "", source)  # what it calls, not what it says
    for export in (
        r"KC_API\s+int\s+kc_window_start\(\s*\)",
        r"KC_API\s+int\s+kc_window_stop\(\s*const\s+char\s*\*\s*dir\s*\)",
        r"KC_API\s+rocprofiler_tool_configure_result_t\s*\*\s*rocprofiler_configure\(",
    ):
        assert re.search(export, code), export
    assert "rocprofiler_configure_pc_sampling_service" in code
    assert "ROCPROFILER_PC_SAMPLING_METHOD_STOCHASTIC" in code
    assert "HOST_TRAP" not in code
    # dispatch counting serializes every kernel (trial v12); the device's own counting does not
    assert not re.search(r"dispatch_counting", code)
    assert "kc_interval_ok(interval)" in code and "KC_PCS_INTERVAL" in code
    # its stop waits as long as its samples need (G36's probe at 2^16 wrote 27M of them)
    assert "kc_settle_ms(sampled)" in code
    assert not re.search(
        r"\b(MfmaUtil|VALUBusy|FETCH_SIZE|GRBM_GUI_ACTIVE|SQ_[A-Z_]+)\b", code
    )
    # G36 probe 3: on the image's ROCr (before ROCm/rocm-systems#10691) a stop then a start left
    # its PC-sampling buffers out of step and the second window's start hung its rank, so the
    # window context starts once and is never stopped; the phases bound each window
    assert "rocprofiler_stop_context(window_context)" not in code
    assert len(re.findall(r"rocprofiler_start_context\(window_context\)", code)) == 1
    assert re.search(r"start\s*=\s*kc_open\(phase,\s*sampling\);", code)
    assert re.search(
        r"start\s*==\s*0\s*\|\|\s*ok\(rocprofiler_start_context\(window_context\)\)",
        code,
    )
    assert re.search(r"if\s*\(start\s*==\s*1\)\s*\{\s*sampling\s*=\s*true;", code)
    assert "kc_notes_dispatches(phase)" in code and "kc_takes_sample(phase" in code
    # G36 probe 5: most samples arrive at the close's flush; a window places them by its dispatch
    # ids, those past the cap included (their samples count as unattributed, never vanish)
    dispatch = code[code.index("void on_dispatch") : code.index("void on_records")]
    assert re.search(
        r"range\.note\(data->dispatch_info\.dispatch_id\);\s*if \(!kc_note_dispatch\(",
        dispatch,
    )
    assert "kc_takes_sample(phase, range.holds(sample->dispatch_id))" in code
    assert re.search(r"range\s*=\s*KcIdRange\{\};", code)
    # probe 5's 3 s decode windows enqueued up to 76,248 dispatches per rank: the default cap holds them
    assert int(re.search(r"size_t cap = (\d+);", code).group(1)) >= 76_248
    # a close stops new dispatches joining, flushes its samples, and writes the window
    stop = code[code.index("KC_API int kc_window_stop") :]
    stop = stop[: stop.index("KC_API", 1)]
    assert re.search(r"kc_close\(phase\)", stop)
    assert "rocprofiler_flush_buffer(buffer)" in stop and "kc_write_samples(" in stop
    # a failed flush answers the SDK's failure, never a complete-looking window (#44 review, finding 3)
    assert re.search(
        r"flushed\s*=\s*ok\(rocprofiler_flush_buffer\(buffer\)\)\s*&&\s*flushed;", stop
    )
    assert re.search(
        r"if \(!flushed\)\s*return KC_SDK_FAILED;\s*return kc_write_samples", stop
    )
    # each symbol is named as the trace names it (#44 review, finding 1)
    assert "KcSymbol{kc_kernel_name(data->kernel_name)" in code
    assert re.search(r"phase\s*=\s*KcPhase::closed;", stop)
    # G36 probe 4: the SDK allocates a buffer's second half only for LOSSLESS, and a flush while
    # sampling runs (every close, now that sampling never stops) sent the next record to DISCARD's
    # empty half, which the image's SDK aborts on
    assert "ROCPROFILER_BUFFER_POLICY_LOSSLESS" in code and "DISCARD" not in code
