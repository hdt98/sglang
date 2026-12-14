"""The kernel-counter window tool (vendor/amd, sonle5/nexus-compiler#643 G36): its window CSVs carry
rocprofv3's own columns, so a reader of rocprofv3's CSV output reads them unchanged. A small driver
of kc_window_csv.hpp, the tool's writer with no profiler in it, writes them here; the tool itself
builds against the image's SDK (the Containerfile) and counts only on a GPU.
"""

import csv
import re
import shutil
import subprocess
from pathlib import Path

import pytest

VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "amd"
TRACE = [
    "Kind",
    "Agent_Id",
    "Queue_Id",
    "Stream_Id",
    "Thread_Id",
    "Dispatch_Id",
    "Kernel_Id",
    "Kernel_Name",
    "Correlation_Id",
    "Start_Timestamp",
    "End_Timestamp",
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
    "SGPR_Count",
    "Workgroup_Size_X",
    "Workgroup_Size_Y",
    "Workgroup_Size_Z",
    "Grid_Size_X",
    "Grid_Size_Y",
    "Grid_Size_Z",
]
COUNTS = [
    "Correlation_Id",
    "Dispatch_Id",
    "Agent_Id",
    "Queue_Id",
    "Process_Id",
    "Thread_Id",
    "Grid_Size",
    "Kernel_Id",
    "Kernel_Name",
    "Workgroup_Size",
    "LDS_Block_Size",
    "Scratch_Size",
    "VGPR_Count",
    "Accum_VGPR_Count",
    "SGPR_Count",
    "Counter_Name",
    "Counter_Value",
    "Start_Timestamp",
    "End_Timestamp",
]
NAME = 'void gemm<float, 2>("x", int)'
DRIVER = r"""
#include "kc_window_csv.hpp"
int main(int, char** argv) {
    std::map<uint64_t, KcDispatch> window;
    KcDispatch a;
    a.dispatch_id = 7, a.kernel_id = 42, a.correlation_id = 3, a.queue_id = 1;
    a.start = 1000, a.end = 6000, a.agent_node = 2, a.lds = 73728, a.scratch = 16;
    a.grid[0] = 2560, a.grid[1] = 8, a.grid[2] = 1, a.block[0] = 128, a.block[1] = 1, a.block[2] = 1;
    a.counters["FETCH_SIZE"] += 9014.5;
    a.counters["FETCH_SIZE"] += 1.0;  // a second instance of the same counter
    a.counters["MfmaUtil"] += 12.25;
    a.has_header = true;
    window[7] = a;
    KcDispatch b;
    b.dispatch_id = 8, b.kernel_id = 99, b.start = 7000, b.end = 9000, b.agent_node = 2;
    b.has_header = true;
    window[8] = b;
    KcDispatch c;  // its counters came, its header never did: no time, no launch shape
    c.dispatch_id = 9, c.kernel_id = 42;
    c.counters["MfmaUtil"] += 1.0;
    window[9] = c;
    std::unordered_map<uint64_t, KcSymbol> symbols;
    symbols[42] = KcSymbol{"void gemm<float, 2>(\"x\", int)", 48, 216, 112};
    // a full window: a dispatch past its cap is refused, its header and its values alike, and
    // the caller counts it once; a dispatch already in it still takes its values
    std::map<uint64_t, KcDispatch> full;
    uint64_t over_cap = 0;
    kc_slot(full, 1, 2)->has_header = true;
    kc_slot(full, 2, 2)->has_header = true;
    if (kc_slot(full, 3, 2) != nullptr || kc_slot(full, 3, 2) != nullptr) return 2;
    ++over_cap;  // dispatch 3's header, refused
    if (kc_slot(full, 1, 2) == nullptr || full.size() != 2) return 3;
    std::string why;
    if (kc_write_window(argv[1], window, symbols, 551, over_cap, &why)) return 0;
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


def test_a_window_is_written_in_rocprofv3_s_columns(driver, tmp_path):
    subprocess.run([str(driver), str(tmp_path)], check=True)
    fields, trace = rows(tmp_path / "kc_kernel_trace.csv")
    assert fields == TRACE and [row["Dispatch_Id"] for row in trace] == ["7", "8"]
    gemm = trace[0]
    assert gemm["Kernel_Name"] == NAME and gemm["Agent_Id"] == "Agent 2"
    assert [gemm[f"Grid_Size_{axis}"] for axis in "XYZ"] == ["2560", "8", "1"]
    assert [gemm[f"Workgroup_Size_{axis}"] for axis in "XYZ"] == ["128", "1", "1"]
    assert (gemm["VGPR_Count"], gemm["Accum_VGPR_Count"], gemm["SGPR_Count"]) == (
        "48",
        "216",
        "112",
    )
    assert (gemm["LDS_Block_Size"], gemm["Scratch_Size"]) == ("73728", "16")
    assert (gemm["Start_Timestamp"], gemm["End_Timestamp"]) == ("1000", "6000")
    assert trace[1]["Kernel_Name"] == "kernel 99"  # no symbol: named by its kernel id
    assert (trace[1]["VGPR_Count"], trace[1]["SGPR_Count"]) == (
        "",
        "",
    )  # unknown, not 0
    assert (tmp_path / "kc_window_summary.txt").read_text() == (
        "dispatches 2\nwithout_header 1\nwithout_symbol 1\nover_cap 1\n"
    )
    fields, counts = rows(tmp_path / "kc_counter_collection.csv")
    assert fields == COUNTS
    assert {
        (row["Dispatch_Id"], row["Counter_Name"]): float(row["Counter_Value"])
        for row in counts
    } == {
        ("7", "FETCH_SIZE"): 9015.5,
        ("7", "MfmaUtil"): 12.25,
    }  # summed over its instances
    assert counts[0]["Grid_Size"] == "20480" and counts[0]["Workgroup_Size"] == "128"
    assert counts[0]["Kernel_Name"] == NAME and counts[0]["Process_Id"] == "551"


def test_a_window_it_can_t_write_says_why(driver, tmp_path):
    found = subprocess.run(
        [str(driver), str(tmp_path / "missing")], capture_output=True, text=True
    )
    assert found.returncode == 1 and "can't write under" in found.stderr


def test_the_tool_exports_its_api_and_names_no_counter():
    """The compiler's vendor file names the functions and each window's counters, which the
    route passes to kc_window_start: the tool defines those functions and the SDK's entry, reads
    no counter from its env, and names no counter."""
    source = (VENDOR / "kc_window.cpp").read_text()
    for export in (
        r"KC_API\s+int\s+kc_window_start\(\s*const\s+char\s*\*\s*counters\s*\)",
        r"KC_API\s+int\s+kc_window_stop\(\s*const\s+char\s*\*\s*dir\s*\)",
        r"KC_API\s+rocprofiler_tool_configure_result_t\s*\*\s*rocprofiler_configure\(",
    ):
        assert re.search(export, source), export
    assert "KC_WINDOW_COUNTERS" not in source
    assert not re.search(
        r"\b(MfmaUtil|VALUBusy|FETCH_SIZE|GRBM_GUI_ACTIVE|SQ_[A-Z_]+)\b", source
    )
