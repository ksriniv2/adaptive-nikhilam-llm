#!/usr/bin/env python3
"""
Yosys 0.72 + ASAP7 7.5T RVT Synthesis, Formal RTL SAT Equivalence,
and CXXRTL Compiled RTL Simulation Flow.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _find_yosys() -> Path:
    env_bin = os.environ.get("YOSYS_BIN")
    if env_bin:
        return Path(env_bin)
    local_bin = ROOT / ".eda-venv" / "bin" / "yowasp-yosys"
    if local_bin.exists():
        return local_bin
    which_bin = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if which_bin:
        return Path(which_bin)
    return local_bin


def _find_cxxrtl_inc(yosys_bin: Path) -> Path:
    candidates = list((yosys_bin.resolve().parents[1]).glob("lib/python*/site-packages/yowasp_yosys/share/include/backends/cxxrtl/runtime"))
    if candidates:
        return candidates[0]
    return ROOT / ".eda-venv" / "lib" / "python3.12" / "site-packages" / "yowasp_yosys" / "share" / "include" / "backends" / "cxxrtl" / "runtime"


YOSYS = _find_yosys()
CXXRTL_INC = _find_cxxrtl_inc(YOSYS)

SEQ_LIB = ROOT / "hardware" / "asap7" / "asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib"
COMB_LIBS = [
    ROOT / "hardware" / "asap7" / "asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib",
    ROOT / "hardware" / "asap7" / "asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib",
    ROOT / "hardware" / "asap7" / "asap7sc7p5t_AO_RVT_TT_nldm_211120.lib",
    ROOT / "hardware" / "asap7" / "asap7sc7p5t_OA_RVT_TT_nldm_211120.lib",
]
ALL_LIBS = [SEQ_LIB] + COMB_LIBS
SYNTH_DIR = ROOT / "hardware" / "synth"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

DESIGNS = [
    ("conventional_mac_int4", "Uncentered (W*X)", "conventional_mac_int4.sv", "conventional_mac_int4", ""),
    ("conventional_unsigned_bypass_mac_int4", "Uncentered (W*X)", "conventional_unsigned_bypass_mac_int4.sv", "conventional_unsigned_bypass_mac_int4", ""),
    ("nikhilam_mac_int4_uncentered", "Uncentered (W*X)", "nikhilam_mac_int4.sv", "nikhilam_mac_int4", "-chparam CENTERED_MODE 0"),
    ("conventional_centered_baseline_mac_int4", "Centered ((W-8)(X-8))", "conventional_centered_baseline_mac_int4.sv", "conventional_centered_baseline_mac_int4", ""),
    ("conventional_centered_mac_int4", "Centered ((W-8)(X-8))", "conventional_centered_mac_int4.sv", "conventional_centered_mac_int4", ""),
    ("nikhilam_mac_int4_centered", "Centered ((W-8)(X-8))", "nikhilam_mac_int4.sv", "nikhilam_mac_int4", "-chparam CENTERED_MODE 1"),
]


def run_yosys_synth(delay_target_ps: int = 1000):
    print(f"\n=== YOSYS ASAP7 7.5T RVT SYNTHESIS (ABC Delay Target = {delay_target_ps} ps) ===")
    comb_flags = " ".join(f"-liberty {p}" for p in COMB_LIBS)
    all_flags = " ".join(f"-liberty {p}" for p in ALL_LIBS)
    nand2_xp33_area = 0.05832  # asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib NAND2xp33_ASAP7_75t_R

    summary = []
    for tag, mode, sv_name, top, chparam in DESIGNS:
        sv_path = ROOT / "hardware" / "rtl" / sv_name
        netlist_path = SYNTH_DIR / f"{tag}_asap7_netlist.v"
        log_path = SYNTH_DIR / f"{tag}_yosys_synth.log"
        script = f"""
read_verilog -sv {sv_path}
hierarchy -top {top} {chparam}
rename {top} {tag}
proc; opt; memory; opt; fsm; opt; techmap; opt
dfflibmap -liberty {SEQ_LIB}
abc -D {delay_target_ps} {comb_flags} -script "+strash;ifraig;scorr;dc2;dretime;strash;&get -n;&dch -f;&nf {{D}};&put;stime"
clean; opt_clean -purge
stat {all_flags}
write_verilog -noattr {netlist_path}
"""
        proc = subprocess.run([str(YOSYS), "-p", script], capture_output=True, text=True)
        log_text = proc.stdout + "\n" + proc.stderr
        log_path.write_text(log_text)
        if proc.returncode != 0:
            raise RuntimeError(f"Synthesis failed for {tag}:\n{log_text[-800:]}")

        area_m = re.search(r"Chip area for module.*:\s+([\d.]+)", log_text)
        seq_m = re.search(r"used for sequential elements:\s+([\d.]+)\s+\(([\d.]+)%\)", log_text)
        stime_m = re.search(r"ABC:.*Gates =\s+(\d+).*Area =\s+([\d.]+).*Delay =\s+([\d.]+)\s+ps", log_text)
        cells_m = re.search(r"^\s+(\d+)\s+[\d.]+\s+cells$", log_text, re.M)
        area_um2 = float(area_m.group(1))
        seq_area = float(seq_m.group(1))
        seq_pct = float(seq_m.group(2))
        cells = int(cells_m.group(1))
        comb_gates = int(stime_m.group(1))
        delay_ps = float(stime_m.group(3))
        ge = area_um2 / nand2_xp33_area
        slack_ps = 1000.0 - delay_ps
        row = {
            "tag": tag,
            "mode": mode,
            "cells": cells,
            "comb_gates": comb_gates,
            "area_um2": area_um2,
            "seq_area_um2": seq_area,
            "seq_pct": seq_pct,
            "ge": ge,
            "delay_ps": delay_ps,
            "slack_1ghz_ps": slack_ps,
        }
        summary.append(row)
        print(
            f"{tag:<40} | {mode:<20} | cells={cells:3d} (comb={comb_gates:3d}) | "
            f"area={area_um2:6.3f} um^2 | GE={ge:5.1f} | delay={delay_ps:6.2f} ps | slack={slack_ps:+6.2f} ps"
        )
    return summary


def run_yosys_formal_sat():
    print("\n=== YOSYS FORMAL RTL SAT EQUIVALENCE CHECKS ===")
    pairs = [
        ("conventional_mac_int4", "", "nikhilam_mac_int4", "-chparam CENTERED_MODE 0", "Uncentered: Conventional vs Nikhilam"),
        ("conventional_mac_int4", "", "conventional_unsigned_bypass_mac_int4", "", "Uncentered: Conventional vs Direct Bypass"),
        ("conventional_centered_baseline_mac_int4", "", "conventional_centered_mac_int4", "", "Centered: Baseline vs Conv Bypass"),
        ("conventional_centered_baseline_mac_int4", "", "nikhilam_mac_int4", "-chparam CENTERED_MODE 1", "Centered: Baseline vs Nikhilam"),
    ]
    all_logs = []
    for gold_mod, gold_param, gate_mod, gate_param, desc in pairs:
        gold_sv = ROOT / "hardware" / "rtl" / f"{gold_mod}.sv"
        gate_sv = ROOT / "hardware" / "rtl" / f"{gate_mod}.sv"
        del_flags = "delete gate/zero_bypass_flag gate/unit_bypass_flag gate/active_mult_flag\nproc; opt"
        script = f"""
read_verilog -sv {gold_sv}
rename {gold_mod} gold
read_verilog -sv {gate_sv}
{f"chparam -set CENTERED_MODE {gate_param.split()[-1]} {gate_mod}" if gate_param else ""}
rename {gate_mod} gate
{del_flags}
miter -equiv -flatten -make_outputs -ignore_gold_x gold gate miter_mac
hierarchy -top miter_mac
flatten; opt
async2sync
sat -seq 5 -prove trigger 0 -set-at 1 in_rst_n 0 -set-at 2 in_rst_n 1 -set-at 3 in_rst_n 1 -set-at 4 in_rst_n 1 -set-at 5 in_rst_n 1 -verify miter_mac
"""
        proc = subprocess.run([str(YOSYS), "-p", script], capture_output=True, text=True)
        out = proc.stdout + "\n" + proc.stderr
        all_logs.append(f"--- {desc} ---\n" + out)
        ok = "SAT proof finished - no model found: SUCCESS!" in out and proc.returncode == 0
        vars_m = re.search(r"Solving problem with (\d+) variables and (\d+) clauses", out)
        stats = f"({vars_m.group(1)} vars, {vars_m.group(2)} clauses)" if vars_m else ""
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc:<45} {stats}")
        if not ok:
            raise RuntimeError(f"Formal SAT check failed for {desc}:\n{out[-800:]}")
    (SYNTH_DIR / "yosys_rtl_equiv.log").write_text("\n".join(all_logs))


def run_cxxrtl_simulation():
    print("\n=== YOSYS CXXRTL COMPILED RTL SIMULATION (620 TB Vectors + 10,000 Trace Cycles) ===")
    cxx_dir = SYNTH_DIR / "cxxrtl_build"
    cxx_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sv = cxx_dir / "all_duts_wrapper.sv"
    wrapper_sv.write_text("""`timescale 1ns/1ps
module all_duts_wrapper (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        valid_in,
    input  logic [3:0]  w_in,
    input  logic [3:0]  x_in,
    input  logic signed [15:0] acc_in,
    output logic signed [15:0] conv_acc_out,
    output logic        conv_valid_out,
    output logic signed [15:0] conv_unsign_acc_out,
    output logic        conv_unsign_valid_out,
    output logic signed [15:0] nikh_uncent_acc_out,
    output logic        nikh_uncent_valid_out,
    output logic signed [15:0] conv_cent_base_acc_out,
    output logic        conv_cent_base_valid_out,
    output logic signed [15:0] conv_cent_acc_out,
    output logic        conv_cent_valid_out,
    output logic signed [15:0] nikh_cent_acc_out,
    output logic        nikh_cent_valid_out,
    output logic        nikh_cent_zero_flag,
    output logic        nikh_cent_unit_flag,
    output logic        nikh_cent_active_flag
);
    conventional_mac_int4 u_conv (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(conv_acc_out), .valid_out(conv_valid_out));
    conventional_unsigned_bypass_mac_int4 u_conv_unsign (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(conv_unsign_acc_out), .valid_out(conv_unsign_valid_out), .zero_bypass_flag(), .unit_bypass_flag(), .active_mult_flag());
    nikhilam_mac_int4 #(.CENTERED_MODE(1'b0)) u_nikh_uncent (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(nikh_uncent_acc_out), .valid_out(nikh_uncent_valid_out), .zero_bypass_flag(), .unit_bypass_flag(), .active_mult_flag());
    conventional_centered_baseline_mac_int4 u_conv_cent_base (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(conv_cent_base_acc_out), .valid_out(conv_cent_base_valid_out));
    conventional_centered_mac_int4 u_conv_cent (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(conv_cent_acc_out), .valid_out(conv_cent_valid_out), .zero_bypass_flag(), .unit_bypass_flag(), .active_mult_flag());
    nikhilam_mac_int4 #(.CENTERED_MODE(1'b1)) u_nikh_cent (.clk, .rst_n, .valid_in, .w_in, .x_in, .acc_in, .acc_out(nikh_cent_acc_out), .valid_out(nikh_cent_valid_out), .zero_bypass_flag(nikh_cent_zero_flag), .unit_bypass_flag(nikh_cent_unit_flag), .active_mult_flag(nikh_cent_active_flag));
endmodule
""")
    sv_files = " ".join(str(ROOT / "hardware" / "rtl" / fn) for fn in [
        "conventional_mac_int4.sv",
        "conventional_unsigned_bypass_mac_int4.sv",
        "conventional_centered_baseline_mac_int4.sv",
        "conventional_centered_mac_int4.sv",
        "nikhilam_mac_int4.sv",
    ])
    all_cpp = cxx_dir / "all_duts.cpp"
    script = f"""
read_verilog -sv {sv_files} {wrapper_sv}
hierarchy -top all_duts_wrapper
proc; opt
write_cxxrtl -header {all_cpp}
"""
    proc = subprocess.run([str(YOSYS), "-q", "-p", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"write_cxxrtl failed:\n{proc.stderr}")

    harness_cpp = cxx_dir / "sim_driver.cpp"
    harness_code = r"""
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <cxxrtl/cxxrtl_vcd.h>
#include "all_duts.h"

using namespace cxxrtl_design;

static inline int16_t sext16(uint32_t v) {
    return static_cast<int16_t>(v & 0xFFFFu);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: sim_driver <trace_llama3.dat> <out.vcd>\n";
        return 1;
    }

    p_all__duts__wrapper top;

    cxxrtl::debug_items dbg;
    top.debug_info(&dbg, nullptr, "top ");
    cxxrtl::vcd_writer vcd;
    vcd.timescale(1, "ns");
    vcd.add(dbg);
    std::ofstream vcd_out(argv[2]);

    uint64_t t = 0;
    auto step_clk = [&](bool clk_val, bool record_vcd) {
        top.p_clk.set(clk_val ? 1u : 0u);
        top.step();
        top.eval();
        if (record_vcd) vcd.sample(t);
        t += 5;
    };

    auto set_inputs = [&](bool rst_n, bool vld, uint8_t w, uint8_t x, int16_t acc, bool record_vcd) {
        top.p_rst__n.set(rst_n ? 1u : 0u);
        top.p_valid__in.set(vld ? 1u : 0u);
        top.p_w__in.set(w & 0xFu);
        top.p_x__in.set(x & 0xFu);
        top.p_acc__in.set(static_cast<uint16_t>(acc));
        step_clk(false, record_vcd);
        step_clk(true, record_vcd);
    };

    set_inputs(false, false, 0, 0, 0, true);
    set_inputs(true, false, 0, 0, 0, true);

    struct Op { uint8_t w, x; int16_t acc; bool vcd; };
    std::vector<Op> tb_ops;
    for (int w = 0; w < 16; ++w)
        for (int x = 0; x < 16; ++x)
            tb_ops.push_back({(uint8_t)w, (uint8_t)x, 0, true});
    std::vector<Op> fixed_ops;
    const int corners[8][3] = {
        {0,7,1000},{7,0,-1000},{0,0,32700},{15,15,32700},
        {8,15,-32768},{15,8,0},{9,0,-32700},{7,15,32767}
    };
    for (auto& c : corners) fixed_ops.push_back({(uint8_t)c[0], (uint8_t)c[1], (int16_t)c[2], true});
    for (int w = 0; w < 16; ++w)
        for (int x = 0; x < 16; ++x)
            fixed_ops.push_back({(uint8_t)w, (uint8_t)x, 500, false});

    int mismatches = 0;
    int total_tb_ops = 0;
    int16_t exp_uncent_p1 = 0, exp_cent_p1 = 0;
    bool exp_vld_p1 = false;
    int16_t chained_acc = 0;

    auto check_outputs = [&]() {
        int16_t got_conv      = sext16(top.p_conv__acc__out.get<uint32_t>());
        int16_t got_conv_uns  = sext16(top.p_conv__unsign__acc__out.get<uint32_t>());
        int16_t got_nikh_unc  = sext16(top.p_nikh__uncent__acc__out.get<uint32_t>());
        int16_t got_conv_cb   = sext16(top.p_conv__cent__base__acc__out.get<uint32_t>());
        int16_t got_conv_c    = sext16(top.p_conv__cent__acc__out.get<uint32_t>());
        int16_t got_nikh_c    = sext16(top.p_nikh__cent__acc__out.get<uint32_t>());
        bool v_ok = top.p_conv__valid__out.get<bool>() && top.p_conv__unsign__valid__out.get<bool>() &&
                    top.p_nikh__uncent__valid__out.get<bool>() && top.p_conv__cent__base__valid__out.get<bool>() &&
                    top.p_conv__cent__valid__out.get<bool>() && top.p_nikh__cent__valid__out.get<bool>();
        if (!v_ok || got_conv != exp_uncent_p1 || got_conv_uns != exp_uncent_p1 || got_nikh_unc != exp_uncent_p1 ||
            got_conv_cb != exp_cent_p1 || got_conv_c != exp_cent_p1 || got_nikh_c != exp_cent_p1) {
            ++mismatches;
            if (mismatches <= 5) {
                std::cerr << "MISMATCH at op " << total_tb_ops
                          << " v_ok=" << v_ok
                          << " exp_u=" << exp_uncent_p1
                          << " conv=" << got_conv << " conv_uns=" << got_conv_uns << " nikh_u=" << got_nikh_unc
                          << " exp_c=" << exp_cent_p1
                          << " cb=" << got_conv_cb << " conv_c=" << got_conv_c << " nikh_c=" << got_nikh_c << "\n";
            }
        }
    };

    auto issue_and_check = [&](uint8_t w, uint8_t x, int16_t acc, bool use_chained, bool rec_vcd) {
        int16_t actual_acc = use_chained ? chained_acc : acc;
        set_inputs(true, true, w, x, actual_acc, rec_vcd);
        if (exp_vld_p1) {
            check_outputs();
            ++total_tb_ops;
        }
        int16_t next_uncent = static_cast<int16_t>(actual_acc + (int16_t)w * (int16_t)x);
        int16_t next_cent = static_cast<int16_t>(actual_acc + ((int16_t)w - 8) * ((int16_t)x - 8));
        if (use_chained) chained_acc = next_uncent;
        exp_uncent_p1 = next_uncent;
        exp_cent_p1 = next_cent;
        exp_vld_p1 = true;
    };

    for (auto& op : tb_ops) issue_and_check(op.w, op.x, op.acc, false, op.vcd);
    for (int i = 0; i < 100; ++i) issue_and_check((uint8_t)((i * 7 + 3) & 15), (uint8_t)((i * 11 + 5) & 15), 0, true, false);
    for (auto& op : fixed_ops) issue_and_check(op.w, op.x, op.acc, false, op.vcd);
    set_inputs(true, false, 0, 0, 0, false);
    if (exp_vld_p1) {
        check_outputs();
        ++total_tb_ops;
    }

    exp_vld_p1 = false;
    set_inputs(false, false, 0, 0, 0, false);
    set_inputs(true, false, 0, 0, 0, false);
    std::ifstream tf(argv[1]);
    std::string line;
    int trace_ops = 0;
    uint64_t zero_cnt = 0, unit_cnt = 0, active_cnt = 0;
    while (std::getline(tf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int wi = 0, xi = 0;
        if (!(iss >> std::hex >> wi >> xi)) continue;
        set_inputs(true, true, (uint8_t)wi, (uint8_t)xi, 0, false);
        if (exp_vld_p1) {
            check_outputs();
            zero_cnt   += top.p_nikh__cent__zero__flag.get<uint32_t>();
            unit_cnt   += top.p_nikh__cent__unit__flag.get<uint32_t>();
            active_cnt += top.p_nikh__cent__active__flag.get<uint32_t>();
            ++trace_ops;
        }
        exp_uncent_p1 = (int16_t)(wi * xi);
        exp_cent_p1 = (int16_t)((wi - 8) * (xi - 8));
        exp_vld_p1 = true;
    }
    set_inputs(true, false, 0, 0, 0, false);
    if (exp_vld_p1) {
        check_outputs();
        zero_cnt   += top.p_nikh__cent__zero__flag.get<uint32_t>();
        unit_cnt   += top.p_nikh__cent__unit__flag.get<uint32_t>();
        active_cnt += top.p_nikh__cent__active__flag.get<uint32_t>();
        ++trace_ops;
    }

    vcd_out << vcd.buffer;
    vcd_out.close();

    std::cout << "CXXRTL TB Ops Verified (6 RTL DUTs): " << total_tb_ops << " / 620\n";
    std::cout << "CXXRTL Trace Ops Verified (6 RTL DUTs): " << trace_ops << " / 10000\n";
    std::cout << "Total Arithmetic Mismatches: " << mismatches << "\n";
    std::cout << "Trace Flag Counts (nikhilam_centered): zero=" << zero_cnt
              << ", unit=" << unit_cnt << ", active=" << active_cnt << "\n";
    return mismatches == 0 ? 0 : 2;
}
"""
    harness_cpp.write_text(harness_code)
    bin_path = cxx_dir / "sim_driver"
    compile_cmd = [
        "clang++",
        "-O2",
        "-std=c++17",
        f"-I{cxx_dir}",
        f"-I{CXXRTL_INC}",
        str(all_cpp),
        str(harness_cpp),
        "-o",
        str(bin_path),
    ]
    cproc = subprocess.run(compile_cmd, capture_output=True, text=True)
    if cproc.returncode != 0:
        raise RuntimeError(f"clang++ compile failed:\n{cproc.stderr}")

    trace_path = ROOT / "hardware" / "sim" / "trace_llama3.dat"
    vcd_path = SYNTH_DIR / "tb_nikhilam_cxxrtl.vcd"
    sproc = subprocess.run([str(bin_path), str(trace_path), str(vcd_path)], capture_output=True, text=True)
    out = sproc.stdout + "\n" + sproc.stderr
    (SYNTH_DIR / "cxxrtl_sim.log").write_text(out)
    print(out.strip())
    if sproc.returncode != 0:
        raise RuntimeError("CXXRTL simulation failed!")


if __name__ == "__main__":
    run_yosys_synth(delay_target_ps=1000)
    run_yosys_formal_sat()
    run_cxxrtl_simulation()
