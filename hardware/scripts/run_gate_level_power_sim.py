#!/usr/bin/env python3
"""
Synthesized ASAP7 Gate-Level Netlist Equivalence & Dynamic Switching-Power Simulator.

Parses the official ASAP7 7.5T RVT TT NLDM Liberty libraries (.lib) and the Yosys-synthesized
gate-level Verilog netlists (hardware/synth/*_asap7_netlist.v), verifies bit-exact execution across
all 620 testbench transactions and 10,000 real LLaMA-3.2-1B trace cycles, and measures exact
gate-level switching activity, pin-capacitance dynamic energy, Liberty internal switching energy,
and static leakage power @ VDD=0.70V, 1.0 GHz.
"""
import glob
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB_DIR = ROOT / "hardware" / "asap7"
SYNTH_DIR = ROOT / "hardware" / "synth"
TRACE_PATH = ROOT / "hardware" / "sim" / "trace_llama3.dat"
VDD = 0.70

DESIGNS = [
    ("conventional_mac_int4", "Uncentered (W*X)", False),
    ("conventional_unsigned_bypass_mac_int4", "Uncentered (W*X)", False),
    ("nikhilam_mac_int4_uncentered", "Uncentered (W*X)", False),
    ("conventional_centered_baseline_mac_int4", "Centered ((W-8)(X-8))", True),
    ("conventional_centered_mac_int4", "Centered ((W-8)(X-8))", True),
    ("nikhilam_mac_int4_centered", "Centered ((W-8)(X-8))", True),
]


def parse_needed_liberty_cells(needed_cells: set[str]):
    """Extract area, pin capacitances, boolean functions, internal energy, and leakage from ASAP7 .lib files."""
    cell_db = {}
    lib_files = sorted(LIB_DIR.glob("*.lib"))

    for lf in lib_files:
        text = lf.read_text(errors="ignore")
        # Iterate over cell blocks using brace matching
        idx = 0
        while True:
            m = re.search(r"\bcell\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{", text[idx:])
            if not m:
                break
            cname = m.group(1)
            start = idx + m.end() - 1
            depth = 0
            pos = start
            n = len(text)
            while pos < n:
                ch = text[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        pos += 1
                        break
                pos += 1
            block = text[start:pos]
            idx = pos
            if cname not in needed_cells or cname in cell_db:
                continue

            area_m = re.search(r"\barea\s*:\s*([\d.]+)\s*;", block)
            area = float(area_m.group(1)) if area_m else 0.0

            # Average VDD leakage_power (pW)
            vdd_leaks = [
                float(lm.group(1))
                for lm in re.finditer(r"leakage_power\s*\(\)\s*\{[^}]*?value\s*:\s*([\d.eE+-]+)\s*;[^}]*?related_pg_pin\s*:\s*VDD\s*;", block, re.S)
            ]
            leakage_pw = sum(vdd_leaks) / len(vdd_leaks) if vdd_leaks else 0.0

            # Parse pins
            pins = {}
            p_idx = 0
            while True:
                pm = re.search(r"\bpin\s*\(\s*([A-Za-z0-9_]+)\s*\)\s*\{", block[p_idx:])
                if not pm:
                    break
                pname = pm.group(1)
                p_start = p_idx + pm.end() - 1
                p_depth = 0
                p_pos = p_start
                bn = len(block)
                while p_pos < bn:
                    if block[p_pos] == "{":
                        p_depth += 1
                    elif block[p_pos] == "}":
                        p_depth -= 1
                        if p_depth == 0:
                            p_pos += 1
                            break
                    p_pos += 1
                pblock = block[p_start:p_pos]
                p_idx = p_pos

                dir_m = re.search(r"\bdirection\s*:\s*(\w+)\s*;", pblock)
                cap_m = re.search(r"\bcapacitance\s*:\s*([\d.]+)\s*;", pblock)
                fn_m = re.search(r'\bfunction\s*:\s*"([^"]+)"\s*;', pblock)

                # Extract VDD internal_power energy values (fJ) at nominal entry [1][1] or mean of passive 1D
                int_rise_vals = []
                int_fall_vals = []
                for im in re.finditer(r"internal_power\s*\(\)\s*\{", pblock):
                    i_start = im.end() - 1
                    i_depth = 0
                    i_pos = i_start
                    while i_pos < len(pblock):
                        if pblock[i_pos] == "{":
                            i_depth += 1
                        elif pblock[i_pos] == "}":
                            i_depth -= 1
                            if i_depth == 0:
                                i_pos += 1
                                break
                        i_pos += 1
                    iblock = pblock[i_start:i_pos]
                    if "related_pg_pin : VDD" not in iblock:
                        continue
                    for kind, target in (("rise_power", int_rise_vals), ("fall_power", int_fall_vals)):
                        km = re.search(rf"{kind}\s*\([^)]+\)\s*\{{[^}}]*?values\s*\((.*?)\)\s*;", iblock, re.S)
                        if km:
                            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", km.group(1))]
                            if len(nums) >= 49:
                                target.append(max(0.0, nums[8]))  # index (1,1): slew=10ps, cload=1.44fF
                            elif nums:
                                target.append(max(0.0, sum(nums) / len(nums)))

                e_rise = sum(int_rise_vals) / len(int_rise_vals) if int_rise_vals else 0.0
                e_fall = sum(int_fall_vals) / len(int_fall_vals) if int_fall_vals else 0.0
                pins[pname] = {
                    "direction": dir_m.group(1) if dir_m else "input",
                    "cap_ff": float(cap_m.group(1)) if cap_m else 0.0,
                    "function": fn_m.group(1) if fn_m else None,
                    "e_rise_fj": e_rise,
                    "e_fall_fj": e_fall,
                }

            cell_db[cname] = {
                "area": area,
                "leakage_pw": leakage_pw,
                "pins": pins,
            }

    missing = needed_cells - set(cell_db.keys())
    if missing:
        raise RuntimeError(f"Missing ASAP7 cell definitions in .lib: {sorted(missing)}")
    return cell_db


def compile_liberty_expr(expr: str):
    """Compile a Liberty boolean function string into a Python lambda taking a dict of pin->0/1."""
    # Liberty ops: ! = NOT, * or & or space = AND, + or | = OR, ^ = XOR
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[!()*&+|^]", expr)
    out = []
    for i, tok in enumerate(tokens):
        if i > 0:
            prev = tokens[i - 1]
            prev_val = prev == ")" or re.match(r"^[A-Za-z_]", prev)
            cur_val = tok in ("(", "!") or re.match(r"^[A-Za-z_]", tok)
            if prev_val and cur_val:
                out.append("&")
        if tok == "!":
            out.append("1^")
        elif tok == "*":
            out.append("&")
        elif tok == "+":
            out.append("|")
        else:
            out.append(tok)
    py_expr = " ".join(out)
    # Normalize !x precedence cleanly with a tiny AST parser instead of 1^
    def parse_expr(toks):
        pos = [0]

        def peek():
            return toks[pos[0]] if pos[0] < len(toks) else None

        def consume():
            t = toks[pos[0]]
            pos[0] += 1
            return t

        def p_or():
            lhs = p_xor()
            while peek() in ("+", "|"):
                consume()
                rhs = p_xor()
                lhs = ("OR", lhs, rhs)
            return lhs

        def p_xor():
            lhs = p_and()
            while peek() == "^":
                consume()
                rhs = p_and()
                lhs = ("XOR", lhs, rhs)
            return lhs

        def p_and():
            lhs = p_unary()
            while peek() is not None and peek() not in (")", "+", "|", "^"):
                if peek() in ("*", "&"):
                    consume()
                rhs = p_unary()
                lhs = ("AND", lhs, rhs)
            return lhs

        def p_unary():
            if peek() == "!":
                consume()
                return ("NOT", p_unary())
            if peek() == "(":
                consume()
                v = p_or()
                assert consume() == ")", f"Expected ')' in {expr}"
                return v
            t = consume()
            if t.endswith("'"):
                return ("NOT", ("VAR", t[:-1]))
            return ("VAR", t)

        ast = p_or()
        assert pos[0] == len(toks), f"Unconsumed tokens in {expr}: {toks[pos[0]:]}"
        return ast

    raw_toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*'?|[!()*&+|^]", expr)
    ast = parse_expr(raw_toks)

    def ast_to_code(node):
        kind = node[0]
        if kind == "VAR":
            return f"v['{node[1]}']"
        if kind == "NOT":
            return f"(1 ^ {ast_to_code(node[1])})"
        if kind == "AND":
            return f"({ast_to_code(node[1])} & {ast_to_code(node[2])})"
        if kind == "OR":
            return f"({ast_to_code(node[1])} | {ast_to_code(node[2])})"
        if kind == "XOR":
            return f"({ast_to_code(node[1])} ^ {ast_to_code(node[2])})"
        raise ValueError(kind)

    code = ast_to_code(ast)
    return eval(f"lambda v: ({code}) & 1")


def parse_netlist(netlist_path: Path):
    """Parse a flat Yosys-synthesized ASAP7 Verilog netlist."""
    text = netlist_path.read_text()
    # Remove single-line comments
    text = re.sub(r"//.*", "", text)

    # Extract module body
    m = re.search(r"module\s+\w+\s*\([^;]*\);\s*(.*?)\s*endmodule", text, re.S)
    assert m, f"Failed to parse module in {netlist_path}"
    body = m.group(1)

    inputs = {}
    outputs = {}
    wires = set()

    def expand_bus(hi_lo, name):
        if hi_lo:
            hi, lo = map(int, hi_lo.strip("[]").split(":"))
            step = -1 if hi >= lo else 1
            return [(f"{name}[{b}]", b) for b in range(hi, lo + step, step)]
        return [(name, 0)]

    # Split statements by semicolon
    stmts = [s.strip() for s in body.split(";") if s.strip()]
    assigns = []
    cells = []

    for st in stmts:
        dm = re.match(r"^(input|output|wire)\s*(\[\d+:\d+\])?\s*(.+)$", st, re.S)
        if dm:
            kind, rng, names_str = dm.group(1), dm.group(2), dm.group(3)
            for nm in names_str.split(","):
                nm = nm.strip()
                if not nm:
                    continue
                if kind == "input":
                    inputs[nm] = rng
                elif kind == "output":
                    outputs[nm] = rng
                else:
                    wires.add(nm)
            continue

        am = re.match(r"^assign\s+([^\s=]+)\s*=\s*(.+)$", st, re.S)
        if am:
            assigns.append((am.group(1).strip(), am.group(2).strip()))
            continue

        cm = re.match(r"^([A-Za-z0-9_]+)\s+([A-Za-z0-9_\\$]+)\s*\((.*)\)$", st, re.S)
        if cm:
            ctype, inst_name, conns_str = cm.group(1), cm.group(2), cm.group(3)
            conns = {}
            for pm in re.finditer(r"\.([A-Za-z0-9_]+)\(\s*([^)]+?)\s*\)", conns_str):
                conns[pm.group(1)] = pm.group(2).strip()
            cells.append((ctype, inst_name, conns))
            continue
        raise ValueError(f"Unrecognized netlist statement in {netlist_path.name}: {st[:80]}")

    return inputs, outputs, assigns, cells


def parse_const_bit(expr: str):
    if expr in ("1'b0", "1'h0", "0"):
        return 0
    if expr in ("1'b1", "1'h1", "1"):
        return 1
    return None


class GateLevelSim:
    def __init__(self, tag: str, centered: bool, cell_db: dict):
        self.tag = tag
        self.centered = centered
        self.cell_db = cell_db
        netlist_path = SYNTH_DIR / f"{tag}_asap7_netlist.v"
        self.inputs, self.outputs, self.assigns, raw_cells = parse_netlist(netlist_path)

        # Precompile gate functions
        self.comb_fns = {}
        self.dffs = []
        comb_nodes = []
        self.net_fanout_cap = {}  # net_name -> sum of driven pin cap_ff

        for ctype, inst, conns in raw_cells:
            cinfo = cell_db[ctype]
            # Accumulate load capacitance for every input pin of every cell
            for pname, net in conns.items():
                pinfo = cinfo["pins"][pname]
                if pinfo["direction"] == "input" and parse_const_bit(net) is None:
                    self.net_fanout_cap[net] = self.net_fanout_cap.get(net, 0.0) + pinfo["cap_ff"]

            if ctype.startswith("DFF"):
                self.dffs.append((ctype, inst, conns))
            else:
                out_pins = [p for p, pi in cinfo["pins"].items() if pi["direction"] == "output"]
                assert len(out_pins) == 1, f"Expected 1 output pin on {ctype}, got {out_pins}"
                opin = out_pins[0]
                if (ctype, opin) not in self.comb_fns:
                    self.comb_fns[(ctype, opin)] = compile_liberty_expr(cinfo["pins"][opin]["function"])
                out_net = conns[opin]
                in_conns = {p: n for p, n in conns.items() if p != opin}
                comb_nodes.append((ctype, opin, out_net, in_conns))

        # Topological sort combinational gates + assign aliases
        ready_nets = {"clk", "rst_n", "valid_in"}
        for b in range(4):
            ready_nets.add(f"w_in[{b}]")
            ready_nets.add(f"x_in[{b}]")
        for b in range(16):
            ready_nets.add(f"acc_in[{b}]")
        for _, _, conns in self.dffs:
            ready_nets.add(conns["QN"])

        pending_comb = list(comb_nodes)
        pending_assigns = [(lhs, rhs) for lhs, rhs in self.assigns]
        self.eval_order = []  # ("ASSIGN", lhs, rhs) or ("COMB", ctype, opin, out_net, in_conns)

        while pending_comb or pending_assigns:
            progressed = False
            next_assigns = []
            for lhs, rhs in pending_assigns:
                if parse_const_bit(rhs) is not None or rhs in ready_nets:
                    self.eval_order.append(("ASSIGN", lhs, rhs))
                    ready_nets.add(lhs)
                    progressed = True
                else:
                    next_assigns.append((lhs, rhs))
            pending_assigns = next_assigns

            next_comb = []
            for item in pending_comb:
                ctype, opin, out_net, in_conns = item
                if all((parse_const_bit(n) is not None or n in ready_nets) for n in in_conns.values()):
                    self.eval_order.append(("COMB", ctype, opin, out_net, in_conns))
                    ready_nets.add(out_net)
                    progressed = True
                else:
                    next_comb.append(item)
            pending_comb = next_comb

            if not progressed:
                raise RuntimeError(
                    f"Combinational loop or unresolved net in {tag}: "
                    f"{len(pending_comb)} comb, {len(pending_assigns)} assigns left"
                )

        # Total static leakage (W -> nW) & clock network capacitance per cycle
        self.leakage_pw = sum(cell_db[c]["leakage_pw"] for c, _, _ in raw_cells)
        self.clk_cap_ff = self.net_fanout_cap.get("clk", 0.0)
        # DFF clock pin internal energy (CLK rise+fall passive power on VDD; approximate via QN static avg if missing)
        seq_info = cell_db[self.dffs[0][0]]
        clk_pin = seq_info["pins"]["CLK"]
        self.dff_clk_int_fj = len(self.dffs) * (clk_pin["e_rise_fj"] + clk_pin["e_fall_fj"])
        # Note: in ASAP7 SEQ lib, CLK internal_power may be negligible or passive on VDD; include QN active internal energy on toggle too
        self.qn_e_rise_fj = seq_info["pins"]["QN"]["e_rise_fj"]
        self.qn_e_fall_fj = seq_info["pins"]["QN"]["e_fall_fj"]

        # Net state storage
        self.nets = {}
        self.reset()

    def _get(self, net: str) -> int:
        c = parse_const_bit(net)
        if c is not None:
            return c
        return self.nets.get(net, 0)

    def reset(self):
        self.nets.clear()
        self.nets["clk"] = 0
        self.nets["rst_n"] = 0
        self.nets["valid_in"] = 0
        for b in range(4):
            self.nets[f"w_in[{b}]"] = 0
            self.nets[f"x_in[{b}]"] = 0
        for b in range(16):
            self.nets[f"acc_in[{b}]"] = 0
        for _, _, conns in self.dffs:
            self.nets[conns["QN"]] = 1  # RESETN=0 sets Q=0 -> QN=1
        self._eval_comb(count_energy=False)

    def _eval_comb(self, count_energy: bool):
        comb_toggles = 0
        comb_e_sw_fj = 0.0
        comb_e_int_fj = 0.0
        for op in self.eval_order:
            if op[0] == "ASSIGN":
                _, lhs, rhs = op
                val = self._get(rhs)
                old = self.nets.get(lhs, 0)
                if count_energy and val != old:
                    comb_toggles += 1
                    c_ff = self.net_fanout_cap.get(lhs, 0.0)
                    comb_e_sw_fj += 0.5 * c_ff * (VDD ** 2)
                self.nets[lhs] = val
            else:
                _, ctype, opin, out_net, in_conns = op
                fn = self.comb_fns[(ctype, opin)]
                in_vals = {p: self._get(n) for p, n in in_conns.items()}
                val = fn(in_vals)
                old = self.nets.get(out_net, 0)
                if count_energy and val != old:
                    comb_toggles += 1
                    c_ff = self.net_fanout_cap.get(out_net, 0.0)
                    comb_e_sw_fj += 0.5 * c_ff * (VDD ** 2)
                    pinfo = self.cell_db[ctype]["pins"][opin]
                    comb_e_int_fj += pinfo["e_rise_fj"] if val == 1 else pinfo["e_fall_fj"]
                self.nets[out_net] = val
        return comb_toggles, comb_e_sw_fj, comb_e_int_fj

    def step_cycle(self, rst_n: int, valid_in: int, w: int, x: int, acc_in: int, count_energy: bool = True):
        """Drive inputs before posedge clk, clock posedge, evaluate resulting next-cycle combinational logic."""
        # Primary input transitions also switch fanout pin capacitance
        pi_sw_fj = 0.0
        pi_toggles = 0

        def set_pi(net: str, val: int):
            nonlocal pi_sw_fj, pi_toggles
            old = self.nets.get(net, 0)
            if count_energy and val != old:
                pi_toggles += 1
                pi_sw_fj += 0.5 * self.net_fanout_cap.get(net, 0.0) * (VDD ** 2)
            self.nets[net] = val

        set_pi("rst_n", rst_n)
        set_pi("valid_in", valid_in)
        for b in range(4):
            set_pi(f"w_in[{b}]", (w >> b) & 1)
            set_pi(f"x_in[{b}]", (x >> b) & 1)
        for b in range(16):
            set_pi(f"acc_in[{b}]", (acc_in >> b) & 1)

        # Evaluate combinational logic feeding Stage 2 DFF D inputs (still in pre-posedge cycle)
        c1_t, c1_sw, c1_int = self._eval_comb(count_energy=count_energy)

        # Posedge clk updates all DFF QN outputs
        seq_toggles = 0
        seq_sw_fj = 0.0
        seq_int_fj = 0.0
        next_qns = []
        for _, _, conns in self.dffs:
            if rst_n == 0:
                nqn = 1
            else:
                nqn = self._get(conns["D"]) ^ 1  # Q = D -> QN = ~D
            next_qns.append((conns["QN"], nqn))

        for qn_net, nqn in next_qns:
            old = self.nets.get(qn_net, 0)
            if count_energy and nqn != old:
                seq_toggles += 1
                c_ff = self.net_fanout_cap.get(qn_net, 0.0)
                seq_sw_fj += 0.5 * c_ff * (VDD ** 2)
                seq_int_fj += self.qn_e_rise_fj if nqn == 1 else self.qn_e_fall_fj
            self.nets[qn_net] = nqn

        # Evaluate Stage 1/output combinational logic right after posedge
        c2_t, c2_sw, c2_int = self._eval_comb(count_energy=count_energy)

        # Clock line switches 0 -> 1 -> 0 every cycle (C_clk * VDD^2)
        clk_sw_fj = (self.clk_cap_ff * (VDD ** 2) + self.dff_clk_int_fj) if count_energy else 0.0
        total_comb_t = pi_toggles + c1_t + c2_t
        total_e_fj = pi_sw_fj + c1_sw + c1_int + c2_sw + c2_int + seq_sw_fj + seq_int_fj + clk_sw_fj

        # Read output bus
        acc_u = 0
        for b in range(16):
            acc_u |= (self._get(f"acc_out[{b}]") & 1) << b
        if acc_u & 0x8000:
            acc_u -= 0x10000
        v_out = self._get("valid_out")
        return acc_u, v_out, {
            "comb_toggles": total_comb_t,
            "seq_toggles": seq_toggles,
            "total_toggles": total_comb_t + seq_toggles,
            "comb_e_fj": pi_sw_fj + c1_sw + c1_int + c2_sw + c2_int,
            "seq_clk_e_fj": seq_sw_fj + seq_int_fj + clk_sw_fj,
            "total_e_fj": total_e_fj,
        }


def build_tb_vectors():
    ops = []
    for w in range(16):
        for x in range(16):
            ops.append((w, x, 0, False))
    for i in range(100):
        ops.append(((i * 7 + 3) & 15, (i * 11 + 5) & 15, None, True))
    corners = [
        (0, 7, 1000), (7, 0, -1000), (0, 0, 32700), (15, 15, 32700),
        (8, 15, -32768), (15, 8, 0), (9, 0, -32700), (7, 15, 32767),
    ]
    for w, x, acc in corners:
        ops.append((w, x, acc, False))
    for w in range(16):
        for x in range(16):
            ops.append((w, x, 500, False))
    assert len(ops) == 620
    return ops


def load_trace():
    pairs = []
    for line in TRACE_PATH.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        w_s, x_s = s.split()
        pairs.append((int(w_s, 16), int(x_s, 16)))
    assert len(pairs) == 10000
    return pairs


def verify_and_profile_design(sim: GateLevelSim, tb_ops, trace_pairs):
    # 1. Verify all 620 TB vectors against expected arithmetic
    sim.reset()
    sim.step_cycle(0, 0, 0, 0, 0, count_energy=False)
    sim.step_cycle(1, 0, 0, 0, 0, count_energy=False)
    exp_p1 = None
    chained_acc = 0
    tb_checked = 0
    for w, x, acc, is_chain in tb_ops:
        actual_acc = chained_acc if is_chain else acc
        got_acc, got_vld, _ = sim.step_cycle(1, 1, w, x, actual_acc, count_energy=False)
        if exp_p1 is not None:
            assert got_vld == 1 and got_acc == exp_p1, f"{sim.tag} TB mismatch: got ({got_acc},{got_vld}) != {exp_p1}"
            tb_checked += 1
        prod = ((w - 8) * (x - 8)) if sim.centered else (w * x)
        nxt = (actual_acc + prod) & 0xFFFF
        if nxt & 0x8000:
            nxt -= 0x10000
        if is_chain:
            chained_acc = nxt
        exp_p1 = nxt
    got_acc, got_vld, _ = sim.step_cycle(1, 0, 0, 0, 0, count_energy=False)
    assert got_vld == 1 and got_acc == exp_p1
    tb_checked += 1

    # 2. Replay all 10,000 real trace cycles (trace_llama3.dat) with sequential accumulation mod 2^16
    sim.reset()
    sim.step_cycle(0, 0, 0, 0, 0, count_energy=False)
    sim.step_cycle(1, 0, 0, 0, 0, count_energy=False)
    exp_p1 = None
    trace_checked = 0
    by_path = {"zero": [], "unit": [], "active": []}
    all_trace_stats = []
    run_acc = 0
    for w, x in trace_pairs:
        got_acc, got_vld, st = sim.step_cycle(1, 1, w, x, run_acc, count_energy=True)
        if exp_p1 is not None:
            assert got_vld == 1 and got_acc == exp_p1, f"{sim.tag} trace mismatch: got {got_acc} != {exp_p1}"
            trace_checked += 1
        dw, dx = 8 - w, 8 - x
        p_kind = "zero" if (dw == 0 or dx == 0) else ("unit" if (abs(dw) == 1 or abs(dx) == 1) else "active")
        by_path[p_kind].append(st)
        all_trace_stats.append(st)
        prod = ((w - 8) * (x - 8)) if sim.centered else (w * x)
        run_acc = (run_acc + prod) & 0xFFFF
        if run_acc & 0x8000:
            run_acc -= 0x10000
        exp_p1 = run_acc
    got_acc, got_vld, _ = sim.step_cycle(1, 0, 0, 0, 0, count_energy=False)
    assert got_vld == 1 and got_acc == exp_p1
    trace_checked += 1

    # 3. Also evaluate a 10,000-cycle stream matching Table 3 LLaMA-3.2-1B Decode weights (70.03% zero, 26.52% unit, 3.45% active)
    # Build operand pools from uniform grid per class
    rng = random.Random(42)
    pools = {"zero": [], "unit": [], "active": []}
    for w in range(16):
        for x in range(16):
            dw, dx = 8 - w, 8 - x
            if dw == 0 or dx == 0:
                pools["zero"].append((w, x))
            elif abs(dw) == 1 or abs(dx) == 1:
                pools["unit"].append((w, x))
            else:
                pools["active"].append((w, x))

    decode_stats = []
    decode_by_path = {"zero": [], "unit": [], "active": []}
    sim.reset()
    sim.step_cycle(0, 0, 0, 0, 0, count_energy=False)
    sim.step_cycle(1, 0, 0, 0, 0, count_energy=False)
    run_acc = 0
    for step in range(10000):
        u = rng.random()
        if u < 0.7003:
            pk = "zero"
        elif u < 0.7003 + 0.2652:
            pk = "unit"
        else:
            pk = "active"
        w, x = rng.choice(pools[pk])
        _, _, st = sim.step_cycle(1, 1, w, x, run_acc, count_energy=True)
        decode_stats.append(st)
        decode_by_path[pk].append(st)
        prod = ((w - 8) * (x - 8)) if sim.centered else (w * x)
        run_acc = (run_acc + prod) & 0xFFFF
        if run_acc & 0x8000:
            run_acc -= 0x10000

    def avg(lst, k):
        return sum(s[k] for s in lst) / len(lst)

    return {
        "tag": sim.tag,
        "tb_checked": tb_checked,
        "trace_checked": trace_checked,
        "leakage_nw": sim.leakage_pw / 1000.0,
        "trace_comb_toggles": avg(all_trace_stats, "comb_toggles"),
        "trace_total_toggles": avg(all_trace_stats, "total_toggles"),
        "trace_comb_fj": avg(all_trace_stats, "comb_e_fj"),
        "trace_seq_clk_fj": avg(all_trace_stats, "seq_clk_e_fj"),
        "trace_total_fj": avg(all_trace_stats, "total_e_fj"),
        "decode_comb_toggles": avg(decode_stats, "comb_toggles"),
        "decode_total_toggles": avg(decode_stats, "total_toggles"),
        "decode_comb_fj": avg(decode_stats, "comb_e_fj"),
        "decode_seq_clk_fj": avg(decode_stats, "seq_clk_e_fj"),
        "decode_total_fj": avg(decode_stats, "total_e_fj"),
        "decode_zero_fj": avg(decode_by_path["zero"], "total_e_fj"),
        "decode_unit_fj": avg(decode_by_path["unit"], "total_e_fj"),
        "decode_active_fj": avg(decode_by_path["active"], "total_e_fj"),
        "decode_zero_comb_toggles": avg(decode_by_path["zero"], "comb_toggles"),
        "decode_unit_comb_toggles": avg(decode_by_path["unit"], "comb_toggles"),
        "decode_active_comb_toggles": avg(decode_by_path["active"], "comb_toggles"),
    }


def main():
    needed = set()
    for tag, _, _ in DESIGNS:
        txt = (SYNTH_DIR / f"{tag}_asap7_netlist.v").read_text()
        for m in re.finditer(r"^\s+([A-Za-z0-9_]+_ASAP7_75t_R)\s+", txt, re.M):
            needed.add(m.group(1))
    print(f"Parsing {len(needed)} unique ASAP7 7.5T RVT Liberty cell models...")
    cell_db = parse_needed_liberty_cells(needed)

    tb_ops = build_tb_vectors()
    trace_pairs = load_trace()

    print("\n=== POST-SYNTHESIS GATE-LEVEL NETLIST SIMULATION & ENERGY ESTIMATES (@ VDD=0.70V, Zero Wire-Load) ===")
    results = []
    for tag, mode, centered in DESIGNS:
        sim = GateLevelSim(tag, centered, cell_db)
        res = verify_and_profile_design(sim, tb_ops, trace_pairs)
        res["mode"] = mode
        results.append(res)
        print(
            f"{tag:<40} | TB={res['tb_checked']}/620 Trace={res['trace_checked']}/10000 | "
            f"CombTog(dec)={res['decode_comb_toggles']:5.2f} | "
            f"E_trace={res['trace_total_fj']:5.2f} fJ | "
            f"E_decode={res['decode_total_fj']:5.2f} fJ (comb={res['decode_comb_fj']:5.2f}, seq+clk={res['decode_seq_clk_fj']:5.2f}) | "
            f"Leak={res['leakage_nw']:5.1f} nW"
        )

    print("\n=== POST-SYNTHESIS CONDITIONAL PATH BREAKDOWN (Synthetic 10k Decode Stream: 70.03% zero, 26.52% unit, 3.45% active) ===")
    for r in results:
        print(
            f"{r['tag']:<40} | "
            f"Zero={r['decode_zero_fj']:5.2f} fJ ({r['decode_zero_comb_toggles']:4.1f} tog) | "
            f"Unit={r['decode_unit_fj']:5.2f} fJ ({r['decode_unit_comb_toggles']:4.1f} tog) | "
            f"Active={r['decode_active_fj']:5.2f} fJ ({r['decode_active_comb_toggles']:4.1f} tog)"
        )

    # Head-to-head savings
    by_tag = {r["tag"]: r for r in results}
    base_u = by_tag["conventional_mac_int4"]
    conv_u = by_tag["conventional_unsigned_bypass_mac_int4"]
    nikh_u = by_tag["nikhilam_mac_int4_uncentered"]
    base_c = by_tag["conventional_centered_baseline_mac_int4"]
    conv_c = by_tag["conventional_centered_mac_int4"]
    nikh_c = by_tag["nikhilam_mac_int4_centered"]

    print("\n=== POST-SYNTHESIS GATE-LEVEL DYNAMIC ENERGY ESTIMATES HEAD-TO-HEAD ===")
    print(f"Uncentered vs Baseline ({base_u['decode_total_fj']:.2f} fJ): Conv-Bypass = {conv_u['decode_total_fj']:.2f} fJ ({(1 - conv_u['decode_total_fj']/base_u['decode_total_fj'])*100:+.2f}%), Nikhilam = {nikh_u['decode_total_fj']:.2f} fJ ({(1 - nikh_u['decode_total_fj']/base_u['decode_total_fj'])*100:+.2f}%)")
    print(f"Centered   vs Baseline ({base_c['decode_total_fj']:.2f} fJ): Conv-Bypass = {conv_c['decode_total_fj']:.2f} fJ ({(1 - conv_c['decode_total_fj']/base_c['decode_total_fj'])*100:+.2f}%), Nikhilam = {nikh_c['decode_total_fj']:.2f} fJ ({(1 - nikh_c['decode_total_fj']/base_c['decode_total_fj'])*100:+.2f}%)")
    print(f"Centered Nikhilam vs Conv-Bypass: {(conv_c['decode_total_fj'] - nikh_c['decode_total_fj'])/conv_c['decode_total_fj']*100:+.2f}% total energy ({conv_c['decode_comb_toggles']:.2f} -> {nikh_c['decode_comb_toggles']:.2f} comb toggles/cycle)")


if __name__ == "__main__":
    main()
