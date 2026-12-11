"""Render the systolic wavefront from a real RTL VCD dump (no simulator-free drawing).

Usage: python scripts/vcd_wavefront.py <dump.vcd> <out.png> [ROWS COLS cycles]
Plots, per clock cycle, which PEs hold a valid activation (v_q) and annotates
in_valid / out_valid, taken directly from the simulation.
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_vcd(path, wanted):
    """Return {name: [(time, value_str)]} for scalar/vector signals whose full path matches."""
    ids, scope, changes = {}, [], {}
    with open(path) as f:
        lines = iter(f)
        for line in lines:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "$scope":
                scope.append(tok[2])
            elif tok[0] == "$upscope":
                scope.pop()
            elif tok[0] == "$var":
                code, name = tok[3], tok[4]
                full = ".".join(scope + [name])
                for w in wanted:
                    if re.fullmatch(w, full):
                        ids.setdefault(code, []).append(full)
            elif tok[0] == "$enddefinitions":
                break
        t = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line[0] == "#":
                t = int(line[1:])
            elif line[0] in "01xz" and line[1:] in ids:
                for n in ids[line[1:]]:
                    changes.setdefault(n, []).append((t, line[0]))
            elif line[0] == "b":
                val, code = line[1:].split()
                for n in ids.get(code, []):
                    changes.setdefault(n, []).append((t, val))
    return changes


def sample(ch, t):
    v = "0"
    for tt, vv in ch:
        if tt > t:
            break
        v = vv
    return v


def main():
    vcd, out = sys.argv[1], sys.argv[2]
    R = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    C = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    ncyc = int(sys.argv[5]) if len(sys.argv) > 5 else 24
    pat = [r".*\.clk", r".*systolic_core\.in_valid", r".*systolic_core\.out_valid", r".*systolic_core\.w_load",
           r".*u_pe\.v_out", r".*systolic_core\.rst"]
    ch = parse_vcd(vcd, pat)
    clk = next(v for k, v in ch.items() if k.endswith(".clk") and k.count(".") <= 2)
    rises = [t for t, v in clk if v == "1"]
    rst = next(v for k, v in ch.items() if k.endswith("systolic_core.rst"))
    t_rel = next(t for t, v in rst if v == "0")
    rises = [t for t in rises if t > t_rel]
    # sample just before the next rising edge = state after this edge
    samp = [(rises[i] + rises[i + 1]) // 2 for i in range(min(ncyc, len(rises) - 1))]

    def grid_valid(t):
        g = np.zeros((R, C), dtype=int)
        for k, v in ch.items():
            m = re.search(r"g_row\[(\d+)\]\.g_col\[(\d+)\]\.u_pe\.v_out$", k)
            if m and sample(v, t) == "1":
                g[int(m.group(1)), int(m.group(2))] = 1
        return g

    get = lambda suffix: next(v for k, v in ch.items() if k.endswith(suffix))
    inv, outv, wl = get("systolic_core.in_valid"), get("systolic_core.out_valid"), get("systolic_core.w_load")

    fig, axes = plt.subplots(2, 1, figsize=(min(18, 0.55 * len(samp) + 2), 3 + 0.35 * R * C),
                             gridspec_kw={"height_ratios": [1, R * C / 3]})
    rows = [("w_load", wl), ("in_valid", inv), ("out_valid", outv)]
    for i, (name, s) in enumerate(rows):
        y = [1 if sample(s, t) == "1" else 0 for t in samp]
        xs = np.arange(len(samp) + 1) - 0.5  # cell edges, aligned with the heatmap below
        ys = [v * 0.8 + 3 * (len(rows) - 1 - i) for v in y]
        axes[0].stairs(ys, xs, lw=1.5, baseline=None)
        axes[0].text(-0.6, 3 * (len(rows) - 1 - i) + 0.3, name, ha="right", va="center", fontsize=9)
    axes[0].set_yticks([]); axes[0].set_xlim(-0.5, len(samp) - 0.5)
    axes[0].set_title(f"RTL waveform (from VCD): {R}x{C} weight-stationary core, one directed tile")
    img = np.array([grid_valid(t).flatten() for t in samp]).T
    axes[1].imshow(img, aspect="auto", cmap="Blues", vmin=0, vmax=1.3, interpolation="nearest")
    axes[1].set_yticks(range(R * C))
    axes[1].set_yticklabels([f"PE({k},{j})" for k in range(R) for j in range(C)], fontsize=7)
    axes[1].set_xticks(range(len(samp)))
    axes[1].set_xlabel("clock cycle after reset (state after edge)")
    axes[1].set_title("PE valid-activation occupancy: diagonal wavefront, PE(k,j) busy at m+k+j", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
