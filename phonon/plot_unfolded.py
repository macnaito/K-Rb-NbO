#!/usr/bin/env python3
"""Plot an unfolded supercell spectrum (phonon_supercell.jl: <run>/<phase>/unfolded_<path>.tsv) as PNG.

Each mode is a dot at (q, f) whose darkness and size follow its weight W on that q (W = 1 for a
pure-crystal band). A pure-crystal dispersion (phonon_harmonic.jl: harmonic_<path>.tsv) can be drawn
underneath as thin lines for comparison.

    python3 phonon/plot_unfolded.py output_result/harmonic_sc_Rb0.01_n6_seed1 --phase tetra --path aniso \
        --ref output_result/harmonic_0K_Rb0.00_n8 -o tetra.png

  --path   path | aniso | cubic   (file suffix)
  --unit   THz | meV | eV | cm-1
  --wmin   smallest weight drawn (default 0.02)
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
UNIT = {"THz": 1.0, "meV": 4.135667, "eV": 0.004135667, "cm-1": 33.35641}
HSP = {(0, 0, 0): "Γ", (0.5, 0, 0): "X", (0, 0.5, 0): "Y", (0, 0, 0.5): "Z",
       (0.5, 0.5, 0): "M", (0, 0.5, 0.5): "M$_{yz}$", (0.5, 0, 0.5): "M$_{xz}$", (0.5, 0.5, 0.5): "R"}


def load_unfolded(run, phase, path):
    x, f, w, ticks = [], [], [], {}
    for line in open(f"{run}/{phase}/unfolded_{path}.tsv"):
        if line.startswith(("#", "iq")):
            continue
        c = line.rstrip("\n").split("\t")
        xi, h = float(c[1]), tuple(round(float(v), 4) for v in c[2:5])
        x.append(xi); f.append(float(c[5])); w.append(float(c[6]))
        if h in HSP:
            ticks[xi] = HSP[h]
    if not x:
        raise SystemExit(f"{run}/{phase}/unfolded_{path}.tsv is empty")
    return x, f, w, ticks


def load_ref(run, phase, path):
    x, F = [], []
    for line in open(f"{run}/harmonic_{path}.tsv"):
        c = line.rstrip("\n").split("\t")
        if c[0] != phase:
            continue
        x.append(float(c[1])); F.append([float(v) for v in c[5:]])
    if not x:
        raise SystemExit(f"{run}: phase {phase!r} not found in harmonic_{path}.tsv")
    return x, F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--phase", required=True)
    p.add_argument("--path", default="aniso")
    p.add_argument("--unit", default="THz", choices=UNIT)
    p.add_argument("--ref", default=None, help="phonon_harmonic.jl output dir drawn as thin lines")
    p.add_argument("--wmin", type=float, default=0.02)
    p.add_argument("--ylim", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("-o", required=True)
    a = p.parse_args()
    s = UNIT[a.unit]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if a.ref:
        xr, Fr = load_ref(a.ref, a.phase, a.path)
        segs = [[0]]
        for i in range(1, len(xr)):
            (segs.append([i]) if xr[i] == xr[i - 1] else segs[-1].append(i))
        for k, sg in enumerate(segs):
            for b in range(len(Fr[0])):
                ax.plot([xr[i] for i in sg], [Fr[i][b] * s for i in sg], color="tab:blue", lw=0.8, alpha=0.6,
                        label="純 KNbO₃" if k == 0 and b == 0 else None)
    x, f, w, ticks = load_unfolded(a.run, a.phase, a.path)
    keep = [i for i in range(len(x)) if w[i] >= a.wmin]
    ax.scatter([x[i] for i in keep], [f[i] * s for i in keep], s=[2 + 14 * w[i] for i in keep],
               c=[w[i] for i in keep], cmap="Reds", vmin=0, vmax=1, edgecolors="none", label="Rb 置換 (重み W)")
    for t in ticks:
        ax.axvline(t, color="0.5", lw=0.8)
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xticks(sorted(ticks)); ax.set_xticklabels([ticks[t] for t in sorted(ticks)])
    ax.set_xlim(min(x), max(x))
    if a.ylim:
        lo, hi = (float(v) for v in a.ylim.split(",")); ax.set_ylim(lo, hi)
    ax.set_ylabel(f"frequency ({a.unit})")
    ax.set_title(a.title or a.phase)
    ax.legend(loc="upper center", fontsize=9)
    fig.tight_layout(); fig.savefig(a.o, dpi=150)
    print(f"wrote {a.o}")


if __name__ == "__main__":
    main()
