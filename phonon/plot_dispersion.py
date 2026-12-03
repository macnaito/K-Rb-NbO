#!/usr/bin/env python3
"""Plot phonon_harmonic.jl dispersions (harmonic_<path>.tsv) as PNG.

Each run directory is drawn as one set of curves; several directories are overlaid
so different NAC treatments / supercell sizes can be compared.

    python3 phonon/plot_dispersion.py --phase cubic --path cubic --unit eV \
        output_result/structures_0K_Rb0.00/nonac_n2:"NAC なし 2×2×2" \
        output_result/structures_0K_Rb0.00:"Gonze (LO–TO あり)" -o cubic.png

  --path   path | aniso | cubic  (harmonic_<path>.tsv; cubic = R–X–Γ–M–R–Γ)
  --unit   THz | meV | eV | cm-1
  --ylim   lo,hi in the chosen unit
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]
UNIT = {"THz": 1.0, "meV": 4.135667, "eV": 0.004135667, "cm-1": 33.35641}
HSP = {(0, 0, 0): "Γ", (0.5, 0, 0): "X", (0, 0.5, 0): "Y", (0, 0, 0.5): "Z",
       (0.5, 0.5, 0): "M", (0, 0.5, 0.5): "M$_{yz}$", (0.5, 0, 0.5): "M$_{xz}$", (0.5, 0.5, 0.5): "R"}
STYLES = [dict(color="tab:red", lw=1.3), dict(color="tab:blue", lw=1.3, ls="--"),
          dict(color="tab:green", lw=1.3, ls="-."), dict(color="0.55", lw=1.0, ls=":")]


def load(run, phase, path):
    x, h, F = [], [], []
    for line in open(f"{run}/harmonic_{path}.tsv"):
        c = line.rstrip("\n").split("\t")
        if c[0] != phase:
            continue
        x.append(float(c[1]))
        h.append(tuple(round(float(v), 4) for v in c[2:5]))
        F.append([float(v) for v in c[5:]])
    if not x:
        raise SystemExit(f"{run}: phase {phase!r} not found in harmonic_{path}.tsv")
    return x, h, F


def draw(ax, x, F, scale, label, style):
    # a new segment starts where x repeats (path breaks at high-symmetry points)
    segs = [[0]]
    for i in range(1, len(x)):
        (segs.append([i]) if x[i] == x[i - 1] else segs[-1].append(i))
    for k, s in enumerate(segs):
        for b in range(len(F[0])):
            ax.plot([x[i] for i in s], [F[i][b] * scale for i in s],
                    label=label if (k == 0 and b == 0) else None, **style)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run directory, optionally DIR:label")
    p.add_argument("--phase", default="cubic")
    p.add_argument("--path", default="path")
    p.add_argument("--unit", default="THz", choices=UNIT)
    p.add_argument("--ylim", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("-o", required=True)
    a = p.parse_args()

    fig, ax = plt.subplots(figsize=(7, 5))
    scale = UNIT[a.unit]
    for i, r in enumerate(a.runs):
        d, _, lab = r.partition(":")
        x, h, F = load(d, a.phase, a.path)
        draw(ax, x, F, scale, lab or d, STYLES[i % len(STYLES)])
    ticks = sorted({(xi, HSP[hi]) for xi, hi in zip(x, h) if hi in HSP})
    for t, _ in ticks:
        ax.axvline(t, color="gray", lw=0.8)
    ax.set_xticks([t for t, _ in ticks])
    ax.set_xticklabels([n for _, n in ticks])
    ax.axhline(0, ls=":", color="k", lw=0.8)
    ax.set_xlim(0, max(x))
    if a.ylim:
        ax.set_ylim(*map(float, a.ylim.split(",")))
    ax.set_ylabel(f"{'energies' if a.unit in ('eV', 'meV') else 'frequency'} ({a.unit.replace('cm-1', 'cm$^{-1}$')})")
    ax.set_title(a.title or a.phase)
    ax.legend(loc="upper center", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.o, dpi=150)
    print("wrote", a.o)


if __name__ == "__main__":
    main()
