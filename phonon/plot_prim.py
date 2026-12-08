#!/usr/bin/env python3
"""Two ways of drawing the phonons of an ordered Rb supercell (phonon_supercell.jl --order rocksalt), side by side per phase.

  left : all supercell modes unfolded onto the pseudocubic q (unfolded_<path>.tsv; dot size/colour = weight W)
  right: the bands of the primitive cell of the Rb ordering (prim_<path>.tsv; rocksalt: 2 cells, 10 atoms, 30 bands)

The pure-KNbO3 5-atom dispersion (phonon_harmonic.jl, --ref) is drawn as thin blue lines: 15 bands on the left, and on the
right the same crystal folded onto the rocksalt cell (q and q+(1/2,1/2,1/2), 30 bands; phonon/pure_folded.jl writes
<ref>/folded_rocksalt_<path>.tsv) so that both sides of the right panel count the branches the same way.

    python3 phonon/plot_prim.py output_result/harmonic_sc_Rb0.500_n2_rocksalt --ref output_result/harmonic_0K_Rb0.00_n10 \
        [--path aniso] [--phases cubic,tetra,ortho,rhombo] [-o <run>/prim_vs_unfolded_<path>.png]
"""
import argparse
import re
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_unfolded import HSP, load_ref, load_unfolded

plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]


def load_prim(run, phase, path):
    x, F, ticks = [], [], {}
    for line in open(f"{run}/{phase}/prim_{path}.tsv"):
        if line.startswith(("#", "iq")):
            continue
        c = line.rstrip("\n").split("\t")
        xi, h = float(c[1]), tuple(round(float(v), 4) for v in c[2:5])
        x.append(xi); F.append([float(v) for v in c[5:]])
        if h in HSP:
            ticks[xi] = HSP[h]
    return x, F, ticks


def load_folded(ref, phase, path):
    fn = f"{ref}/folded_rocksalt_{path}.tsv"
    if not os.path.isfile(fn):
        return None
    x, F = [], []
    for line in open(fn):
        c = line.rstrip("\n").split("\t")
        if c[0] != phase:
            continue
        x.append(float(c[1])); F.append([float(v) for v in c[5:]])
    return (x, F) if x else None


def segments(x):
    segs = [[0]]
    for i in range(1, len(x)):
        (segs.append([i]) if x[i] == x[i - 1] else segs[-1].append(i))
    return segs


def draw_lines(ax, x, F, **kw):
    for sg in segments(x):
        for b in range(len(F[0])):
            ax.plot([x[i] for i in sg], [F[i][b] for i in sg], **kw)
            kw.pop("label", None)


def frame(ax, ticks, x):
    for t in ticks:
        ax.axvline(t, color="0.5", lw=0.8)
    ax.axhline(0, color="k", lw=0.6, ls=":")
    ax.set_xticks(sorted(ticks)); ax.set_xticklabels([ticks[t] for t in sorted(ticks)])
    ax.set_xlim(min(x), max(x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--ref", default=None)
    p.add_argument("--path", default="aniso")
    p.add_argument("--phases", default="cubic,tetra,ortho,rhombo")
    p.add_argument("--wmin", type=float, default=0.02)
    p.add_argument("--ylim", default=None)
    p.add_argument("-o", default=None)
    a = p.parse_args()
    phases = [ph for ph in a.phases.split(",") if os.path.isfile(f"{a.run}/{ph}/prim_{a.path}.tsv")]
    if not phases:
        raise SystemExit(f"no {a.run}/<phase>/prim_{a.path}.tsv")
    fig, axes = plt.subplots(len(phases), 2, figsize=(14, 4.6 * len(phases)), squeeze=False, sharey="row")
    for r, ph in enumerate(phases):
        xu, fu, wu, ticks = load_unfolded(a.run, ph, a.path)
        xp, Fp, _ = load_prim(a.run, ph, a.path)
        nn = re.search(r"\d+×\d+×\d+", open(f"{a.run}/{ph}/summary.txt").readline()).group(0)   # 6×6×6
        nat = 5 * len(Fp[0]) // 15
        if a.ref:
            xr, Fr = load_ref(a.ref, ph, a.path)
            draw_lines(axes[r, 0], xr, Fr, color="tab:blue", lw=0.7, alpha=0.5, label="純 KNbO₃ (5 原子)")
            fo = load_folded(a.ref, ph, a.path)        # 右: 純 KNbO₃ を同じ基本セルに折り返した 30 本 (q と q+(½,½,½))
            if fo:
                draw_lines(axes[r, 1], *fo, color="tab:blue", lw=0.7, alpha=0.6, label=f"純 KNbO₃ 折り返し ({len(fo[1][0])} 本)")
            else:
                draw_lines(axes[r, 1], xr, Fr, color="tab:blue", lw=0.7, alpha=0.5, label="純 KNbO₃ (5 原子)")
        keep = [i for i in range(len(xu)) if wu[i] >= a.wmin]
        axes[r, 0].scatter([xu[i] for i in keep], [fu[i] for i in keep], s=[2 + 14 * wu[i] for i in keep],
                           c=[wu[i] for i in keep], cmap="Reds", vmin=0, vmax=1, edgecolors="none",
                           label=f"{nn} 全原子，重み W")
        draw_lines(axes[r, 1], xp, Fp, color="tab:red", lw=1.0, label=f"基本セル {nat} 原子 ({len(Fp[0])} 本)")
        for c in range(2):
            frame(axes[r, c], ticks, xu)
            axes[r, c].legend(loc="upper center", fontsize=8, ncol=2)
        axes[r, 0].set_ylabel(f"{ph}  frequency (THz)")
        if a.ylim:
            lo, hi = (float(v) for v in a.ylim.split(",")); axes[r, 0].set_ylim(lo, hi)
    axes[0, 0].set_title("(1) スーパーセル全原子 → アンフォールド (重み)")
    axes[0, 1].set_title(f"(2) Rb 配置の基本セル ({nat // 5} 単位胞) の {len(Fp[0])} 本")
    fig.tight_layout()
    out = a.o or f"{a.run}/prim_vs_unfolded_{a.path}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
