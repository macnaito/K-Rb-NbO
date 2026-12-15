#!/usr/bin/env python3
"""Animated GIF of the unfolded dispersion as the Rb fraction x changes (4 phases side by side).

    python3 phonon/animate_dispersion.py --ref output_result/harmonic_0K_Rb0.00_n6 \
        --run 0.125=output_result/harmonic_sc_Rb0.125_n6_ordered2 --run 0.25=... [-o output_result/dispersion_vs_x.gif]

x = 0 is the pure crystal (--ref).  Each composition is held, then cross-faded into the next.  Pure KNbO3 bands are
drawn underneath as thin blue lines; Rb-substituted modes are red dots whose opacity and size follow the weight W.
"""
import argparse
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from plot_unfolded import HSP, load_ref, load_unfolded

PHASES = ["cubic", "tetra", "ortho", "rhombo"]
NAMES = {"cubic": "cubic  Pm-3m", "tetra": "tetragonal  P4mm", "ortho": "orthorhombic  Amm2", "rhombo": "rhombohedral  R3m"}
LABEL = {"Γ": r"$\Gamma$", "X": "X", "Y": "Y", "Z": "Z", "M": "M", "M_yz": r"M$_{yz}$", "M_xz": r"M$_{xz}$", "R": "R"}


def frac(x):
    k = round(x * 8)
    return "0" if k == 0 else "1" if k == 8 else f"{k}/8"


def segments(xr):
    """Index runs of the reference path, split where x repeats (path jumps)."""
    out, cur = [], [0]
    for i in range(1, len(xr)):
        if xr[i] == xr[i - 1]:
            out.append(cur); cur = []
        cur.append(i)
    out.append(cur)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--run", action="append", required=True, help="x=dir")
    p.add_argument("--path", default="aniso")
    p.add_argument("--wmin", type=float, default=0.05)
    p.add_argument("--ylim", default="-8.5,8", help="THz range (lo,hi)")
    p.add_argument("--hold", type=int, default=1300, help="ms each composition is shown")
    p.add_argument("--fade", type=int, default=6, help="cross-fade frames between compositions")
    p.add_argument("--dpi", type=int, default=90)
    p.add_argument("--no-pure", action="store_true", help="no x = 0 frame (pure KNbO3 stays as the blue lines)")
    p.add_argument("-o", default="output_result/dispersion_vs_x.gif")
    a = p.parse_args()
    lo, hi = (float(v) for v in a.ylim.split(","))
    runs = sorted((float(s.split("=", 1)[0]), s.split("=", 1)[1]) for s in a.run)

    ref = {ph: load_ref(a.ref, ph, a.path) for ph in PHASES}
    comps = []                                            # [(x, {phase: (xs, f, w)})]
    # x = 0: pure bands as W = 1 points
    d0 = {}
    for ph, (xr, Fr) in ref.items():
        xs = np.repeat(xr, len(Fr[0])); f = np.array(Fr).ravel()
        d0[ph] = (xs, f, np.ones_like(f))
    if not a.no_pure:
        comps.append((0.0, d0))
    ticks = {}
    for x, run in runs:
        d = {}
        for ph in PHASES:
            xs, f, w, tk = load_unfolded(run, ph, a.path)
            xs, f, w = np.array(xs), np.array(f), np.array(w)
            k = w >= a.wmin
            d[ph] = (xs[k], f[k], w[k])
            ticks.setdefault(ph, tk)
        comps.append((x, d))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.87, bottom=0.06, hspace=0.28, wspace=0.06)
    title = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=20, weight="bold")
    fig.text(0.5, 0.915, "0 K harmonic phonons, 6×6×6 supercell, unfolded to the pseudocubic cell"
             "   (red: (K,Rb)NbO$_3$, dot size/opacity = weight W;  blue: pure KNbO$_3$;  negative = imaginary)",
             ha="center", va="center", fontsize=9.5, color="0.35")
    bar = fig.add_axes([0.30, 0.012, 0.40, 0.018])
    bar.set_xlim(0, 1); bar.set_ylim(0, 1); bar.set_yticks([])
    bar.set_xticks([k / 8 for k in range(9)], [frac(k / 8) for k in range(9)], fontsize=8)
    bar.tick_params(axis="x", length=0, pad=1)
    for s in bar.spines.values():
        s.set_visible(False)
    bar.axhspan(0.35, 0.65, color="0.85")
    fill = matplotlib.patches.Rectangle((0, 0.35), 0, 0.3, color="tab:red"); bar.add_patch(fill)

    scat = {}
    for ax, ph in zip(axes.ravel(), PHASES):
        xr, Fr = ref[ph]
        for sg in segments(xr):
            for b in range(len(Fr[0])):
                ax.plot([xr[i] for i in sg], [Fr[i][b] for i in sg], color="tab:blue", lw=0.7, alpha=0.45, zorder=1)
        for t, l in ticks[ph].items():
            ax.axvline(t, color="0.8", lw=0.6, zorder=0)
        ax.set_xticks(list(ticks[ph]), [LABEL.get(l, l) for l in ticks[ph].values()])
        ax.axhline(0, color="0.4", lw=0.6, ls="--", zorder=0)
        ax.set_xlim(min(xr), max(xr)); ax.set_ylim(lo, hi)
        ax.set_title(NAMES[ph], fontsize=12)
        scat[ph] = (ax.scatter([0], [0], s=[0], color="tab:red", lw=0, zorder=3),
                    ax.scatter([0], [0], s=[0], color="tab:red", lw=0, zorder=3))
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency (THz)")

    def draw(states, xval):
        """states: [(comp index, opacity)] (one, or two while cross-fading)."""
        for ph in PHASES:
            for j, sc in enumerate(scat[ph]):
                if j >= len(states):
                    sc.set_offsets(np.zeros((0, 2))); continue
                ci, op = states[j]
                xs, f, w = comps[ci][1][ph]
                rgba = np.zeros((len(w), 4)); rgba[:, 0] = 0.80; rgba[:, 1] = 0.10; rgba[:, 2] = 0.10
                rgba[:, 3] = op * (0.15 + 0.85 * w)
                sc.set_offsets(np.c_[xs, f]); sc.set_sizes(2 + 16 * w); sc.set_facecolors(rgba)
        exact = abs(xval * 8 - round(xval * 8)) < 1e-6
        k = round(xval * 8)
        name = ("KNbO$_3$" if k == 0 else "RbNbO$_3$" if k == 8 else
                f"(K$_{{{8 - k}/8}}$Rb$_{{{k}/8}}$)NbO$_3$") if exact else ""
        title.set_text(f"x = {frac(xval)}    {name}" if exact else f"x = {xval:.2f}")
        fill.set_width(xval)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=a.dpi); buf.seek(0)
        return Image.open(buf).convert("RGB")

    frames, durs = [], []
    n = len(comps)
    for k in range(n):
        frames.append(draw([(k, 1.0)], comps[k][0])); durs.append(a.hold * (2 if a.fade and k in (0, n - 1) else 1))
        if k + 1 < n:
            for s in range(1, a.fade + 1):
                t = s / (a.fade + 1)
                xv = comps[k][0] + t * (comps[k + 1][0] - comps[k][0])
                frames.append(draw([(k, 1 - t), (k + 1, t)], xv)); durs.append(70)
        print(f"  x = {frac(comps[k][0])} done", flush=True)
    pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(a.o, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    import os
    print(f"wrote {a.o} ({len(frames)} frames, {sum(durs) / 1000:.1f} s, {os.path.getsize(a.o) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
