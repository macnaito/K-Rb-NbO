#!/usr/bin/env python3
"""NPT 出力から NVE 用の入力 extxyz を作る（標準ライブラリだけで動く）．

- セル: log.txt の指定区間 (avg_from < step <= avg_to) で平均した格子行列（9 成分すべて）
- 原子: 指定フレーム step_<n>.xyz の分率座標をそのまま平均セルに載せ替える
- 速度 (velo)・殻変位 (shelldisp)・id・groupid はフレームの値をそのまま引き継ぐ
  （velo は FMD 内部単位のまま．readxyz/writexyz とも変換しない列）
- forces / peratomstress / energy などはセルが変わると意味を失うので書かない

NVE 側では initial_temperature = 0 にすること（> 0 だと速度が乱数で上書きされる）．

使い方（KNbO フォルダで）:
    python3 make_nve_input.py output_result/out_150K_0GPa_relax_Rb0.10 --avg-from 20000 -o input_nve_150K.xyz
      → step_<最終>.xyz の位置・速度 + step 20001..最終 の平均セル
    --frame 30000 で別のフレーム，--avg-to で平均区間の終端を指定

log.txt は 1 行 = 1 ステップ（行番号 = ステップ番号）．格子 9 成分は列優先で
(a_x, b_x, c_x, a_y, b_y, c_y, a_z, b_z, c_z)，extxyz の Lattice= は (a, b, c) の順なので転置して書く．
"""
import argparse
import math
import re
from pathlib import Path


def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def inv3(m):
    d = det3(m)
    if abs(d) < 1e-12:
        raise ValueError("singular lattice")
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            a = [[m[r][s] for s in range(3) if s != j] for r in range(3) if r != i]
            c[j][i] = (-1) ** (i + j) * (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d
    return c


def rowvec_mat(v, m):
    return [sum(v[k] * m[k][j] for k in range(3)) for j in range(3)]


def log_lattice(cols):
    """log.txt の 1 行（split 済み）→ 行ベクトル a, b, c の格子行列 (Å)．"""
    flat = [float(x) for x in cols[1:10]]
    return [[flat[3 * j + v] for j in range(3)] for v in range(3)]


def cell_summary(m):
    lens = [math.sqrt(sum(x * x for x in r)) for r in m]

    def ang(i, j):
        dot = sum(m[i][k] * m[j][k] for k in range(3))
        return math.degrees(math.acos(dot / (lens[i] * lens[j])))

    return lens, (ang(1, 2), ang(0, 2), ang(0, 1)), abs(det3(m))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir", help="NPT の出力フォルダ (log.txt と step_<n>.xyz がある)")
    ap.add_argument("--frame", type=int, default=None, help="位置・速度を取るステップ（既定: 最大の step_<n>.xyz）")
    ap.add_argument("--avg-from", type=int, required=True, help="平均区間の開始（この step は含まない）")
    ap.add_argument("--avg-to", type=int, default=None, help="平均区間の終端（含む．既定: log の最終行）")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"{out} は既にある．上書きしないので別名を指定するか消してから実行する")

    if args.frame is None:
        steps = [int(m.group(1)) for p in outdir.glob("step_*.xyz")
                 if (m := re.fullmatch(r"step_(\d+)\.xyz", p.name))]
        if not steps:
            raise SystemExit(f"{outdir} に step_<n>.xyz が無い")
        args.frame = max(steps)
    frame_path = outdir / f"step_{args.frame}.xyz"

    log_rows = [ln.split() for ln in (outdir / "log.txt").read_text().splitlines() if ln.strip()]
    nlog = len(log_rows)
    avg_to = nlog if args.avg_to is None else args.avg_to
    if not (0 <= args.avg_from < avg_to <= nlog):
        raise SystemExit(f"平均区間 ({args.avg_from}, {avg_to}] が log の範囲 1..{nlog} に入っていない")
    if args.frame > nlog:
        raise SystemExit(f"frame {args.frame} が log の行数 {nlog} を超える")

    # 平均セル
    n = avg_to - args.avg_from
    L_new = [[0.0] * 3 for _ in range(3)]
    for cols in log_rows[args.avg_from:avg_to]:
        m = log_lattice(cols)
        for i in range(3):
            for j in range(3):
                L_new[i][j] += m[i][j] / n

    # フレーム読み込み
    lines = frame_path.read_text().splitlines()
    natoms = int(lines[0])
    header = lines[1]
    L_old_flat = [float(x) for x in re.search(r'Lattice="([^"]*)"', header).group(1).split()]
    L_old = [L_old_flat[3 * i:3 * i + 3] for i in range(3)]
    props = re.search(r"Properties=(\S+)", header).group(1).split(":")
    schema, col = {}, 0
    for k in range(0, len(props), 3):
        name, width = props[k], int(props[k + 2])
        schema[name] = (col, width)
        col += width
    for need in ("species", "pos", "id", "shelldisp", "velo", "groupid"):
        if need not in schema:
            raise SystemExit(f"{frame_path} に {need} 列が無い")

    # log とフレームの対応チェック（別の run の log を混ぜていないか）
    L_log = log_lattice(log_rows[args.frame - 1])
    err = max(abs(L_log[i][j] - L_old[i][j]) for i in range(3) for j in range(3))
    if err > 1e-6:
        raise SystemExit(f"log.txt の step {args.frame} の格子がフレームと一致しない (max diff {err:.3e} Å)")

    Linv_old = inv3(L_old)

    def get(cols, name):
        c, w = schema[name]
        return cols[c:c + w]

    body = []
    for ln in lines[2:2 + natoms]:
        cols = ln.split()
        r = [float(x) for x in get(cols, "pos")]
        r_new = rowvec_mat(rowvec_mat(r, Linv_old), L_new)
        sd = [float(x) for x in get(cols, "shelldisp")]
        v = [float(x) for x in get(cols, "velo")]
        body.append("%-2s %20.12e %20.12e %20.12e %8d %20.12e %20.12e %20.12e %20.12e %20.12e %20.12e %6d" % (
            get(cols, "species")[0], *r_new, int(get(cols, "id")[0]), *sd, *v, int(get(cols, "groupid")[0])))
    if len(body) != natoms:
        raise SystemExit(f"原子数が合わない ({len(body)} != {natoms})")

    lat = " ".join("%.12e" % L_new[i][j] for i in range(3) for j in range(3))
    with open(out, "w") as f:
        f.write(f"{natoms}\n")
        f.write(f'Lattice="{lat}" Properties=species:S:1:pos:R:3:id:I:1:shelldisp:R:3:velo:R:3:groupid:I:1 pbc="T T T"\n')
        f.write("\n".join(body) + "\n")

    for label, m in (("frame  ", L_old), ("average", L_new)):
        lens, angs, vol = cell_summary(m)
        print(f"{label} cell: |a|,|b|,|c| = {lens[0]:.4f} {lens[1]:.4f} {lens[2]:.4f} Å  "
              f"α,β,γ = {angs[0]:.3f} {angs[1]:.3f} {angs[2]:.3f}°  V = {vol:.2f} Å³")
    print(f"positions/velocities from {frame_path}, cell averaged over steps {args.avg_from + 1}..{avg_to} ({n} steps)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
