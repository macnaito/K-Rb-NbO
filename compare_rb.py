#!/usr/bin/env python3
"""Rb 組成の違う NVE 解析結果 (sed_path / sed_aniso / dielectric の tsv) を 1 つの html に並べる。

使い方 (KNbO ルートで):
    python3 compare_rb.py output_result/out_nve_150K_phonon_Rb0.00 output_result/out_nve_150K_phonon_Rb0.10 \
        --out output_result/compare_nve_150K_phonon

出力: <out>/sed_path.html, <out>/sed_aniso.html, <out>/dielectric.html
ラベルはディレクトリ名の "Rb0.xx" から付ける。標準ライブラリのみ。
"""
import argparse
import json
import os
import re

SUBNAMES = ["全体", "A (K/Rb)", "Nb", "O (hh0)", "O (h0h)", "O (0hh)"]


def label_of(d):
    m = re.search(r"Rb(\d+\.\d+)", os.path.basename(os.path.normpath(d)))
    return f"Rb {m.group(1)}" if m else os.path.basename(os.path.normpath(d))


def num(x):
    return 0 if x == 0 else float(f"{x:.4g}")


# ---------------------------------------------------------------- SED
def read_sed(path):
    with open(path) as fh:
        head = fh.readline()
        fh.readline()
        rows = [l.rstrip("\n").split("\t") for l in fh if l.strip()]
    pathname = re.search(r"along (\S+?);", head).group(1)
    qs, xs, f, comps = [], [], [], [[] for _ in SUBNAMES]
    cur = None
    for r in rows:
        iq = int(r[0])
        if iq != cur:
            cur = iq
            qs.append(tuple(float(v) for v in r[2:5]))
            xs.append(float(r[1]))
            for c in comps:
                c.append([])
        if iq == 1:
            f.append(float(r[5]))
        for c, v in zip(comps, r[6:12]):
            c[-1].append(float(v))
    # 高対称点 = 経路の折れ目
    labels = pathname.split("-")
    idx = [0]
    for i in range(1, len(qs) - 1):
        d1 = [b - a for a, b in zip(qs[i - 1], qs[i])]
        d2 = [b - a for a, b in zip(qs[i], qs[i + 1])]
        if any(abs(a - b) > 1e-6 for a, b in zip(d1, d2)):
            idx.append(i)
    idx.append(len(qs) - 1)
    if len(idx) != len(labels):
        raise SystemExit(f"{path}: 折れ目 {len(idx)} 個と経路ラベル {labels} が合わない")
    ticks = [[xs[i], "Γ" if l == "G" else l] for i, l in zip(idx, labels)]
    qlab = [f"({num(h)}, {num(k)}, {num(l)})" for h, k, l in qs]
    meta = re.sub(r"^#\s*", "", head.strip())
    return dict(path=pathname, f=f, x=xs, q=qlab, ticks=ticks, meta=meta,
                comps=[[[num(v) for v in col] for col in c] for c in comps])


def write_sed(name, dirs, labels, out):
    data = [read_sed(os.path.join(d, name + ".tsv")) for d in dirs]
    for s in data[1:]:
        if s["x"] != data[0]["x"] or s["f"] != data[0]["f"]:
            raise SystemExit(f"{name}: q 経路または周波数グリッドが一致しない")
    D = dict(f=data[0]["f"], x=data[0]["x"], q=data[0]["q"], ticks=data[0]["ticks"],
             path=data[0]["path"], names=SUBNAMES, labels=labels,
             dirs=[os.path.abspath(d) for d in dirs],
             sets=[s["comps"] for s in data])
    html = SED_TEMPLATE.replace("__TITLE__", f"SED 比較 ({name})").replace(
        "__DATA__", json.dumps(D, ensure_ascii=False, separators=(",", ":")))
    p = os.path.join(out, name + ".html")
    with open(p, "w") as fh:
        fh.write(html)
    print("wrote", p)


# ---------------------------------------------------------------- dielectric
def read_diel(d):
    with open(os.path.join(d, "dielectric.tsv")) as fh:
        head = fh.readline()
        cols = fh.readline().rstrip("\n").split("\t")
        rows = [[float(v) for v in l.split("\t")] for l in fh if l.strip()]
    T = float(re.search(r"T=([\d.]+)", head).group(1))
    V = float(re.search(r"V=([\d.]+)", head).group(1))
    dirs = [c[3:] for c in cols if c.startswith("Re_") and c[3:] in ("x", "y", "z", "[011]", "[01-1]", "[111]")]
    out = dict(T=T, V=V, f=[num(r[0]) for r in rows], dirs=dirs, d={})
    for dn in dirs:
        out["d"][dn] = {k: [num(r[cols.index(f"{k}_{dn}")]) for r in rows] for k in ("Re", "Im", "Loss")}
    einf = None
    zs = []
    ep = os.path.join(d, "einf.tsv")
    if os.path.exists(ep):
        with open(ep) as fh:
            for l in fh:
                if l.startswith("# Z*"):
                    m = re.match(r"# Z\*_(\w+).*?\)\s+([-\d.\s]+)$", l.strip())
                    if m:
                        zs.append([m.group(1)] + [float(v) for v in m.group(2).split()])
                elif not l.startswith("#") and l.strip():
                    einf = [float(v) for v in l.split()]
    out["einf"] = einf
    out["zstar"] = zs
    return out


def write_diel(dirs, labels, out):
    sets = [read_diel(d) for d in dirs]
    D = dict(labels=labels, dirs=[os.path.abspath(d) for d in dirs], sets=sets)
    html = DIEL_TEMPLATE.replace("__DATA__", json.dumps(D, ensure_ascii=False, separators=(",", ":")))
    p = os.path.join(out, "dielectric.html")
    with open(p, "w") as fh:
        fh.write(html)
    print("wrote", p)


# ---------------------------------------------------------------- 共通 css / js
COMMON_HEAD = r"""<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root { --bg:#fbfbfa; --surface:#ffffff; --text:#1f1f1e; --muted:#6b6a66; --grid:#e3e2dd; --accent:#c2410c;
        --s0:#2563eb; --s1:#c2410c; --s2:#15803d; --s3:#7c3aed; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --accent:#fb923c;
        --s0:#60a5fa; --s1:#fb923c; --s2:#4ade80; --s3:#a78bfa; } }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui, -apple-system, "Hiragino Sans", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:15px; margin:0 0 6px; }
.sub { color:var(--muted); margin:0 0 14px; font-size:12px; word-break:break-all; }
.controls { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-bottom:10px; font-size:13px; }
select, input { font:inherit; }
.card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:10px; margin-bottom:14px; overflow-x:auto; }
canvas { display:block; width:100%; }
.hint { color:var(--muted); font-size:12px; margin:4px 0 0; }
.legend { display:flex; gap:16px; font-size:13px; margin:0 0 6px; flex-wrap:wrap; }
.legend span::before { content:""; display:inline-block; width:18px; height:3px; margin-right:6px; vertical-align:middle; background:var(--c); }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:3px 10px; border-bottom:1px solid var(--grid); text-align:right; white-space:nowrap; }
th:first-child, td:first-child { text-align:left; }
</style>"""

COMMON_JS = r"""
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const scol = i => css(`--s${i % 4}`);
function setup(cv) {
  // 元の高さ (CSS px) を最初に覚えておく。cv.height は解像度倍した値で上書きされるので毎回読むと伸びていく
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute("height");
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = +cv.dataset.h;
  cv.width = w * r; cv.height = h * r; cv.style.height = h + "px";
  const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
function ticksFor(lo, hi, n) {
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 5, 10].map(m => m * mag).find(s => (hi - lo) / s <= n);
  const out = []; for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) out.push(+t.toPrecision(10)); return out;
}
function legend(el) {
  el.innerHTML = D.labels.map((l, i) => `<span style="--c:${scol(i)}">${l}</span>`).join("");
}
"""

SED_TEMPLATE = r"""<!doctype html>
<html lang="ja"><head>""" + COMMON_HEAD + r"""
<title>__TITLE__</title></head><body><main>
<h1>__TITLE__</h1>
<p class="sub" id="sub"></p>
<div class="controls">
  <label>成分 <select id="comp"></select></label>
  <label>表示 <select id="mode"><option value="both" selected>並べる</option><option value="ratio">log₁₀ 比</option></select></label>
  <label>色の範囲 <select id="range"><option value="2">2 桁</option><option value="3" selected>3 桁</option><option value="4">4 桁</option></select></label>
  <label>上限 <select id="fmax"><option value="10">10 THz</option><option value="15">15 THz</option><option value="0" selected>全部</option></select></label>
  <label><input type="checkbox" id="cm"> cm⁻¹ 表示</label>
</div>
<div id="maps"></div>
<div class="card"><div class="legend" id="leg"></div><canvas id="spec" height="280"></canvas></div>
<script>
const D = __DATA__;
""" + COMMON_JS + r"""
document.getElementById("sub").textContent = D.labels.map((l, i) => `${l}: ${D.dirs[i]}`).join("　／　");
const compSel = document.getElementById("comp");
D.names.forEach((n, i) => compSel.add(new Option(n, i)));
let selQ = 0;
const STOPS = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
const DIV = [[33,102,172],[146,197,222],[247,247,247],[244,165,130],[178,24,43]];
function grad(stops, u) {
  u = Math.min(1, Math.max(0, u)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(u)), t = u - i, a = stops[i], b = stops[i + 1];
  return `rgb(${a.map((c, k) => Math.round(c + (b[k] - c) * t)).join(",")})`;
}
const unit = () => document.getElementById("cm").checked ? 33.35641 : 1;
const ulab = () => document.getElementById("cm").checked ? "cm⁻¹" : "THz";
const fTop = () => { const v = +document.getElementById("fmax").value; return v || D.f[D.f.length - 1]; };
const geoms = [];
function buildMaps() {
  const box = document.getElementById("maps"); box.innerHTML = "";
  const mode = document.getElementById("mode").value;
  const panels = mode === "both" ? D.labels.map((l, i) => ({ title: l, i })) :
    [{ title: `log₁₀ (${D.labels[D.labels.length - 1]} / ${D.labels[0]})　赤 = ${D.labels[D.labels.length - 1]} が強い，青 = ${D.labels[0]} が強い`, i: -1 }];
  panels.forEach(p => {
    const c = document.createElement("div"); c.className = "card";
    c.innerHTML = `<h2>${p.title}</h2><canvas height="${mode === "both" ? 380 : 440}"></canvas>`;
    box.appendChild(c); p.cv = c.querySelector("canvas");
    p.cv.addEventListener("click", e => {
      const r = e.target.getBoundingClientRect(), px = e.clientX - r.left; let best = 0, bd = 1e9;
      D.x.forEach((v, i) => { const d = Math.abs(geoms[0].X(v) - px); if (d < bd) { bd = d; best = i; } }); selQ = best; draw();
    });
  });
  return panels;
}
let panels = buildMaps();
function drawMap(p) {
  const [g, W, H] = setup(p.cv);
  const M = { l: 56, r: 76, t: 6, b: 26 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const ci = +compSel.value, f = D.f, x = D.x, nq = x.length, xmax = x[nq - 1], df = f[1] - f[0];
  const ftop = fTop(), kmax = f.findIndex(v => v > ftop + 1e-9), nk = kmax < 0 ? f.length : kmax;
  const dec = +document.getElementById("range").value;
  const X = v => M.l + v / xmax * pw, Y = v => M.t + ph - v / ftop * ph;
  // 共通の最大値 (両方の組成で同じ色スケール)
  let vmax = 0; D.sets.forEach(s => s[ci].forEach(col => col.forEach((v, k) => { if (k > 0 && k < nk && v > vmax) vmax = v; })));
  const vmin = vmax * Math.pow(10, -dec);
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  const gridCol = css("--grid");
  for (let i = 0; i < nq; i++) {
    const x0 = X(i === 0 ? 0 : (x[i - 1] + x[i]) / 2), x1 = X(i === nq - 1 ? xmax : (x[i] + x[i + 1]) / 2);
    for (let k = 0; k < nk; k++) {
      let col;
      if (p.i >= 0) {
        const v = D.sets[p.i][ci][i][k];
        col = grad(STOPS, (Math.log10(Math.max(v, vmin)) - Math.log10(vmin)) / dec);
      } else {
        const a = D.sets[0][ci][i][k], b = D.sets[D.sets.length - 1][ci][i][k];
        // 両方とも弱いところは灰色
        if (Math.max(a, b) < vmin) col = gridCol;
        else col = grad(DIV, 0.5 + Math.log10(Math.max(b, vmin * 1e-3) / Math.max(a, vmin * 1e-3)) / 2);
      }
      g.fillStyle = col; g.fillRect(x0, Y(f[k] + df / 2), x1 - x0 + 0.5, ph / ftop * df + 0.5);
    }
  }
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1;
  g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "center";
  D.ticks.forEach(([t, l]) => { g.beginPath(); g.moveTo(X(t), M.t); g.lineTo(X(t), M.t + ph); g.stroke(); g.fillText(l, X(t), H - 8); });
  g.textAlign = "right";
  const u = unit(); ticksFor(0, ftop * u, Math.max(3, Math.floor(ph / 50))).forEach(t => g.fillText(t, M.l - 6, Y(t / u) + 4));
  g.save(); g.translate(14, M.t + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText(`周波数 (${ulab()})`, 0, 0); g.restore();
  g.strokeStyle = css("--accent"); g.lineWidth = 2; g.strokeRect(X(x[selQ]) - 3, M.t, 6, ph);
  const cbx = M.l + pw + 18;
  g.textAlign = "left"; g.fillStyle = css("--muted");
  if (p.i >= 0) {
    for (let j = 0; j < ph; j++) { g.fillStyle = grad(STOPS, 1 - j / ph); g.fillRect(cbx, M.t + j, 12, 1.5); }
    g.fillStyle = css("--muted");
    for (let d = 0; d <= dec; d++) g.fillText(d ? `1e-${d}` : "最大", cbx + 15, M.t + ph * d / dec + 4);
  } else {
    for (let j = 0; j < ph; j++) { g.fillStyle = grad(DIV, 1 - j / ph); g.fillRect(cbx, M.t + j, 12, 1.5); }
    g.fillStyle = css("--muted");
    [["×10", 0], ["×3", 0.25], ["1", 0.5], ["÷3", 0.75], ["÷10", 1]].forEach(([s, t]) => g.fillText(s, cbx + 15, M.t + ph * t + 4));
  }
  return { X };
}
function drawSpec() {
  const cv = document.getElementById("spec"), [g, W, H] = setup(cv);
  const M = { l: 56, r: 76, t: 22, b: 30 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const ci = +compSel.value, f = D.f, ftop = fTop();
  const kmax = f.findIndex(v => v > ftop + 1e-9), nk = kmax < 0 ? f.length : kmax;
  let vmax = 0; D.sets.forEach(s => s[ci][selQ].forEach((v, k) => { if (k > 0 && k < nk && v > vmax) vmax = v; }));
  const dec = 4, lo = Math.log10(vmax) - dec, hi = Math.log10(vmax) + 0.2;
  const X = v => M.l + v / ftop * pw, Y = v => M.t + ph - (Math.log10(Math.max(v, 1e-300)) - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "center";
  const u = unit(); ticksFor(0, ftop * u, Math.max(3, Math.floor(pw / 55))).forEach(t => { const xx = X(t / u); g.beginPath(); g.moveTo(xx, M.t); g.lineTo(xx, M.t + ph); g.stroke(); g.fillText(t, xx, H - 10); });
  g.textAlign = "right"; for (let e = Math.ceil(lo); e <= hi; e++) g.fillText(`1e${e}`, M.l - 6, Y(Math.pow(10, e)) + 4);
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  D.sets.forEach((s, i) => {
    g.strokeStyle = scol(i); g.lineWidth = 1.5; g.beginPath();
    for (let k = 0; k < nk; k++) { const xx = X(f[k]), y = Y(s[ci][selQ][k]); k ? g.lineTo(xx, y) : g.moveTo(xx, y); }
    g.stroke();
  });
  g.restore();
  g.fillStyle = css("--text"); g.textAlign = "left";
  g.fillText(`q = ${D.q[selQ]} (2π/a)・${D.names[ci]}・S (K/THz, 対数)　— マップをクリックで q を選択`, M.l, 14);
}
function draw() { geoms.length = 0; panels.forEach(p => geoms.push(drawMap(p))); drawSpec(); }
legend(document.getElementById("leg"));
document.getElementById("mode").addEventListener("change", () => { panels = buildMaps(); draw(); });
["comp", "range", "cm", "fmax"].forEach(id => document.getElementById(id).addEventListener("change", draw));
window.addEventListener("resize", draw);
draw();
</script></main></body></html>"""

DIEL_TEMPLATE = r"""<!doctype html>
<html lang="ja"><head>""" + COMMON_HEAD + r"""
<title>誘電関数の比較</title></head><body><main>
<h1>誘電関数 ε(ω) の比較</h1>
<p class="sub" id="sub"></p>
<div class="controls">
  <label>方向 <select id="dir"></select></label>
  <label>上限 <select id="fmax"><option value="10">10 THz</option><option value="20">20 THz</option><option value="30" selected>30 THz</option></select></label>
  <label><input type="checkbox" id="logim"> Im ε と損失を対数</label>
  <label><input type="checkbox" id="cm"> cm⁻¹ 表示</label>
</div>
<div class="card"><div class="legend" id="leg"></div><h2>Re ε</h2><canvas id="re" height="260"></canvas><p class="hint">縦軸は 0.5 THz 以上の値で決めている (f → 0 の ε(0) は下の表)</p></div>
<div class="card"><h2>Im ε (極大 = TO)</h2><canvas id="im" height="240"></canvas></div>
<div class="card"><h2>損失関数 Im(−1/ε) (極大 = LO)</h2><canvas id="loss" height="240"></canvas></div>
<div class="card"><h2>数値のまとめ</h2><div id="tab"></div>
<p class="hint">TO / LO は ±0.5 THz の窓で最大かつ全体の最大値の 5% 以上の点 (dielectric.jl と同じ基準)。ε(0) は双極子揺らぎから求めたもので，x 方向など低振動数モードが強い方向は 10 ps では未収束。</p></div>
<script>
const D = __DATA__;
""" + COMMON_JS + r"""
document.getElementById("sub").textContent = D.labels.map((l, i) => `${l}: ${D.dirs[i]}`).join("　／　");
const dirSel = document.getElementById("dir");
D.sets[0].dirs.forEach(d => dirSel.add(new Option(d, d)));
const unit = () => document.getElementById("cm").checked ? 33.35641 : 1;
const ulab = () => document.getElementById("cm").checked ? "cm⁻¹" : "THz";
function peaks(f, y, frac = 0.05, fmin = 0.3, win = 0.5) {
  let ymax = 0; y.forEach((v, k) => { if (f[k] >= fmin && v > ymax) ymax = v; });
  if (!(ymax > 0)) return [];
  const m = Math.max(1, Math.round(win / (f[1] - f[0]))), out = [];
  for (let k = 0; k < y.length; k++) {
    if (f[k] < fmin || y[k] <= frac * ymax) continue;
    let ok = true; for (let j = Math.max(0, k - m); j <= Math.min(y.length - 1, k + m); j++) if (y[j] > y[k]) { ok = false; break; }
    if (ok) out.push(f[k]);
  }
  return out;
}
function plot(id, key, logy) {
  const cv = document.getElementById(id), [g, W, H] = setup(cv);
  const M = { l: 62, r: 16, t: 8, b: 40 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const dn = dirSel.value, ftop = +document.getElementById("fmax").value;
  const ser = D.sets.map(s => ({ f: s.f, y: s.d[dn][key] }));
  let lo = Infinity, hi = -Infinity;
  ser.forEach(s => s.f.forEach((f, k) => { if (f >= 0.5 && f <= ftop) { const v = s.y[k]; if (logy && v <= 0) return; lo = Math.min(lo, v); hi = Math.max(hi, v); } }));
  if (logy) { hi = Math.log10(hi) + 0.1; lo = Math.max(Math.log10(Math.max(lo, 1e-300)), hi - 4); }
  else { if (key !== "Re") lo = 0; const pad = (hi - lo) * 0.05; hi += pad; if (key === "Re") lo -= pad; }
  const X = v => M.l + v / ftop * pw, tr = v => logy ? Math.log10(Math.max(v, 1e-300)) : v, Y = v => M.t + ph - (tr(v) - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "center";
  const u = unit(); ticksFor(0, ftop * u, Math.max(3, Math.floor(pw / 60))).forEach(t => { const xx = X(t / u); g.beginPath(); g.moveTo(xx, M.t); g.lineTo(xx, M.t + ph); g.stroke(); g.fillText(t, xx, M.t + ph + 16); });
  g.fillText(`周波数 (${ulab()})`, M.l + pw / 2, H - 6);
  g.textAlign = "right";
  if (logy) { for (let e = Math.ceil(lo); e <= hi; e++) { const y = M.t + ph - (e - lo) / (hi - lo) * ph; g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(`1e${e}`, M.l - 6, y + 4); } }
  else ticksFor(lo, hi, Math.max(3, Math.floor(ph / 45))).forEach(t => { const y = M.t + ph - (t - lo) / (hi - lo) * ph; g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(t, M.l - 6, y + 4); });
  if (!logy && lo < 0 && hi > 0) { g.strokeStyle = css("--muted"); g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + pw, Y(0)); g.stroke(); }
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  ser.forEach((s, i) => {
    g.strokeStyle = scol(i); g.lineWidth = 1.5; g.beginPath(); let started = false;
    s.f.forEach((f, k) => { if (f > ftop * 1.01) return; const xx = X(f), y = Y(s.y[k]); started ? g.lineTo(xx, y) : g.moveTo(xx, y); started = true; });
    g.stroke();
    if (key !== "Re") {
      g.fillStyle = scol(i);
      peaks(s.f, s.y).filter(p => p <= ftop).forEach(p => { const xx = X(p); g.beginPath(); g.moveTo(xx, M.t + 2 + i * 9); g.lineTo(xx - 4, M.t - 5 + i * 9 + 2); g.lineTo(xx + 4, M.t - 5 + i * 9 + 2); g.fill(); });
    }
  });
  g.restore();
}
function table() {
  const dn = dirSel.value, fx = v => v.toFixed(2);
  const diagIdx = { x: 0, y: 1, z: 2 };
  let h = `<table><tr><th></th>${D.labels.map((l, i) => `<th style="color:${scol(i)}">${l}</th>`).join("")}</tr>`;
  const row = (name, f) => { h += `<tr><td>${name}</td>${D.sets.map(f).map(v => `<td>${v}</td>`).join("")}</tr>`; };
  row("T (K)", s => s.T.toFixed(1));
  row("V (Å³)", s => s.V.toFixed(0));
  row("ε∞ (xx, yy, zz)", s => s.einf ? s.einf.slice(0, 3).map(v => v.toFixed(2)).join(", ") : "—");
  const els = []; D.sets.forEach(s => (s.zstar || []).forEach(z => { if (!els.includes(z[0])) els.push(z[0]); }));
  els.forEach(el => row(`Z*<sub>${el}</sub> (xx, yy, zz)`, s => { const z = (s.zstar || []).find(z => z[0] === el); return z ? z.slice(1).map(v => v.toFixed(2)).join(", ") : "—"; }));
  D.sets[0].dirs.forEach(d => row(`ε(0) ${d}`, s => (d === dn ? "<b>" : "") + s.d[d].Re[0].toFixed(1) + (d === dn ? "</b>" : "")));
  row(`TO (${dn}) THz`, s => peaks(s.f, s.d[dn].Im).map(fx).join(" "));
  row(`LO (${dn}) THz`, s => peaks(s.f, s.d[dn].Loss).map(fx).join(" "));
  document.getElementById("tab").innerHTML = h + "</table>";
}
function draw() {
  const lg = document.getElementById("logim").checked;
  plot("re", "Re", false); plot("im", "Im", lg); plot("loss", "Loss", lg); table();
}
legend(document.getElementById("leg"));
["dir", "fmax", "logim", "cm"].forEach(id => document.getElementById(id).addEventListener("change", draw));
window.addEventListener("resize", draw);
draw();
</script></main></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="output_result/compare_nve_150K_phonon")
    a = ap.parse_args()
    labels = [label_of(d) for d in a.dirs]
    os.makedirs(a.out, exist_ok=True)
    for name in ("sed_path", "sed_aniso"):
        write_sed(name, a.dirs, labels, a.out)
    write_diel(a.dirs, labels, a.out)


if __name__ == "__main__":
    main()
