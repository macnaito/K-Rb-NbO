#!/usr/bin/env python3
"""One HTML for a whole composition series of unfolded supercell spectra (phonon_supercell.jl).

    python3 phonon/unfolded_html_all.py --ref output_result/harmonic_0K_Rb0.00_n6 \
        --run 0.125=output_result/harmonic_sc_Rb0.125_n6_ordered2 --run 0.25=... [-o output_result/unfolded_all.html]

The pure crystal (--ref) is the x = 0 entry.  Top: lowest branch at Γ / X / M / R against x for every phase.
Bottom: dispersion viewer (composition × phase) with the pure KNbO3 bands underneath.
"""
import argparse
import json
import os

from unfolded_html import HSP, PHASES, load_ref, load_unfolded, lowest_cluster

POINTS = ["Γ", "X", "M", "M_yz", "R"]


def lowest(modes, lab):
    """Lowest branch at a high-symmetry point: weight-averaged f of the lowest modes up to a total weight of 1
    (one branch's worth; a branch split by the ordering into several weak modes still counts as one).
    At Γ the acoustic modes (|f| < 0.05 THz) are skipped."""
    ms = sorted((f, w) for f, w in modes if not (lab == "Γ" and abs(f) < 0.05))
    acc = sw = 0.0
    for f, w in ms:
        take = min(w, 1.0 - sw)
        acc += f * take; sw += take
        if sw >= 1.0 - 1e-9:
            break
    return round(acc / sw, 4) if sw > 0 else None


def add(trend, lab, x, f):
    """Γ appears several times on the path (LO–TO depends on the approach direction): keep the lowest."""
    for v in trend[lab]:
        if v[0] == x:
            if f is not None and (v[1] is None or f < v[1]):
                v[1] = f
            return
    trend[lab].append([x, f])


def summary(info):
    keep = ("拘束つき緩和", "参照構造の残留力")
    return [t for t in info if t.startswith(keep)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--run", action="append", required=True, help="x=dir")
    p.add_argument("--path", default="aniso")
    p.add_argument("--wstore", type=float, default=0.02)
    p.add_argument("-o", default="output_result/unfolded_all.html")
    a = p.parse_args()
    runs = sorted(((float(s.split("=", 1)[0]), s.split("=", 1)[1]) for s in a.run))
    reftsv = f"{a.ref}/harmonic_{a.path}.tsv"
    D = {"ref": os.path.abspath(a.ref), "comps": [], "trend": {}}
    for ph in PHASES:
        D["trend"][ph] = {pt: [] for pt in POINTS}
    # x = 0: pure crystal bands only
    comp0 = {"x": 0.0, "dir": os.path.abspath(a.ref), "phases": []}
    for ph in PHASES:
        xr, Fr = load_ref(reftsv, ph)
        if not xr:
            continue
        comp0["phases"].append({"name": ph, "x": [], "h": [], "f": [], "w": [], "ticks": [], "info": []})
    D["comps"].append(comp0)
    for x, run in runs:
        comp = {"x": x, "dir": os.path.abspath(run), "phases": []}
        for ph in PHASES:
            fn = f"{run}/{ph}/unfolded_{a.path}.tsv"
            if not os.path.exists(fn):
                continue
            xs, h, f, w, ticks, hsp, rows = load_unfolded(fn, a.wstore)
            summ = os.path.join(run, ph, "summary.txt")
            info = [l[2:].strip() for l in open(summ) if l.startswith("# ")] if os.path.exists(summ) else []
            comp["phases"].append({"name": ph, "x": xs, "h": [list(q) for q in h], "f": f, "w": w,
                                   "ticks": sorted([[t, l] for t, l in ticks.items()]), "info": summary(info)})
            seen = set()
            for iq, tx, lab in hsp:
                if lab in POINTS and (lab == "Γ" or lab not in seen):
                    seen.add(lab)
                    add(D["trend"][ph], lab, x, lowest(rows[iq], lab))
        D["comps"].append(comp)
    # pure bands (and x = 0 trend values) on the path of the Rb runs
    D["refbands"] = {}
    for ph in PHASES:
        xr, Fr = load_ref(reftsv, ph)
        D["refbands"][ph] = {"rx": xr, "rb": [list(b) for b in zip(*Fr)] if Fr else []}
        tk = next((P["ticks"] for c in D["comps"][1:] for P in c["phases"] if P["name"] == ph), [])
        for P in D["comps"][0]["phases"]:
            if P["name"] == ph:
                P["ticks"] = tk
        x0 = {}
        for t, lab in tk:
            if lab in POINTS:
                for j in range(len(xr)):
                    if abs(xr[j] - t) < 1e-4 and (lab == "Γ" or lab not in x0):
                        f = min(v for v in Fr[j] if not (lab == "Γ" and abs(v) < 0.05))
                        x0[lab] = min(f, x0.get(lab, f))
        for lab, f in x0.items():
            D["trend"][ph][lab].insert(0, [0.0, round(f, 4)])
    html = TEMPLATE.replace("__DATA__", json.dumps(D, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(os.path.abspath(a.o)), exist_ok=True)
    open(a.o, "w").write(html)
    print(f"wrote {a.o} ({os.path.getsize(a.o) / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>(K,Rb)NbO₃ フォノン分散：全組成</title>
<style>
:root { --bg:#fbfbfa; --surface:#ffffff; --text:#1f1f1e; --muted:#6b6a66; --grid:#e3e2dd; --ref:#2563eb; --rb:200,30,30;
  --c0:#2563eb; --c1:#d97706; --c2:#059669; --c3:#c026d3; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --ref:#60a5fa; --rb:255,110,100;
  --c0:#60a5fa; --c1:#fbbf24; --c2:#34d399; --c3:#e879f9; } }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui, -apple-system, "Hiragino Sans", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; }
h1 { font-size:20px; margin:0 0 4px; } h2 { font-size:16px; margin:18px 0 8px; }
.sub { color:var(--muted); margin:0 0 14px; font-size:12px; word-break:break-all; }
.controls { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; margin-bottom:10px; font-size:13px; }
.seg { display:inline-flex; flex-wrap:wrap; }
.seg button { font:inherit; padding:4px 10px; border:1px solid var(--grid); margin-left:-1px; background:var(--surface); color:var(--text); cursor:pointer; }
.seg button:first-child { border-radius:6px 0 0 6px; margin-left:0; } .seg button:last-child { border-radius:0 6px 6px 0; }
.seg button.on { background:var(--text); color:var(--bg); border-color:var(--text); }
select, input { font:inherit; }
.card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:10px; margin-bottom:14px; position:relative; }
canvas { display:block; width:100%; }
.hint { color:var(--muted); font-size:12px; margin:4px 0 0; }
.tip { position:absolute; pointer-events:none; background:var(--text); color:var(--bg); font-size:12px; padding:4px 8px; border-radius:6px; display:none; white-space:nowrap; }
.info { font-size:12px; color:var(--muted); margin:6px 0 0; padding-left:18px; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:3px 10px; border-bottom:1px solid var(--grid); text-align:right; } th:first-child, td:first-child { text-align:left; }
.neg { color:#dc2626; } .wrap { overflow-x:auto; }
.legend span { display:inline-flex; align-items:center; gap:5px; margin-right:14px; font-size:12px; color:var(--muted); }
</style></head><body><main>
<h1>(K<sub>1−x</sub>Rb<sub>x</sub>)NbO₃ の 0 K 調和フォノン：全組成</h1>
<p class="sub">6×6×6 スーパーセル，2×2×2 ブロック内の規則配置，アンフォールド（擬立方晶 q）。x = 0 は純 KNbO₃。</p>

<h2>高対称点の最も低い分枝 vs x</h2>
<div class="controls"><div class="seg" id="pts"></div>
  <label>単位 <select id="unit"><option value="thz">THz</option><option value="mev">meV</option><option value="cm">cm⁻¹</option></select></label></div>
<div class="card"><canvas id="tr" height="360"></canvas><div class="tip" id="tip1"></div>
<div class="legend" id="trleg"></div>
<p class="hint">下から重みを足して合計 1（分枝 1 本ぶん）になるまでのモードの重み付き平均（規則配置で 1 本が弱い数本に割れても 1 本として数える）。Γ は音響モードを除き，近づく方向（LO–TO）の中で最も低い値。負の値 = 虚数振動数（その相はその方向に不安定）。点の上で値を表示。</p>
<div class="wrap"><table id="trtab"></table></div></div>

<h2>分散図</h2>
<div class="controls">
  <span>x</span><div class="seg" id="xs"></div>
  <div class="seg" id="phs"></div>
</div>
<div class="controls">
  <label>重み W ≥ <input type="range" id="wmin" min="0.02" max="0.5" step="0.01" value="0.05"> <span id="wv">0.05</span></label>
  <label><input type="checkbox" id="ref" checked> 純 KNbO₃</label>
  <label>表示 <select id="zoom"><option value="all">全体</option><option value="low">低振動数 (−8〜7 THz)</option></select></label>
</div>
<div class="card"><canvas id="cv" height="540"></canvas><div class="tip" id="tip2"></div>
<div class="legend"><span><svg width="18" height="4"><rect width="18" height="2" y="1" fill="var(--ref)"/></svg>純 KNbO₃</span>
<span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="rgb(var(--rb))"/></svg>Rb 置換（濃さ・大きさ = 重み W）</span></div>
<ul class="info" id="info"></ul></div>
<script>
const D = __DATA__;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const UNIT = { thz: [1, "THz"], mev: [4.135667, "meV"], cm: [33.35641, "cm⁻¹"] };
const PH = ["cubic", "tetra", "ortho", "rhombo"], COL = ["--c0", "--c1", "--c2", "--c3"];
const POINTS = ["Γ", "X", "M", "M_yz", "R"];
const frac = x => { const k = Math.round(x * 8); return k === 0 ? "0" : k === 8 ? "1" : `${k}/8`; };
const un = () => UNIT[document.getElementById("unit").value];
let pt = "Γ", ci = D.comps.length - 1, cur = 0, pts1 = [], pts2 = [];
function ticksFor(lo, hi, n) {
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => (hi - lo) / s <= n);
  const out = []; for (let t = Math.ceil(lo / st - 1e-9) * st; t <= hi + 1e-9; t += st) out.push(+t.toPrecision(10)); return out;
}
function setup(cv) {
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute("height");
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = +cv.dataset.h;
  cv.width = w * r; cv.height = h * r; cv.style.height = h + "px";
  const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
function seg(id, labels, get, set) {
  const el = document.getElementById(id); el.innerHTML = "";
  labels.forEach((l, i) => { const b = document.createElement("button"); b.textContent = l; b.onclick = () => { set(i); }; el.appendChild(b); });
  [...el.children].forEach((b, i) => b.classList.toggle("on", i === get()));
}
// ---- trend
function drawTrend() {
  seg("pts", POINTS.map(p => p.replace("M_yz", "M_yz")), () => POINTS.indexOf(pt), i => { pt = POINTS[i]; drawTrend(); });
  const [u, ul] = un(), cv = document.getElementById("tr"), [g, W, H] = setup(cv);
  const M = { l: 64, r: 20, t: 12, b: 34 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const all = PH.flatMap(p => (D.trend[p][pt] || []).filter(v => v[1] !== null).map(v => v[1]));
  let lo = Math.min(0, ...all), hi = Math.max(0, ...all); const pad = (hi - lo) * 0.08 + 0.2; lo -= pad; hi += pad;
  const X = v => M.l + v * pw, Y = v => M.t + ph - (v - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.lineWidth = 1; g.textAlign = "right";
  ticksFor(lo * u, hi * u, 6).forEach(t => { const y = Y(t / u); g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(t, M.l - 6, y + 4); });
  g.textAlign = "center";
  for (let k = 0; k <= 8; k++) { const x = X(k / 8); g.fillText(frac(k / 8), x, H - 14); }
  g.fillText("Rb 割合 x", M.l + pw / 2, H - 1);
  g.save(); g.translate(16, M.t + ph / 2); g.rotate(-Math.PI / 2); g.fillText(`${pt} の最も低い分枝 (${ul})`, 0, 0); g.restore();
  g.setLineDash([3, 3]); g.strokeStyle = css("--muted"); g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + pw, Y(0)); g.stroke(); g.setLineDash([]);
  pts1 = [];
  PH.forEach((p, k) => {
    const s = (D.trend[p][pt] || []).filter(v => v[1] !== null); if (!s.length) return;
    g.strokeStyle = g.fillStyle = css(COL[k]); g.lineWidth = 2; g.beginPath();
    s.forEach(([x, f], i) => i ? g.lineTo(X(x), Y(f)) : g.moveTo(X(x), Y(f))); g.stroke();
    s.forEach(([x, f]) => { g.beginPath(); g.arc(X(x), Y(f), 4, 0, 2 * Math.PI); g.fill(); pts1.push([X(x), Y(f), p, x, f]); });
  });
  document.getElementById("trleg").innerHTML = PH.map((p, k) => `<span><svg width="18" height="10"><rect width="18" height="3" y="4" fill="var(${COL[k]})"/></svg>${p}</span>`).join("");
  const xsAll = [...new Set(PH.flatMap(p => (D.trend[p][pt] || []).map(v => v[0])))].sort((a, b) => a - b);
  const fm = v => v === undefined || v === null ? "—" : `<span class="${v < 0 ? "neg" : ""}">${(v * u).toFixed(u > 10 ? 1 : 2)}</span>`;
  let s = `<tr><th>${pt} (${ul})</th>` + xsAll.map(x => `<th>${frac(x)}</th>`).join("") + "</tr>";
  PH.forEach(p => { const m = new Map((D.trend[p][pt] || []).map(v => [v[0], v[1]])); s += `<tr><td>${p}</td>` + xsAll.map(x => `<td>${fm(m.get(x))}</td>`).join("") + "</tr>"; });
  document.getElementById("trtab").innerHTML = s;
}
// ---- dispersion
function drawDisp() {
  seg("xs", D.comps.map(c => frac(c.x)), () => ci, i => { ci = i; drawDisp(); });
  const C = D.comps[ci];
  if (cur >= C.phases.length) cur = 0;
  seg("phs", C.phases.map(p => p.name), () => cur, i => { cur = i; drawDisp(); });
  const P = C.phases[cur], R = D.refbands[P.name], [u, ul] = un();
  const wmin = +document.getElementById("wmin").value, showRef = document.getElementById("ref").checked || ci === 0;
  const cv = document.getElementById("cv"), [g, W, H] = setup(cv);
  const M = { l: 64, r: 16, t: 10, b: 30 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const xmax = Math.max(...(P.x.length ? P.x : R.rx));
  const fl = R.rb.flat().concat(P.f);
  let lo = Math.min(0, ...fl), hi = Math.max(...fl);
  if (document.getElementById("zoom").value === "low") { lo = -8; hi = 7; } else { hi = hi * 1.03 + 0.2; lo = lo < 0 ? lo * 1.06 - 0.2 : 0; }
  const X = v => M.l + v / xmax * pw, Y = v => M.t + ph - (v - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.lineWidth = 1; g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "right";
  ticksFor(lo * u, hi * u, Math.max(4, Math.floor(ph / 50))).forEach(t => { const y = Y(t / u); g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(t, M.l - 6, y + 4); });
  g.textAlign = "center";
  P.ticks.forEach(([t, l]) => { g.beginPath(); g.moveTo(X(t), M.t); g.lineTo(X(t), M.t + ph); g.stroke(); g.fillText(l, X(t), H - 10); });
  g.save(); g.translate(16, M.t + ph / 2); g.rotate(-Math.PI / 2); g.fillText(`振動数 (${ul})`, 0, 0); g.restore();
  g.setLineDash([3, 3]); g.strokeStyle = css("--muted"); g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + pw, Y(0)); g.stroke(); g.setLineDash([]);
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  if (showRef) {
    g.strokeStyle = css("--ref"); g.globalAlpha = ci === 0 ? 1 : 0.55; g.lineWidth = ci === 0 ? 1.6 : 1.2;
    R.rb.forEach(b => { g.beginPath(); b.forEach((v, i) => { const x = X(R.rx[i]), y = Y(v); (i === 0 || R.rx[i] === R.rx[i - 1]) ? g.moveTo(x, y) : g.lineTo(x, y); }); g.stroke(); });
    g.globalAlpha = 1;
  }
  const rb = css("--rb"); pts2 = [];
  P.w.map((w, i) => i).filter(i => P.w[i] >= wmin).sort((a, b) => P.w[a] - P.w[b]).forEach(i => {
    const x = X(P.x[i]), y = Y(P.f[i]), w = P.w[i];
    g.fillStyle = `rgba(${rb},${0.15 + 0.85 * w})`; g.beginPath(); g.arc(x, y, 1.2 + 2.6 * Math.sqrt(w), 0, 2 * Math.PI); g.fill();
    pts2.push([x, y, i]);
  });
  g.restore();
  document.getElementById("info").innerHTML = [`x = ${frac(C.x)}：${C.dir}`].concat(P.info).map(t => `<li>${t.replace(/</g, "&lt;")}</li>`).join("");
}
function hover(cvId, tipId, getPts, fmt) {
  const cv = document.getElementById(cvId), tip = document.getElementById(tipId);
  cv.addEventListener("mousemove", e => {
    const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, bd = 64; getPts().forEach(p => { const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd) { bd = d; best = p; } });
    if (!best) { tip.style.display = "none"; return; }
    tip.innerHTML = fmt(best); tip.style.display = "block";
    tip.style.left = Math.min(best[0] + 22, r.width - 300) + "px"; tip.style.top = (best[1] - 6) + "px";
  });
  cv.addEventListener("mouseleave", () => tip.style.display = "none");
}
hover("tr", "tip1", () => pts1, p => { const [u, ul] = un(); return `${p[2]}　x = ${frac(p[3])}　${pt}: ${(p[4] * u).toFixed(3)} ${ul}`; });
hover("cv", "tip2", () => pts2, p => { const P = D.comps[ci].phases[cur], i = p[2], [u, ul] = un();
  return `q = (${P.h[i].map(v => v.toFixed(3)).join(", ")})　f = ${(P.f[i] * u).toFixed(3)} ${ul}　W = ${P.w[i].toFixed(3)}`; });
document.getElementById("wmin").addEventListener("input", e => { document.getElementById("wv").textContent = (+e.target.value).toFixed(2); drawDisp(); });
["ref", "zoom"].forEach(id => document.getElementById(id).addEventListener("change", drawDisp));
document.getElementById("unit").addEventListener("change", () => { drawTrend(); drawDisp(); });
window.addEventListener("resize", () => { drawTrend(); drawDisp(); });
drawTrend(); drawDisp();
</script></main></body></html>
"""

if __name__ == "__main__":
    main()
