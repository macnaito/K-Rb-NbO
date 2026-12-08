#!/usr/bin/env python3
"""Interactive HTML of unfolded supercell spectra (phonon_supercell.jl) with the pure-crystal dispersion underneath.

    python3 phonon/unfolded_html.py output_result/harmonic_sc_Rb0.01_n6_seed678 \
        --ref output_result/harmonic_0K_Rb0.00_n6 [--path aniso] [-o <run>/unfolded.html]

One self-contained file: phase / unit / weight-cutoff / reference toggles, hover readout (q, f, W) and a table of the
lowest branch at the high-symmetry points (Rb: lowest weight-≥0.5 cluster; pure: lowest band).
"""
import argparse
import json
import os

HSP = {(0, 0, 0): "Γ", (0.5, 0, 0): "X", (0, 0.5, 0): "Y", (0, 0, 0.5): "Z",
       (0.5, 0.5, 0): "M", (0, 0.5, 0.5): "M_yz", (0.5, 0, 0.5): "M_xz", (0.5, 0.5, 0.5): "R"}
PHASES = ["cubic", "tetra", "ortho", "rhombo"]


def load_unfolded(fn, wmin):
    x, h, f, w, ticks, hsp = [], [], [], [], {}, []   # hsp: [(iq, x, label)] in path order
    rows = {}
    for line in open(fn):
        if line.startswith(("#", "iq")):
            continue
        c = line.rstrip("\n").split("\t")
        iq, xi, q = int(c[0]), float(c[1]), tuple(round(float(v), 4) for v in c[2:5])
        fi, wi = float(c[5]), float(c[6])
        rows.setdefault(iq, []).append((fi, wi))
        if q in HSP:
            ticks[round(xi, 6)] = HSP[q]
            if not hsp or hsp[-1][0] != iq:
                hsp.append((iq, round(xi, 6), HSP[q]))
        if wi < wmin:
            continue
        x.append(round(xi, 5)); h.append(q); f.append(round(fi, 4)); w.append(round(wi, 4))
    return x, h, f, w, ticks, hsp, rows


def lowest_cluster(modes, df=0.1, wsum=0.5):
    """Lowest band of an unfolded spectrum: the lowest mode whose ±df THz neighbourhood carries total weight ≥ wsum
    (a band split by disorder into several weak modes still counts); returns the weighted mean f of that cluster."""
    ms = sorted(modes)
    for fi, _ in ms:
        cl = [(f, w) for f, w in ms if abs(f - fi) <= df]
        W = sum(w for _, w in cl)
        if W >= wsum:
            return round(sum(f * w for f, w in cl) / W, 4)
    return None


def load_ref(fn, phase):
    x, F = [], []
    for line in open(fn):
        c = line.rstrip("\n").split("\t")
        if c[0] != phase:
            continue
        x.append(round(float(c[1]), 5)); F.append([round(float(v), 4) for v in c[5:]])
    return x, F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--ref", required=True)
    p.add_argument("--path", default="aniso")
    p.add_argument("--wstore", type=float, default=0.01, help="smallest weight stored in the HTML")
    p.add_argument("-o", default=None)
    a = p.parse_args()
    out = a.o or os.path.join(a.run, "unfolded.html")
    D = {"phases": [], "meta": os.path.abspath(a.run) + "　（純結晶: " + os.path.abspath(a.ref) + "）"}
    for ph in PHASES:
        fn = f"{a.run}/{ph}/unfolded_{a.path}.tsv"
        if not os.path.exists(fn):
            continue
        x, h, f, w, ticks, hsp, rows = load_unfolded(fn, a.wstore)
        xr, Fr = load_ref(f"{a.ref}/harmonic_{a.path}.tsv", ph)
        summ = os.path.join(a.run, ph, "summary.txt")
        info = [l[2:].strip() for l in open(summ) if l.startswith("# ")] if os.path.exists(summ) else []
        # lowest branch at each high-symmetry point of the path; a point shared by two segments appears twice
        # (approach direction matters at Γ through the LO–TO term), matched to the ref by occurrence order
        tab = []
        for k, (iq, tx, lab) in enumerate(hsp):
            if lab != "Γ" and k > 0 and hsp[k - 1][1] == tx:
                continue                                  # only Γ depends on the approach direction
            fs = lowest_cluster(rows[iq])
            occ = sum(1 for j in range(k) if hsp[j][1] == tx)
            js = [j for j in range(len(xr)) if abs(xr[j] - tx) < 1e-4]
            fp = min(Fr[js[min(occ, len(js) - 1)]]) if js else None
            if lab != "Γ":
                pass
            elif k + 1 < len(hsp) and hsp[k + 1][1] != tx and (k == 0 or hsp[k - 1][1] == tx):
                lab = f"{lab} (→{hsp[k + 1][2]})"
            elif k > 0 and hsp[k - 1][1] != tx:
                lab = f"{lab} ({hsp[k - 1][2]}→)"
            tab.append([lab, tx, fs, fp])
        D["phases"].append({"name": ph, "info": info, "x": x, "h": [list(q) for q in h], "f": f, "w": w,
                            "ticks": sorted([[t, l] for t, l in ticks.items()]), "rx": xr,
                            "rb": [list(b) for b in zip(*Fr)] if Fr else [], "tab": tab})
    html = TEMPLATE.replace("__DATA__", json.dumps(D, ensure_ascii=False, separators=(",", ":")))
    open(out, "w").write(html)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rb 置換のフォノン分散</title>
<style>
:root { --bg:#fbfbfa; --surface:#ffffff; --text:#1f1f1e; --muted:#6b6a66; --grid:#e3e2dd; --ref:#2563eb; --rb:200,30,30; --hl:#f59e0b; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --ref:#60a5fa; --rb:255,110,100; } }
:root[data-theme="dark"] { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --ref:#60a5fa; --rb:255,110,100; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui, -apple-system, "Hiragino Sans", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 14px; font-size:12px; word-break:break-all; }
.controls { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; margin-bottom:10px; font-size:13px; }
.seg button { font:inherit; padding:4px 12px; border:1px solid var(--grid); background:var(--surface); color:var(--text); cursor:pointer; }
.seg button:first-child { border-radius:6px 0 0 6px; } .seg button:last-child { border-radius:0 6px 6px 0; }
.seg button.on { background:var(--text); color:var(--bg); border-color:var(--text); }
select, input { font:inherit; }
.card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:10px; margin-bottom:14px; position:relative; }
canvas { display:block; width:100%; }
.hint { color:var(--muted); font-size:12px; margin:4px 0 0; }
#tip { position:absolute; pointer-events:none; background:var(--text); color:var(--bg); font-size:12px; padding:4px 8px; border-radius:6px; display:none; white-space:nowrap; }
.info { font-size:12px; color:var(--muted); margin:0; padding-left:18px; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:3px 12px; border-bottom:1px solid var(--grid); text-align:right; } th:first-child, td:first-child { text-align:left; }
.neg { color:#dc2626; } .wrap { overflow-x:auto; }
.legend span { display:inline-flex; align-items:center; gap:5px; margin-right:14px; font-size:12px; color:var(--muted); }
</style></head><body><main>
<h1>Rb 置換 KNbO₃ のフォノン分散（アンフォールド）</h1>
<p class="sub" id="sub"></p>
<div class="controls">
  <div class="seg" id="phs"></div>
  <label>単位 <select id="unit"><option value="thz">THz</option><option value="mev">meV</option><option value="cm">cm⁻¹</option></select></label>
  <label>重み W ≥ <input type="range" id="wmin" min="0.01" max="0.5" step="0.01" value="0.02"> <span id="wv">0.02</span></label>
  <label><input type="checkbox" id="ref" checked> 純 KNbO₃</label>
  <label>表示 <select id="zoom"><option value="all">全体</option><option value="low">低振動数 (−7〜7 THz)</option></select></label>
</div>
<div class="card"><canvas id="cv" height="560"></canvas><div id="tip"></div>
<div class="legend"><span><svg width="18" height="4"><rect width="18" height="2" y="1" fill="var(--ref)"/></svg>純 KNbO₃</span>
<span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="rgb(var(--rb))"/></svg>Rb 置換（点の濃さ・大きさ = 重み W）</span></div>
<p class="hint">負の値 = 虚数振動数（その変位で構造が不安定）。q は擬立方晶の (h,k,l)。W は各スーパーセルモードがその q の純結晶的な振動を含む割合（純結晶なら W = 1 の 15 本）。点にカーソルを合わせると値を表示。</p></div>
<div class="card"><b id="tt"></b>
<div class="wrap"><table id="tab"></table></div>
<p class="hint">Rb 置換：重み W の合計が 0.5 以上になる最も低いモード群（±0.1 THz）の重み付き平均。Rb で 1 本の分枝が弱いモード数本に分かれても 1 本として数える。純：最も低い分枝。</p>
<ul class="info" id="info"></ul></div>
<script>
const D = __DATA__;
document.getElementById("sub").textContent = D.meta;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const UNIT = { thz: [1, "THz"], mev: [4.135667, "meV"], cm: [33.35641, "cm⁻¹"] };
let cur = 0, pts = [];
const phs = document.getElementById("phs");
D.phases.forEach((p, i) => { const b = document.createElement("button"); b.textContent = p.name; b.onclick = () => { cur = i; render(); }; phs.appendChild(b); });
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
const lab = l => l.replace("M_yz", "M_yz");
function draw() {
  const P = D.phases[cur], [u, ul] = UNIT[document.getElementById("unit").value];
  const wmin = +document.getElementById("wmin").value, showRef = document.getElementById("ref").checked;
  const cv = document.getElementById("cv"), [g, W, H] = setup(cv);
  const M = { l: 64, r: 16, t: 10, b: 30 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const xmax = Math.max(...P.x);
  let lo = Math.min(0, ...P.f), hi = Math.max(...P.f);
  if (document.getElementById("zoom").value === "low") { lo = -7; hi = 7; } else { hi = hi * 1.03 + 0.2; lo = lo < 0 ? lo * 1.06 - 0.2 : 0; }
  const X = v => M.l + v / xmax * pw, Y = v => M.t + ph - (v - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.lineWidth = 1; g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "right";
  ticksFor(lo * u, hi * u, Math.max(4, Math.floor(ph / 50))).forEach(t => { const y = Y(t / u); g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(t, M.l - 6, y + 4); });
  g.textAlign = "center";
  P.ticks.forEach(([t, l]) => { g.beginPath(); g.moveTo(X(t), M.t); g.lineTo(X(t), M.t + ph); g.stroke(); g.fillText(lab(l), X(t), H - 10); });
  g.save(); g.translate(16, M.t + ph / 2); g.rotate(-Math.PI / 2); g.fillText(`振動数 (${ul})`, 0, 0); g.restore();
  g.setLineDash([3, 3]); g.strokeStyle = css("--muted"); g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + pw, Y(0)); g.stroke(); g.setLineDash([]);
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  if (showRef) {
    g.strokeStyle = css("--ref"); g.globalAlpha = 0.55; g.lineWidth = 1.2;
    P.rb.forEach(b => { g.beginPath(); b.forEach((v, i) => { const x = X(P.rx[i]), y = Y(v); (i === 0 || P.rx[i] === P.rx[i - 1]) ? g.moveTo(x, y) : g.lineTo(x, y); }); g.stroke(); });
    g.globalAlpha = 1;
  }
  const rb = css("--rb"); pts = [];
  const order = P.w.map((w, i) => i).filter(i => P.w[i] >= wmin).sort((a, b) => P.w[a] - P.w[b]);
  order.forEach(i => {
    const x = X(P.x[i]), y = Y(P.f[i]), w = P.w[i];
    g.fillStyle = `rgba(${rb},${0.15 + 0.85 * w})`; g.beginPath(); g.arc(x, y, 1.2 + 2.6 * Math.sqrt(w), 0, 2 * Math.PI); g.fill();
    pts.push([x, y, i]);
  });
  g.restore();
}
function table() {
  const P = D.phases[cur], [u, ul] = UNIT[document.getElementById("unit").value];
  document.getElementById("tt").textContent = `${P.name}：高対称点での最も低い分枝 (${ul})`;
  const fm = v => v === null ? "—" : `<span class="${v < 0 ? "neg" : ""}">${(v * u).toFixed(u > 10 ? 1 : 3)}</span>`;
  let s = "<tr><th>点</th><th>純 KNbO₃</th><th>Rb 置換</th><th>差</th></tr>";
  P.tab.forEach(([l, x, frb, fp]) => { s += `<tr><td>${lab(l)}</td><td>${fm(fp)}</td><td>${fm(frb)}</td><td>${frb !== null && fp !== null ? ((frb - fp) * u).toFixed(u > 10 ? 2 : 3) : "—"}</td></tr>`; });
  document.getElementById("tab").innerHTML = s;
  document.getElementById("info").innerHTML = P.info.map(t => `<li>${t.replace(/</g, "&lt;")}</li>`).join("");
}
function render() { [...phs.children].forEach((b, i) => b.classList.toggle("on", i === cur)); draw(); table(); }
const tip = document.getElementById("tip"), cvs = document.getElementById("cv");
cvs.addEventListener("mousemove", e => {
  const r = cvs.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = 64;
  pts.forEach(p => { const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd) { bd = d; best = p; } });
  if (!best) { tip.style.display = "none"; return; }
  const P = D.phases[cur], i = best[2], [u, ul] = UNIT[document.getElementById("unit").value];
  tip.innerHTML = `q = (${P.h[i].map(v => v.toFixed(3)).join(", ")})　f = ${(P.f[i] * u).toFixed(3)} ${ul}　W = ${P.w[i].toFixed(3)}`;
  tip.style.display = "block"; tip.style.left = Math.min(best[0] + 22, r.width - 300) + "px"; tip.style.top = (best[1] - 6) + "px";
});
cvs.addEventListener("mouseleave", () => tip.style.display = "none");
document.getElementById("wmin").addEventListener("input", e => { document.getElementById("wv").textContent = (+e.target.value).toFixed(2); draw(); });
["unit", "ref", "zoom"].forEach(id => document.getElementById(id).addEventListener("change", render));
window.addEventListener("resize", draw);
render();
</script></main></body></html>
"""

if __name__ == "__main__":
    main()
