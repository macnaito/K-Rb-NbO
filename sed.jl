# フォノンのスペクトルエネルギー密度 (SED) を NVE トラジェクトリ (step_<n>.xyz) から計算する．
#
#   julia -t 4 --project=env_mac sed.jl output_result/out_nve_150K_phonon_Rb0.10
#   julia -t 4 --project=env_mac sed.jl <dir> --path G-X-Mxy-G-R-X --fmax 30 --dt-fs 0.5
#
# 定義 (擬立方 ABO₃ の n×n×n スーパーセル; 副格子 s = A, Nb, O(½½0), O(½0½), O(0½½))
#   V_sα(q,t) = Σ_cells √m_j v_jα(t) e^{-i q·R_cell}         (q = 2π(h,k,l)/a, h = 整数/n)
#   S(q,f)    = Σ_{s,α} |FFT_t[w(t) V_sα(q,t)]|²  を ±f で足し合わせ (S(q,f) = S(−q,−f) の対称化)
#   w(t): Hann 窓．位相は単位胞の原点 R_cell で取る (熱変位による位相ノイズを入れない)．
# 正規化: S は K/THz．Σ_q ∫S df = Σ_j m v_j² / k_B (窓で重み付けした時間平均) = (3N−3) T．
#   つまり 1 つの q で ∫S df ≈ 15 T (5 原子 × 3 方向のモードがそれぞれ k_B T を持つ)．
#
# 原子 → (単位胞, 副格子) の対応は先頭フレームの分率座標から決め (各サイトがちょうど 1 原子で
# 埋まることを検査)，以降のフレームは id で並べ替えて同じ対応を使う (出力は空間ソートされていて
# 行の順番がフレームごとに変わる)．
#
# 出力 (<dir> 内; --out で接頭辞を変更):
#   sed_path.tsv   経路上の各 q・各周波数の S (全体と副格子別)
#   sed_path.html  ブラウザで見るヒートマップ (q をクリックするとその q のスペクトル)
using FMD
using FFTW
using LinearAlgebra
using Printf

const USAGE = """
usage: julia --project=env_mac sed.jl <outdir> [--path G-X-Mxy-G-R-X] [--fmax 30] [--dt-fs 0.5]
                                               [--from-step 0] [--to-step <last>] [--out sed_path]
  --path       高対称点ラベルを - でつなぐ: $(join(["G", "X", "Y", "Z", "Mxy", "Mxz", "Myz", "R"], ", "))
  --fmax       出力する最大周波数 (THz)
  --dt-fs      MD の時間刻み (fs)．フレーム間隔 = (step 差) × dt
  --from-step  この step より後のフレームだけ使う (> from-step)
  --to-step    この step 以下のフレームだけ使う
"""

# 擬立方の高対称点 (2π/a 単位)．斜方晶 (P ∥ [011] など) では x, y, z が等価でないので軸ごとに区別する
const SPECIAL = Dict(
    "G" => (0.0, 0.0, 0.0),
    "X" => (0.5, 0.0, 0.0), "Y" => (0.0, 0.5, 0.0), "Z" => (0.0, 0.0, 0.5),
    "Mxy" => (0.5, 0.5, 0.0), "Mxz" => (0.5, 0.0, 0.5), "Myz" => (0.0, 0.5, 0.5),
    "R" => (0.5, 0.5, 0.5),
)
const SUBNAMES = ["A (K/Rb)", "Nb", "O(½½0)", "O(½0½)", "O(0½½)"]
const BASIS2 = [(0, 0, 0), (1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]   # 副格子の位置 × 2 (単位胞の分率)
const SUBSPECIES = [("K", "Rb"), ("Nb",), ("O",), ("O",), ("O",)]

function parse_cli(args)
    opts = Dict{String,String}()
    pos = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--")
            i < length(args) || error("$a に値が無い\n" * USAGE)
            opts[a[3:end]] = args[i+1]
            i += 2
        else
            push!(pos, a)
            i += 1
        end
    end
    length(pos) == 1 || error(USAGE)
    for k in keys(opts)
        k in ("path", "fmax", "dt-fs", "from-step", "to-step", "out") || error("不明なオプション --$k\n" * USAGE)
    end
    (; dir = pos[1],
       path = get(opts, "path", "G-X-Mxy-G-R-X"),
       fmax = parse(Float64, get(opts, "fmax", "30")),
       dt_fs = parse(Float64, get(opts, "dt-fs", "0.5")),
       from_step = parse(Int, get(opts, "from-step", "0")),
       to_step = parse(Int, get(opts, "to-step", string(typemax(Int)))),
       out = get(opts, "out", "sed_path"))
end

function list_frames(dir, from_step, to_step)
    frames = Tuple{Int,String}[]
    for f in readdir(dir)
        m = match(r"^step_(\d+)\.xyz$", f)
        m === nothing && continue
        s = parse(Int, m[1])
        from_step < s <= to_step && push!(frames, (s, joinpath(dir, f)))
    end
    sort!(frames)
    length(frames) >= 16 || error("$dir の step_<n>.xyz が $(length(frames)) 枚しかない (範囲 ($from_step, $to_step])")
    steps = first.(frames)
    ds = diff(steps)
    all(==(ds[1]), ds) || error("フレームの step 間隔が一定でない (例: $(unique(ds)[1:min(end, 5)]))．" *
                                "途中のファイルが欠けていないか確認する")
    frames, ds[1]
end

readframe(path) = only(open(FMD.readxyz, path))

symbols(fr) = [fr.info[:species][e] for e in fr.arrays[:elemid]]

"""先頭フレーム (id 順) から各原子の (副格子, 単位胞インデックス) を決める．"""
function assign_sites(fr, perm)
    N = length(fr)
    n = round(Int, cbrt(N / 5))
    5n^3 == N || error("原子数 $N が 5n³ でない (擬立方 ABO₃ の n×n×n スーパーセルを仮定)")
    frac = fr.arrays[:pos][perm, :]
    sym = symbols(fr)[perm]
    sub = zeros(Int, N)
    cell = Matrix{Int}(undef, N, 3)
    occ = zeros(Int, n, n, n, 5)
    maxdev = 0.0
    for i in 1:N
        g = 2n .* frac[i, :]                    # 単位: a/2
        m = round.(Int, g)
        maxdev = max(maxdev, maximum(abs.(g .- m)))
        m = mod.(m, 2n)
        b = Tuple(m .% 2)
        s = findfirst(==(b), BASIS2)
        s === nothing && error("原子 $i (id 順) が ABO₃ のどのサイトにも乗らない (basis $(b))")
        sym[i] in SUBSPECIES[s] || error("原子 $i: 元素 $(sym[i]) が副格子 $(SUBNAMES[s]) に乗っている")
        sub[i] = s
        cell[i, :] .= m .÷ 2 .+ 1
        occ[cell[i, 1], cell[i, 2], cell[i, 3], s] += 1
    end
    all(==(1), occ) || error("サイトの占有が 1 原子ずつになっていない (空き $(count(==(0), occ)), 重複 $(count(>(1), occ)))")
    # 最大ずれは a/2 単位．0.35 を超えると隣のサイトと取り違える恐れがある
    maxdev < 0.35 || error("理想サイトからのずれが大きすぎる (最大 $(round(maxdev, digits=3)) × a/2)")
    n, sub, cell, maxdev
end

function build_path(spec, n)
    labels = split(spec, '-')
    length(labels) >= 2 || error("--path は 2 点以上 (例 G-X-Mxy-G-R-X)")
    function grid(l)
        haskey(SPECIAL, l) || error("未知のラベル $l (使えるもの: $(join(sort(collect(keys(SPECIAL))), ", ")))")
        p = SPECIAL[l] .* n
        all(x -> isinteger(x), p) || error("$l = $(SPECIAL[l]) が $n×$n×$n セルの q 格子に乗らない")
        Int.(p)
    end
    pts = NTuple{3,Int}[]
    xs = Float64[]
    ticks = Tuple{Float64,String}[]
    x = 0.0
    P1 = grid(labels[1])
    push!(pts, P1); push!(xs, 0.0); push!(ticks, (0.0, labels[1]))
    for l in labels[2:end]
        P2 = grid(l)
        d = P2 .- P1
        g = gcd(d...)
        g == 0 && error("経路に同じ点が続いている ($l)")
        u = d .÷ g
        for k in 1:g
            push!(pts, P1 .+ u .* k)
            x += norm(u) / n
            push!(xs, x)
        end
        push!(ticks, (x, l))
        P1 = P2
    end
    pts, xs, ticks
end

function main(args)
    o = parse_cli(args)
    frames, dstep = list_frames(o.dir, o.from_step, o.to_step)
    nt = length(frames)
    dt_ps = dstep * o.dt_fs * 1e-3
    df = 1 / (nt * dt_ps)                       # THz
    @printf("%d frames (step %d..%d, 間隔 %d step = %.3f fs), 全長 %.3f ps → 周波数分解能 %.4f THz, ナイキスト %.1f THz\n",
            nt, frames[1][1], frames[end][1], dstep, dt_ps * 1e3, nt * dt_ps, df, 1 / (2dt_ps))

    fr1 = readframe(frames[1][2])
    perm1 = sortperm(fr1.arrays[:id])
    ids_ref = fr1.arrays[:id][perm1]
    allunique(ids_ref) || error("先頭フレームの id が重複している")
    n, sub, cell, maxdev = assign_sites(fr1, perm1)
    masses = fr1.arrays[:masses][perm1]
    sqm = sqrt.(masses)
    @printf("%d×%d×%d セル, %d 原子; 理想サイトからの最大ずれ %.3f × a/2\n", n, n, n, length(fr1), maxdev)

    # w(t): Hann 窓 (両端 0)
    w = [sin(pi * (t - 0.5) / nt)^2 for t in 1:nt]

    V = zeros(ComplexF64, nt, n, n, n, 3, 5)
    mv2w = 0.0                                   # Σ_t w_t² Σ_j m v_j² (Parseval 検査用)
    for (t, (step, path)) in enumerate(frames)
        fr = t == 1 ? fr1 : readframe(path)
        p = sortperm(fr.arrays[:id])
        fr.arrays[:id][p] == ids_ref || error("$path: 原子の id 集合が先頭フレームと違う")
        v = fr.arrays[:velo]
        for i in eachindex(sub)
            j = p[i]
            c1, c2, c3 = cell[i, 1], cell[i, 2], cell[i, 3]
            for α in 1:3
                V[t, c1, c2, c3, α, sub[i]] = w[t] * sqm[i] * v[j, α]
                mv2w += w[t]^2 * masses[i] * v[j, α]^2
            end
        end
        t % 200 == 0 && @printf("  read %d / %d\n", t, nt)
    end

    fft!(V, 1:4)          # 時間 + 空間 (FFTW の符号 e^{-i...}: q は e^{-iq·R}, f は e^{-i2πft})

    # Parseval: Σ|V(q,f)|² = nt n³ Σ_t w_t² Σ_j m v_j²
    lhs = sum(abs2, V)
    rhs = nt * n^3 * mv2w
    perr = abs(lhs - rhs) / rhs
    @printf("Parseval 検査: 相対誤差 %.2e\n", perr)
    perr < 1e-8 || error("Parseval 検査に失敗 (FFT・副格子の割り当てを確認)")

    # ±f を畳む: S(q,f) = |V(q,f)|² + |V(q,−f)|²  (f = 0 とナイキストは 1 回だけ)
    nf = nt ÷ 2 + 1
    UK = FMD.UNITS[:Kelvin]
    # Σ_q Σ_k a = nt n³ Σ_t w² Σ m v² なので，Σ_q Σ_k S df = UK Σ_t w² Σ m v² / Σ_t w² (K)
    norm_ = UK / (nt * n^3 * sum(abs2, w) * df)               # → K/THz
    S = zeros(nf, n, n, n, 5)
    for s in 1:5, c3 in 1:n, c2 in 1:n, c1 in 1:n, α in 1:3
        for k in 0:nf-1
            a = abs2(V[k+1, c1, c2, c3, α, s])
            kneg = mod(nt - k, nt)
            if kneg != k
                a += abs2(V[kneg+1, c1, c2, c3, α, s])
            end
            S[k+1, c1, c2, c3, s] += a * norm_
        end
    end
    freqs = (0:nf-1) .* df

    # 等分配の検査: Σ_q ∫S df / (5n³·3) ≈ T
    Ttot = sum(S) * df / (15n^3)
    @printf("Σ_q ∫S df / (15 n³) = %.2f K (窓で重み付けした平均温度に相当)\n", Ttot)

    pts, xs, ticks = build_path(o.path, n)
    kmax = findlast(<=(o.fmax), freqs)
    tsv = joinpath(o.dir, o.out * ".tsv")
    open(tsv, "w") do io
        println(io, "# SED (K/THz) along $(o.path); q = (h,k,l) in 2π/a (pseudocubic); ",
                "$(nt) frames, df = $(@sprintf("%.5f", df)) THz, Hann window")
        println(io, "iq\tx\th\tk\tl\tf_THz\tS_total\t", join(["S_A", "S_Nb", "S_O_hh0", "S_O_h0h", "S_O_0hh"], "\t"))
        for (iq, (p, x)) in enumerate(zip(pts, xs))
            c = mod.(p, n) .+ 1
            for k in 1:kmax
                ss = S[k, c[1], c[2], c[3], :]
                @printf(io, "%d\t%.6f\t%.4f\t%.4f\t%.4f\t%.5f\t%.6e", iq, x, p[1] / n, p[2] / n, p[3] / n, freqs[k], sum(ss))
                for s in 1:5
                    @printf(io, "\t%.6e", ss[s])
                end
                println(io)
            end
        end
    end
    println("wrote ", tsv)

    html = joinpath(o.dir, o.out * ".html")
    write_html(html, o, pts, xs, ticks, freqs[1:kmax], [S[1:kmax, (mod.(p, n) .+ 1)..., :] for p in pts], n, nt, df, Ttot)
    println("wrote ", html)
end

jnum(x) = (x == 0 ? "0" : @sprintf("%.4g", x))
jarr(v) = "[" * join(jnum.(v), ",") * "]"

function write_html(path, o, pts, xs, ticks, freqs, Sq, n, nt, df, Ttot)
    # comps: 1 = 全体, 2..6 = 副格子
    comps = [[jarr(vec(sum(Sq[iq], dims = 2))) for iq in eachindex(Sq)]]
    for s in 1:5
        push!(comps, [jarr(Sq[iq][:, s]) for iq in eachindex(Sq)])
    end
    qlab = [@sprintf("(%s, %s, %s)", jnum(p[1] / n), jnum(p[2] / n), jnum(p[3] / n)) for p in pts]
    data = "{" *
        "\"f\":" * jarr(freqs) * "," *
        "\"x\":" * jarr(xs) * "," *
        "\"q\":[" * join(["\"" * q * "\"" for q in qlab], ",") * "]," *
        "\"ticks\":[" * join(["[" * jnum(t[1]) * ",\"" * (t[2] == "G" ? "Γ" : t[2]) * "\"]" for t in ticks], ",") * "]," *
        "\"comps\":[" * join(["[" * join(c, ",") * "]" for c in comps], ",") * "]," *
        "\"names\":[\"全体\"," * join(["\"" * s * "\"" for s in SUBNAMES], ",") * "]," *
        "\"meta\":\"" * replace(abspath(o.dir), "\\" => "/") *
            @sprintf("・%d×%d×%d セル・%d フレーム・Δf = %.3f THz・Σ∫S df/15n³ = %.1f K", n, n, n, nt, df, Ttot) * "\"" *
        "}"
    write(path, replace(HTML_TEMPLATE, "__DATA__" => data))
end

const HTML_TEMPLATE = raw"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phonon SED</title>
<style>
:root { --bg:#fbfbfa; --surface:#ffffff; --text:#1f1f1e; --muted:#6b6a66; --grid:#e3e2dd; --accent:#c2410c; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --accent:#fb923c; } }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui, -apple-system, "Hiragino Sans", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 14px; font-size:12px; }
.controls { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-bottom:10px; font-size:13px; }
select, input { font:inherit; }
.card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:10px; margin-bottom:14px; }
canvas { display:block; width:100%; }
.hint { color:var(--muted); font-size:12px; margin:4px 0 0; }
</style></head><body><main>
<h1>フォノン SED</h1>
<p class="sub" id="sub"></p>
<div class="controls">
  <label>成分 <select id="comp"></select></label>
  <label>色の範囲 <select id="range"><option value="2">2 桁</option><option value="3" selected>3 桁</option><option value="4">4 桁</option></select></label>
  <label><input type="checkbox" id="cm"> cm⁻¹ 表示</label>
</div>
<div class="card"><canvas id="map" height="520"></canvas><p class="hint">列をクリックすると，その q のスペクトルを下に表示</p></div>
<div class="card"><canvas id="spec" height="260"></canvas></div>
<script>
const D = __DATA__;
document.getElementById("sub").textContent = D.meta;
const compSel = document.getElementById("comp");
D.names.forEach((n, i) => compSel.add(new Option(n, i)));
let selQ = 0;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
// viridis 近似
const STOPS = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
function cmap(u) {
  u = Math.min(1, Math.max(0, u)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(u)), t = u - i, a = STOPS[i], b = STOPS[i + 1];
  return `rgb(${a.map((c, k) => Math.round(c + (b[k] - c) * t)).join(",")})`;
}
function setup(cv) {
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.height / (cv._r || 1);
  cv._r = r; cv.width = w * r; cv.height = h * r; cv.style.height = h + "px";
  const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
const unit = () => document.getElementById("cm").checked ? 33.35641 : 1;
const ulab = () => document.getElementById("cm").checked ? "cm⁻¹" : "THz";
function ticksFor(lo, hi, n) {
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 5, 10].map(m => m * mag).find(s => (hi - lo) / s <= n);
  const out = []; for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) out.push(+t.toPrecision(10)); return out;
}
let geom = null;
function drawMap() {
  const cv = document.getElementById("map"), [g, W, H] = setup(cv);
  const M = { l: 56, r: 70, t: 10, b: 30 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const S = D.comps[+compSel.value], f = D.f, x = D.x, nq = x.length, xmax = x[nq - 1];
  let vmax = 0; S.forEach(col => col.forEach((v, k) => { if (k > 0 && v > vmax) vmax = v; }));
  const dec = +document.getElementById("range").value, vmin = vmax * Math.pow(10, -dec);
  const fmax = f[f.length - 1], df = f[1] - f[0];
  const X = v => M.l + v / xmax * pw, Y = v => M.t + ph - v / fmax * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  for (let i = 0; i < nq; i++) {
    const x0 = X(i === 0 ? 0 : (x[i - 1] + x[i]) / 2), x1 = X(i === nq - 1 ? xmax : (x[i] + x[i + 1]) / 2);
    for (let k = 0; k < f.length; k++) {
      const v = S[i][k]; g.fillStyle = cmap((Math.log10(Math.max(v, vmin)) - Math.log10(vmin)) / dec);
      g.fillRect(x0, Y(f[k] + df / 2), x1 - x0 + 0.5, ph / f.length + 0.5);
    }
  }
  g.strokeStyle = "rgba(255,255,255,.55)"; g.lineWidth = 1;
  g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "center";
  D.ticks.forEach(([t, l]) => { g.beginPath(); g.moveTo(X(t), M.t); g.lineTo(X(t), M.t + ph); g.stroke(); g.fillText(l, X(t), H - 10); });
  g.textAlign = "right";
  const u = unit(); ticksFor(0, fmax * u, Math.max(3, Math.floor(ph / 55))).forEach(t => { const y = Y(t / u); g.fillText(t, M.l - 6, y + 4); });
  g.save(); g.translate(14, M.t + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText(`周波数 (${ulab()})`, 0, 0); g.restore();
  // 選択中の q
  g.strokeStyle = css("--accent"); g.lineWidth = 2; g.strokeRect(X(x[selQ]) - 3, M.t, 6, ph);
  // カラーバー
  const cbx = M.l + pw + 18;
  for (let j = 0; j < ph; j++) { g.fillStyle = cmap(1 - j / ph); g.fillRect(cbx, M.t + j, 12, 1.5); }
  g.fillStyle = css("--muted"); g.textAlign = "left";
  for (let d = 0; d <= dec; d++) g.fillText(d ? `1e-${d}` : "最大", cbx + 15, M.t + ph * d / dec + 4);
  geom = { X, M, pw };
}
function drawSpec() {
  const cv = document.getElementById("spec"), [g, W, H] = setup(cv);
  const M = { l: 56, r: 70, t: 22, b: 30 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const S = D.comps[+compSel.value][selQ], f = D.f, fmax = f[f.length - 1];
  let vmax = 0; S.forEach((v, k) => { if (k > 0 && v > vmax) vmax = v; });
  const dec = 4, lo = Math.log10(vmax) - dec, hi = Math.log10(vmax) + 0.2;
  const X = v => M.l + v / fmax * pw, Y = v => M.t + ph - (Math.log10(Math.max(v, 1e-300)) - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.textAlign = "center";
  const u = unit(); ticksFor(0, fmax * u, Math.max(3, Math.floor(pw / 55))).forEach(t => { const xx = X(t / u); g.beginPath(); g.moveTo(xx, M.t); g.lineTo(xx, M.t + ph); g.stroke(); g.fillText(t, xx, H - 10); });
  g.textAlign = "right"; for (let e = Math.ceil(lo); e <= hi; e++) { const y = Y(Math.pow(10, e)); g.fillText(`1e${e}`, M.l - 6, y + 4); }
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  g.strokeStyle = css("--accent"); g.lineWidth = 1.5; g.beginPath();
  S.forEach((v, k) => { const xx = X(f[k]), y = Y(v); k ? g.lineTo(xx, y) : g.moveTo(xx, y); }); g.stroke(); g.restore();
  g.fillStyle = css("--text"); g.textAlign = "left";
  g.fillText(`q = ${D.q[selQ]} (2π/a)・${D.names[+compSel.value]}・S (K/THz, 対数)`, M.l, 14);
}
function draw() { drawMap(); drawSpec(); }
document.getElementById("map").addEventListener("click", e => {
  const r = e.target.getBoundingClientRect(), px = e.clientX - r.left; let best = 0, bd = 1e9;
  D.x.forEach((v, i) => { const d = Math.abs(geom.X(v) - px); if (d < bd) { bd = d; best = i; } }); selQ = best; draw();
});
["comp", "range", "cm"].forEach(id => document.getElementById(id).addEventListener("change", draw));
window.addEventListener("resize", draw);
draw();
</script></main></body></html>
"""

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
