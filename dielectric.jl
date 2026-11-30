# 誘電関数 ε(ω) を MD の全双極子の揺らぎから計算する（古典揺動散逸定理，tin-foil 境界）．
#
#   julia -t 4 --project=env_mac dielectric.jl output_result/out_nve_150K_phonon_Rb0.10
#   julia -t 4 --project=env_mac dielectric.jl <dir> --einf auto --maxlag-ps 5 --fmax 30
#
# 定義（ガウス単位．M = Σ q_c r_c + q_s r_s は殻変位による電子分極も含む全双極子）
#   C_αβ(t) = ⟨δM_α(0) δM_β(t)⟩                  （δM = M − ⟨M⟩．α↔β で対称化）
#   ε_αβ(ω) = ε∞,αβ + (4π/(V k_B T)) [C_αβ(0) + iω ∫₀^∞ w(t) C_αβ(t) e^{iωt} dt]
#   w(t): 0..maxlag の Hann ラグ窓（短いトラジェクトリでの C(t) の雑音を抑える．分解能 ~ 1/maxlag）
#   ε(ω→0) = ε∞ + 4π⟨δM δMᵀ⟩/(V k_B T) が静的誘電率（揺らぎ公式）．
# 適用条件: Ewald/PME の導体 (tin-foil) 境界で回した MD（params に :surface_term が無い）．
#   断熱殻模型では殻は瞬時に応答するので，M の揺らぎに入るのはイオン（核）の運動だけ．
#   その分の電子応答 ε∞ は別に与える: 殻だけを緩和させた線形応答 (FMD.linear_response!)．
#
# 入力: <dir>/log.txt（1 行 = 1 MD ステップ．temp | lattice(9) | dipole(3) | dipole_phys(3) | volume | …，
#       双極子は e·Å，体積は Å³）．使うのは dipole_phys（セル変形に共変な双極子; NVE では dipole と同じ揺らぎ）．
# ε∞: --einf auto なら <dir>/einf.tsv があればそれを読み，無ければ <dir> の最初の step_<n>.xyz で
#       FMD.linear_response! を走らせて書き出す（2,560 原子で ~2 分）．数値（1 個 = 等方 or 6 個 = xx,yy,zz,yz,xz,xy）
#       を直接与えることも，--einf none（= 1）にすることもできる．
#
# 出力 (<dir> 内; --out で接頭辞を変更):
#   dielectric.tsv   f(THz), 各方向の Re ε, Im ε, Im(−1/ε)（損失関数）と 6 成分
#   dielectric.html  ブラウザで見るグラフ（方向の切り替え，TO/LO ピーク一覧）
# 横波 TO = Im ε のピーク，縦波 LO = 損失関数 Im(−1/ε) のピーク．
using FMD
using FFTW
using LinearAlgebra
using Printf
using Statistics

const USAGE = """
usage: julia --project=env_mac dielectric.jl <outdir> [--einf auto|none|<v>|<xx,yy,zz,yz,xz,xy>]
            [--maxlag-ps <T/2>] [--fmax 30] [--dt-fs 0.5] [--from-step 0] [--to-step <last>]
            [--temp <log の平均>] [--pot ./ACEP.jld2] [--out dielectric]
  --einf       電子誘電率 ε∞（auto: einf.tsv を読むか linear_response! で計算）
  --maxlag-ps  相関関数のラグ窓の長さ (ps)．長いほど高分解能・高雑音
  --dt-fs      MD の時間刻み (fs)．log.txt は 1 行 = 1 ステップ
  --from-step  この step より後だけ使う (> from-step)
  --to-step    この step 以下だけ使う
"""

const E2_EVA = 14.399645      # e²/(4πε₀) [eV·Å] = ガウス単位の e²
const KB_EV = 8.617333262e-5  # [eV/K]
const THZ_TO_CM = 33.35641
# 擬立方の方向（斜方晶 P ∥ [011] なら [100], [011], [01̄1] がほぼ主軸）
const DIRS = [("x", [1.0, 0, 0]), ("y", [0, 1.0, 0]), ("z", [0, 0, 1.0]),
              ("[011]", [0, 1.0, 1.0] ./ sqrt(2)), ("[01-1]", [0, 1.0, -1.0] ./ sqrt(2)),
              ("[111]", [1.0, 1.0, 1.0] ./ sqrt(3))]
const COMPS = [(1, 1), (2, 2), (3, 3), (2, 3), (1, 3), (1, 2)]
const CNAMES = ["xx", "yy", "zz", "yz", "xz", "xy"]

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
        k in ("einf", "maxlag-ps", "fmax", "dt-fs", "from-step", "to-step", "temp", "pot", "out") ||
            error("不明なオプション --$k\n" * USAGE)
    end
    (; dir = pos[1],
       einf = get(opts, "einf", "auto"),
       maxlag_ps = haskey(opts, "maxlag-ps") ? parse(Float64, opts["maxlag-ps"]) : NaN,
       fmax = parse(Float64, get(opts, "fmax", "30")),
       dt_fs = parse(Float64, get(opts, "dt-fs", "0.5")),
       from_step = parse(Int, get(opts, "from-step", "0")),
       to_step = parse(Int, get(opts, "to-step", string(typemax(Int)))),
       temp = haskey(opts, "temp") ? parse(Float64, opts["temp"]) : NaN,
       pot = get(opts, "pot", "./ACEP.jld2"),
       out = get(opts, "out", "dielectric"))
end

sym6(v) = [v[1] v[6] v[5]; v[6] v[2] v[4]; v[5] v[4] v[3]]

"""log.txt → (step, temp, M (nt×3, e·Å), volume)．行番号 = ステップ番号．"""
function read_log(dir, from_step, to_step)
    steps, T, M, V = Int[], Float64[], Vector{Float64}[], Float64[]
    for (s, ln) in enumerate(eachline(joinpath(dir, "log.txt")))
        from_step < s <= to_step || continue
        c = split(ln)
        length(c) >= 18 || error("log.txt の $s 行目の列数が足りない ($(length(c)))")
        push!(steps, s); push!(T, parse(Float64, c[1]))
        push!(M, parse.(Float64, c[14:16])); push!(V, parse(Float64, c[17]))
    end
    length(steps) >= 64 || error("log.txt の範囲 ($from_step, $to_step] に $(length(steps)) 行しかない")
    steps, T, permutedims(reduce(hcat, M)), V
end

"""殻だけの線形応答 (clamped-ion, tin-foil) で ε∞ とボルン有効電荷を計算する．"""
function compute_einf(xyz, potpath)
    pot = FMD.loadpotential(potpath)
    p = (; pot..., input = xyz, backend = :cpu, pme_meshsize = 1.0, efield = zeros(3), cgtol = 1e-8,
         cgmaxiter = 200, skin = 0.2, timestep = 1.0, thermostat = :none, barostat = :none,
         output_interval = 1, nsteps = 1, initial_temperature = 0.0, target_temperature = 0.0,
         output_dir = tempdir(), ewald_tolerance = 1e-6)
    p = (; FMD.default_params(Val(:NPTMD), p)..., p...)
    atoms = only(open(FMD.readxyz, xyz))
    FMD.setelemid!(atoms, p.elements)          # 種の番号をポテンシャルの順に（忘れると電荷が入れ違う）
    N = length(atoms)
    for k in (:becex, :becey, :becez)
        atoms.arrays[k] = zeros(N, 3)
    end
    atoms.info[:dielectric_tensor] = zeros(6)
    pp = (; p..., alpha = FMD.ewaldcoeff(p), efield = zeros(3))
    ew = FMD.EwaldInfo(atoms.info[:lattice], pp)
    nl = FMD.neighborlist(atoms, pp.rc, pp.skin)
    FMD.linear_response!(atoms, nl, ew, pp; tol = 1e-7, maxiter = 200)
    eps = copy(atoms.info[:dielectric_tensor])
    # 種ごとの平均ボルン有効電荷 (対角) と音響総和則
    names = Dict(v => k for (k, v) in p.elements)
    el = atoms.arrays[:elemid]
    zrows = String[]
    for e in sort(unique(el))
        ii = findall(==(e), el)
        z = [mean(atoms.arrays[:becex][ii, 1]), mean(atoms.arrays[:becey][ii, 2]), mean(atoms.arrays[:becez][ii, 3])]
        push!(zrows, @sprintf("# Z*_%s (xx,yy,zz mean of %d)\t%.4f\t%.4f\t%.4f", names[e], length(ii), z...))
    end
    asr = maximum(abs, vcat(sum(atoms.arrays[:becex], dims = 1), sum(atoms.arrays[:becey], dims = 1),
                            sum(atoms.arrays[:becez], dims = 1)))
    eps, zrows, asr
end

function get_einf(o)
    o.einf == "none" && return Matrix{Float64}(I, 3, 3), "none (= 1)"
    if o.einf != "auto"
        v = parse.(Float64, split(o.einf, ","))
        length(v) == 1 && return v[1] * Matrix{Float64}(I, 3, 3), "given"
        length(v) == 6 && return sym6(v), "given"
        error("--einf は 1 個か 6 個の数値")
    end
    cache = joinpath(o.dir, "einf.tsv")
    if isfile(cache)
        ln = first(l for l in eachline(cache) if !startswith(l, "#"))
        return sym6(parse.(Float64, split(ln))), "read $cache"
    end
    ms = filter(!isnothing, [match(r"^step_(\d+)\.xyz$", f) for f in readdir(o.dir)])
    frames = sort([(parse(Int, m[1]), m.match) for m in ms])
    isempty(frames) && error("$(o.dir) に step_<n>.xyz が無いので ε∞ を計算できない (--einf で数値を与える)")
    xyz = joinpath(o.dir, frames[1][2])
    println("ε∞: $xyz で linear_response! を計算中 (数分)…")
    t0 = time()
    eps, zrows, asr = compute_einf(xyz, o.pot)
    open(cache, "w") do io
        println(io, "# clamped-ion (electronic) dielectric tensor from FMD.linear_response! on $(frames[1][2])")
        println(io, "# xx yy zz yz xz xy")
        println(io, join((@sprintf("%.6f", x) for x in eps), " "))
        foreach(r -> println(io, r), zrows)
        @printf(io, "# acoustic sum rule max |Σ Z*| = %.2e\n", asr)
    end
    foreach(println, zrows)
    @printf("  音響総和則 max|ΣZ*| = %.2e，%.0f s\n", asr, time() - t0)
    sym6(eps), "computed ($(frames[1][2])) → $cache"
end

"""対称化した相関 C[k+1, α, β] = Σ_t δM_α(t) δM_β(t+k)/nt (k = 0..L)．"""
function correlation(dM, L)
    nt = size(dM, 1)
    nf = nextprod([2, 3, 5], 2nt)
    X = fft([dM; zeros(nf - nt, 3)], 1)
    C = zeros(L + 1, 3, 3)
    for a in 1:3, b in 1:3
        c = real(ifft(conj.(X[:, a]) .* X[:, b]))
        C[:, a, b] .= c[1:L+1] ./ nt
    end
    for a in 1:3, b in a+1:3
        s = (C[:, a, b] .+ C[:, b, a]) ./ 2
        C[:, a, b] .= s; C[:, b, a] .= s
    end
    C
end

"""χ_ion(ω) の 3×3 テンソル（ε − ε∞ = 4π χ_ion）を周波数グリッド上で返す．"""
function ionic_response(C, dt_ps, beta, V, fmax)
    L = size(C, 1) - 1
    w = [0.5 * (1 + cos(pi * k / L)) for k in 0:L]
    nf = nextprod([2, 3, 5], 16L)                 # 細かい周波数グリッド (補間用の 0 詰め)
    df = 1 / (nf * dt_ps)
    kmax = min(nf ÷ 2, floor(Int, fmax / df) + 1)
    f = (0:kmax-1) .* df
    eps_ion = zeros(ComplexF64, kmax, 3, 3)
    pref = 4pi * E2_EVA * beta / V
    for a in 1:3, b in 1:3
        g = zeros(ComplexF64, nf)
        g[1:L+1] .= w .* C[:, a, b]
        G = bfft(g)[1:kmax]                       # Σ_k g_k e^{+iωk dt}
        G = dt_ps .* (G .- g[1] / 2)              # 台形則
        eps_ion[:, a, b] .= pref .* (C[1, a, b] .+ im .* (2pi .* f) .* G)
    end
    f, eps_ion, df
end

"""±win (THz) の範囲で最大，かつ全体の最大の frac 倍より大きい点をピークとする（雑音の細かい山を拾わない）．"""
function peaks(f, y; frac = 0.05, fmin = 0.3, win = 0.5)
    ok = f .>= fmin
    any(ok) || return Float64[]
    ymax = maximum(y[ok])
    ymax > 0 || return Float64[]
    df = f[2] - f[1]
    m = max(1, round(Int, win / df))
    [f[k] for k in eachindex(y) if ok[k] && y[k] > frac * ymax &&
                                   y[k] == maximum(y[max(1, k - m):min(end, k + m)])]
end

function main(args)
    o = parse_cli(args)
    steps, Tlog, M, V = read_log(o.dir, o.from_step, o.to_step)
    nt = length(steps)
    all(==(1), diff(steps)) || error("log.txt の行が連続していない")
    dt_ps = o.dt_fs * 1e-3
    T = isnan(o.temp) ? mean(Tlog) : o.temp
    Vm = mean(V)
    beta = 1 / (KB_EV * T)
    L = isnan(o.maxlag_ps) ? nt ÷ 2 : min(nt - 1, round(Int, o.maxlag_ps / dt_ps))
    @printf("%s: steps %d..%d (%d 行，%.3f ps)，T = %.2f K，V = %.2f Å³，ラグ窓 %.3f ps\n",
            o.dir, steps[1], steps[end], nt, nt * dt_ps, T, Vm, L * dt_ps)
    maximum(V) - minimum(V) > 1e-6 * Vm && println("  注意: 体積が変化している (NPT?)．平均体積を使う")

    einf, einf_src = get_einf(o)
    println("ε∞ [", einf_src, "]: diag = ", join((@sprintf("%.3f", einf[i, i]) for i in 1:3), ", "),
            @sprintf("  (yz, xz, xy) = %.3f, %.3f, %.3f", einf[2, 3], einf[1, 3], einf[1, 2]))

    dM = M .- mean(M, dims = 1)
    C = correlation(dM, L)
    f, eps_ion, df = ionic_response(C, dt_ps, beta, Vm, o.fmax)
    eps = similar(eps_ion)
    for k in axes(eps, 1)
        eps[k, :, :] .= einf .+ eps_ion[k, :, :]
    end

    # 静的誘電率（揺らぎ公式）と前半/後半の比較（収束の目安）
    stat(dm) = einf .+ 4pi * E2_EVA * beta / Vm .* (dm' * dm ./ size(dm, 1))
    eps0 = stat(dM)
    h = nt ÷ 2
    e1 = stat(M[1:h, :] .- mean(M[1:h, :], dims = 1)); e2 = stat(M[h+1:end, :] .- mean(M[h+1:end, :], dims = 1))
    println("\n静的誘電率 ε(0) = ε∞ + 4π⟨δMδMᵀ⟩/(V k_B T)  [前半 / 後半]   ※ 低振動数モードの揺らぎは遅いので短い MD では未収束")
    for (nm, e) in DIRS
        @printf("  %-7s %9.2f   [%8.2f / %8.2f]\n", nm, e' * eps0 * e, e' * e1 * e, e' * e2 * e)
    end
    ev = eigen(Symmetric(eps0))
    println("  主値 ", join((@sprintf("%.2f", x) for x in ev.values), ", "), "  主軸 ",
            join((@sprintf("(%.2f,%.2f,%.2f)", ev.vectors[:, i]...) for i in 1:3), " "))

    # 方向ごとの ε(ω)，損失関数，ピーク
    dirdata = []
    println("\nピーク (THz)   TO = Im ε の極大，LO = Im(−1/ε) の極大   (Δf_grid = $(@sprintf("%.3f", df)) THz，窓による分解能 ~ $(@sprintf("%.2f", 1 / (L * dt_ps))) THz)")
    for (nm, e) in DIRS
        ee = [e' * eps[k, :, :] * e for k in axes(eps, 1)]
        loss = imag.(-1 ./ ee)
        to = peaks(f, imag.(ee)); lo = peaks(f, loss)
        @printf("  %-7s TO: %s\n          LO: %s\n", nm, join((@sprintf("%.2f", x) for x in to), " "),
                join((@sprintf("%.2f", x) for x in lo), " "))
        push!(dirdata, (nm, ee, loss, to, lo))
    end

    tsv = joinpath(o.dir, o.out * ".tsv")
    open(tsv, "w") do io
        @printf(io, "# %s  T=%.3f K  V=%.4f A^3  nt=%d  dt=%.4f fs  maxlag=%.4f ps  einf=%s\n",
                abspath(o.dir), T, Vm, nt, o.dt_fs, L * dt_ps, einf_src)
        print(io, "f_THz")
        for d in dirdata
            print(io, "\tRe_", d[1], "\tIm_", d[1], "\tLoss_", d[1])
        end
        for c in CNAMES
            print(io, "\tRe_", c, "\tIm_", c)
        end
        println(io)
        for k in eachindex(f)
            @printf(io, "%.5f", f[k])
            for d in dirdata
                @printf(io, "\t%.6e\t%.6e\t%.6e", real(d[2][k]), imag(d[2][k]), d[3][k])
            end
            for (a, b) in COMPS
                @printf(io, "\t%.6e\t%.6e", real(eps[k, a, b]), imag(eps[k, a, b]))
            end
            println(io)
        end
    end
    println("\nwrote ", tsv)

    html = joinpath(o.dir, o.out * ".html")
    meta = @sprintf("%s・%.2f ps・T = %.1f K・ラグ窓 %.2f ps・ε∞ %s", replace(abspath(o.dir), "\\" => "/"),
                    nt * dt_ps, T, L * dt_ps, einf_src)
    write_html(html, f, dirdata, eps0, einf, meta)
    println("wrote ", html)
end

jnum(x) = (x == 0 ? "0" : @sprintf("%.5g", x))
jarr(v) = "[" * join(jnum.(v), ",") * "]"

function write_html(path, f, dirdata, eps0, einf, meta)
    step = max(1, length(f) ÷ 3000)
    ii = 1:step:length(f)
    dirs = join(["{\"name\":\"$(d[1])\",\"re\":$(jarr(real.(d[2][ii]))),\"im\":$(jarr(imag.(d[2][ii]))),\"loss\":$(jarr(d[3][ii]))," *
                 "\"to\":$(jarr(d[4])),\"lo\":$(jarr(d[5])),\"e0\":$(jnum(e' * eps0 * e)),\"einf\":$(jnum(e' * einf * e))}"
                 for (d, (_, e)) in zip(dirdata, DIRS)], ",")
    data = "{\"f\":" * jarr(f[ii]) * ",\"dirs\":[" * dirs * "],\"meta\":\"" * meta * "\"}"
    write(path, replace(HTML_TEMPLATE, "__DATA__" => data))
end

const HTML_TEMPLATE = raw"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dielectric Function</title>
<style>
:root { --bg:#fbfbfa; --surface:#ffffff; --text:#1f1f1e; --muted:#6b6a66; --grid:#e3e2dd; --re:#2563eb; --im:#c2410c; --loss:#15803d; }
@media (prefers-color-scheme: dark) { :root { --bg:#1a1a19; --surface:#232322; --text:#ececea; --muted:#a3a29d; --grid:#3a3a38; --re:#60a5fa; --im:#fb923c; --loss:#4ade80; } }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 system-ui, -apple-system, "Hiragino Sans", sans-serif; }
main { max-width:1100px; margin:0 auto; padding:20px 16px 40px; }
h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 14px; font-size:12px; word-break:break-all; }
.controls { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin-bottom:10px; font-size:13px; }
select, input { font:inherit; }
.card { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:10px; margin-bottom:14px; }
canvas { display:block; width:100%; }
table { border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
td, th { padding:3px 10px; border-bottom:1px solid var(--grid); text-align:left; vertical-align:top; }
.hint { color:var(--muted); font-size:12px; margin:4px 0 0; }
</style></head><body><main>
<h1>誘電関数 ε(ω)</h1>
<p class="sub" id="sub"></p>
<div class="controls">
  <label>方向 <select id="dir"></select></label>
  <label>上限 <input id="fmax" type="number" min="1" step="1" style="width:5em"> THz</label>
  <label><input type="checkbox" id="cm"> cm⁻¹ 表示</label>
</div>
<div class="card"><canvas id="eps" height="376"></canvas><p class="hint">青 = Re ε，橙 = Im ε（TO で極大），破線 = ε∞</p></div>
<div class="card"><canvas id="loss" height="236"></canvas><p class="hint">損失関数 Im(−1/ε)（LO で極大）</p></div>
<div class="card"><table id="tab"></table></div>
<script>
const D = __DATA__;
document.getElementById("sub").textContent = D.meta;
const dirSel = document.getElementById("dir");
D.dirs.forEach((d, i) => dirSel.add(new Option(d.name, i)));
const fmaxIn = document.getElementById("fmax"); fmaxIn.value = Math.round(D.f[D.f.length - 1]);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const unit = () => document.getElementById("cm").checked ? 33.35641 : 1;
const ulab = () => document.getElementById("cm").checked ? "cm⁻¹" : "THz";
function setup(cv) {
  const r = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.height / (cv._r || 1);
  cv._r = r; cv.width = w * r; cv.height = h * r; cv.style.height = h + "px";
  const g = cv.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
function ticksFor(lo, hi, n) {
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const st = [1, 2, 5, 10].map(m => m * mag).find(s => (hi - lo) / s <= n);
  const out = []; for (let t = Math.ceil(lo / st) * st; t <= hi + 1e-9; t += st) out.push(+t.toPrecision(10)); return out;
}
function plot(id, series, hline) {
  const cv = document.getElementById(id), [g, W, H] = setup(cv);
  const M = { l: 56, r: 16, t: 10, b: 46 }, pw = W - M.l - M.r, ph = H - M.t - M.b;
  const fmax = Math.min(+fmaxIn.value || D.f[D.f.length - 1], D.f[D.f.length - 1]);
  const kmax = D.f.findIndex(v => v > fmax), K = kmax < 0 ? D.f.length : kmax;
  let lo = 0, hi = 0; series.forEach(s => { for (let k = 1; k < K; k++) { lo = Math.min(lo, s.y[k]); hi = Math.max(hi, s.y[k]); } });
  const pad = (hi - lo) * 0.05 || 1; lo -= lo < 0 ? pad : 0; hi += pad;
  const X = v => M.l + v / fmax * pw, Y = v => M.t + ph - (v - lo) / (hi - lo) * ph;
  g.fillStyle = css("--surface"); g.fillRect(0, 0, W, H);
  g.strokeStyle = css("--grid"); g.fillStyle = css("--muted"); g.font = "12px system-ui"; g.lineWidth = 1;
  const u = unit(); g.textAlign = "center";
  ticksFor(0, fmax * u, Math.max(3, Math.floor(pw / 60))).forEach(t => { const x = X(t / u); g.beginPath(); g.moveTo(x, M.t); g.lineTo(x, M.t + ph); g.stroke(); g.fillText(t, x, M.t + ph + 16); });
  g.textAlign = "right";
  ticksFor(lo, hi, Math.max(3, Math.floor(ph / 45))).forEach(t => { const y = Y(t); g.beginPath(); g.moveTo(M.l, y); g.lineTo(M.l + pw, y); g.stroke(); g.fillText(t, M.l - 6, y + 4); });
  g.save(); g.beginPath(); g.rect(M.l, M.t, pw, ph); g.clip();
  g.strokeStyle = css("--muted"); g.beginPath(); g.moveTo(M.l, Y(0)); g.lineTo(M.l + pw, Y(0)); g.stroke();
  if (hline !== undefined) { g.setLineDash([5, 4]); g.beginPath(); g.moveTo(M.l, Y(hline)); g.lineTo(M.l + pw, Y(hline)); g.stroke(); g.setLineDash([]); }
  series.forEach(s => { g.strokeStyle = css(s.c); g.lineWidth = 1.6; g.beginPath();
    for (let k = 0; k < K; k++) { const x = X(D.f[k]), y = Y(s.y[k]); k ? g.lineTo(x, y) : g.moveTo(x, y); } g.stroke(); });
  g.restore();
  g.fillStyle = css("--muted"); g.textAlign = "center"; g.fillText(`周波数 (${ulab()})`, M.l + pw / 2, H - 6);
}
function draw() {
  const d = D.dirs[+dirSel.value], u = unit(), fmt = v => (v * u).toFixed(u > 1 ? 0 : 2);
  plot("eps", [{ y: d.re, c: "--re" }, { y: d.im, c: "--im" }], d.einf);
  plot("loss", [{ y: d.loss, c: "--loss" }]);
  document.getElementById("tab").innerHTML =
    `<tr><th>方向</th><th>ε∞</th><th>ε(0)（揺らぎ公式）</th><th>TO (${ulab()})</th><th>LO (${ulab()})</th></tr>` +
    D.dirs.map(x => `<tr><td>${x.name}</td><td>${x.einf.toFixed(2)}</td><td>${x.e0.toFixed(1)}</td><td>${x.to.map(fmt).join(", ")}</td><td>${x.lo.map(fmt).join(", ")}</td></tr>`).join("");
}
["dir", "fmax", "cm"].forEach(id => document.getElementById(id).addEventListener("input", draw));
window.addEventListener("resize", draw);
draw();
</script></main></body></html>
"""

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
