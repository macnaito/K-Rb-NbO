# 0 K 調和フォノン — A サイトをランダムに Rb で置換した (K₁₋ₓRbₓ)NbO₃ スーパーセル (全原子の有限変位法)．
#
#   julia -t 4 --project=env_mac phonon_supercell.jl [--x 0.10] [--n 4] [--seeds 1,2,3] [--phases cubic,rhombo]
#         [--delta 0.01] [--out output_result/harmonic_sc_Rb0.10_n4] [--reuse cubic,rhombo]
#
# phonon_harmonic.jl は「すべての単位胞が等価」を使って単位胞 0 の 5 原子だけを動かすが，Rb をランダムに置くと
# 並進対称性が壊れるので，ここではスーパーセルの全原子 N を ±δ ずつ x,y,z に動かす (力の計算 6N 回)．
#
# 手順 (配置 seed・相ごと):
#   1. n×n×n の擬立方晶スーパーセルを作り，A サイト n³ 個のうち round(x·n³) 個を乱数 (seed) で Rb にする．
#   2. 参照構造
#        cubic : 原子は理想位置のまま (局所緩和しない = 平均構造としての立方晶)．格子定数だけ圧力 0 になるよう割線法で決める．
#                Rb のまわりには残留力が残る (log に max|F| を出す)．立方晶は鞍点なので原子を緩和すると強誘電相へ落ちる．
#        rhombo: KNbO₃ の菱面体晶 (output_result/harmonic_0K_Rb0.00/rhombo/cell.txt) から始め，原子 + セル全体を FIRE で緩和．
#   3. 全原子の有限変位 → 力の定数 Φ (3N×3N)．対称化と音響総和則．linear_response! で ε∞ と原子ごとの Z*．
#   4. スーパーセルの Γ 点で動的行列を対角化 (双極子の非解析項なし = TO)．
#      ・アンフォールディング: 各モードを擬立方晶の基本セルの q = (h,k,l)/n に射影した重み W_m(q) (Σ_q W = 1)．
#        n が偶数なら Γ, X, M, R が含まれる．
#      ・参加率: |e|² の K / Rb / Nb / O への配分．
#      ・静的誘電率: ε₀ = ε∞ + (4π/Ω) Σ_m Z̃_m Z̃_mᵀ / ω_m²   (Z̃_mα = Σ_jβ Z*_j,αβ e_m(jβ)/√M_j，安定なモードだけ)．
#
# 出力 (<out>/<phase>/seed<k>/):
#   structure.xyz      参照構造
#   fc.jls             力の定数・Z*・ε∞ など (Serialization．--reuse で再解析だけできる)
#   modes.tsv          モードごとの振動数・参加率・Γ/X/M/R の重み・ε₀ への寄与
#   summary.txt        要点 (各 q の低い分枝，ε₀ テンソル)
# <out>/summary.tsv    相 × seed の要約 (配置平均を取るため)
using FMD
using FMD: UNITS
using LinearAlgebra
using Printf
using Statistics
using Logging
using Random
using Serialization

const BOHR = UNITS[:Å]                       # 1 Bohr = 0.529 Å
const THZ = 1 / (2π * UNITS[:second] * 1e12) # ω (a.u.) → f (THz)
const GPA = 29421.02648                      # 1 Ha/Bohr³ = 29421 GPa
const BASIS_FRAC = [0.0 0.0 0.0; 0.5 0.5 0.5; 0.5 0.5 0.0; 0.5 0.0 0.5; 0.0 0.5 0.5]

function parse_cli(args)
    o = Dict{String,String}("x" => "0.10", "n" => "4", "seeds" => "1", "phases" => "cubic,rhombo", "delta" => "0.01",
                            "out" => "", "pot" => "./ACEP.jld2", "reuse" => "",
                            "ref" => "output_result/harmonic_0K_Rb0.00")
    i = 1
    while i <= length(args)
        k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        o[k] = args[i+1]; i += 2
    end
    x = parse(Float64, o["x"]); n = parse(Int, o["n"])
    isodd(n) && @warn "n が奇数だと X, M, R が q 格子に含まれない"
    out = isempty(o["out"]) ? @sprintf("output_result/harmonic_sc_Rb%.2f_n%d", x, n) : o["out"]
    (; x, n, seeds = parse.(Int, split(o["seeds"], ",")), phases = split(o["phases"], ","),
       delta = parse(Float64, o["delta"]), out, pot = o["pot"], reuse = filter(!isempty, split(o["reuse"], ",")),
       ref = o["ref"])
end

# ----------------------------------------------------------------------------- 構造
# 原子の並び: セル c = n1 + n·n2 + n²·n3 (0 始まり)，その中で κ = A, Nb, O1, O2, O3．id = 5c + κ．
cellindex(n) = [(n1, n2, n3) for n3 in 0:n-1 for n2 in 0:n-1 for n1 in 0:n-1]

function choose_rb(n, x, seed)
    nrb = round(Int, x * n^3)
    Set(randperm(MersenneTwister(seed), n^3)[1:nrb] .- 1)      # Rb にするセル番号 (0 始まり)
end

species_list(n, rbcells) = [κ == 1 ? (c in rbcells ? "Rb" : "K") : (κ == 2 ? "Nb" : "O") for c in 0:n^3-1 for κ in 1:5]

# 単位胞 latp (行 = 格子ベクトル, Å) と基底 frac から理想的な周期構造のデカルト座標 (Å, id 順)
function ideal_positions(latp, frac, n)
    reduce(vcat, [((frac[κ, :] .+ [c...])' * latp) for c in cellindex(n) for κ in 1:5])
end

function write_xyz(path, L, species, cart)
    open(path, "w") do io
        println(io, length(species))
        @printf(io, "Lattice=\"%s\" Properties=species:S:1:pos:R:3:id:I:1 pbc=\"T T T\"\n",
                join((@sprintf("%.10f", L[i, j]) for i in 1:3 for j in 1:3), " "))
        for i in eachindex(species)
            @printf(io, "%s %.10f %.10f %.10f %d\n", species[i], cart[i, :]..., i)
        end
    end
end

readatoms(path, pot) = (a = only(open(FMD.readxyz, path)); FMD.setelemid!(a, pot.elements); a)
lat_bohr(atoms) = Matrix{Float64}(Array(atoms.info[:lattice]))
byid(atoms, A) = (B = similar(A); B[Array(atoms.arrays[:id]), :] .= A; B)

function read_cell(path)
    ls = readlines(path)
    L = reduce(vcat, [parse.(Float64, split(ls[i]))' for i in 3:5])
    f = reduce(vcat, [parse.(Float64, split(ls[i])[2:4])' for i in 8:12])
    L, f
end

function base_params(pot, outdir)
    p = (; pot..., input = "", output_dir = outdir, backend = :cpu, pme_meshsize = 1.0,
         efield = zeros(3), skin = 0.2, cgmaxiter = 500)
    (; FMD.default_params(Val(:Relax), p)..., p...)
end

# 1 回だけ力を計算して (最大残留力 eV/Å, 圧力 GPa)
function single_point(xyz, pot, dir)
    atoms0 = readatoms(xyz, pot)
    p = (; base_params(pot, dir)..., input = xyz, cgtol = 1e-9)
    atoms, p, arrtyp, dom = FMD.Apps._setup_frame(atoms0, p, "phonon")
    fs, atoms = FMD.Apps.build_force_stack(atoms, p, arrtyp, dom)
    FMD.Apps.evaluate_forces!(atoms, fs, p)
    σ = FMD.Cores.stress(atoms, false)
    maximum(abs, Array(atoms.arrays[:forces])) * UNITS[:eV] / BOHR, -mean(σ[1:3]) * GPA
end

# 立方晶: 理想位置のまま，圧力 0 の格子定数を割線法で探す
function cubic_reference(o, pot, species, dir)
    a1 = read_cell(joinpath(o.ref, "cubic", "cell.txt"))[1][1, 1]
    xyz = joinpath(dir, "structure.xyz")
    P(a) = (L = a * Matrix(1.0I, 3, 3); write_xyz(xyz, o.n .* L, species, ideal_positions(L, BASIS_FRAC, o.n));
            silent(() -> single_point(xyz, pot, dir)))
    a0 = a1; f0, p0 = P(a0)
    a = a1 * (1 + max(0.004 * o.x, 0.001)); f, p = P(a)
    for it in 1:8
        @printf("    a = %.5f Å  P = %+.4f GPa  max|F| = %.3f eV/Å\n", a, p, f); flush(stdout)
        abs(p) < 0.005 && break
        anew = a - p * (a - a0) / (p - p0)
        a0, p0 = a, p; a = anew; f, p = P(a)
    end
    L = a * Matrix(1.0I, 3, 3)
    write_xyz(xyz, o.n .* L, species, ideal_positions(L, BASIS_FRAC, o.n))
    @printf("  [cubic] 格子定数 %.5f Å (KNbO₃ %.5f Å)，理想位置の残留力 max|F| = %.3f eV/Å\n", a, a1, f)
    xyz
end

silent(f) = with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do; f(); end

# 菱面体晶: KNbO₃ の R 相から始めて原子 + セルを緩和．
# Rb を入れると最初のセルに応力が残り，原子とセルを同時に動かす FIRE は格子が振動して止まる
# (uphill が続いて打ち切り)．そこで phonon_harmonic.jl の鞍点相と同じく
#   (a) セル固定で原子だけ緩和  (b) 残った応力からひずみ 6 成分を Broyden 法で見積もってセルを更新
# を応力が消えるまで繰り返す (乱れがあるので対称化はしない)．
const VOIGT_E = [diagm([1.0, 0, 0]), diagm([0.0, 1, 0]), diagm([0.0, 0, 1]),
                 [0.0 0 0; 0 0 1; 0 1 0], [0.0 0 1; 0 0 0; 1 0 0], [0.0 1 0; 1 0 0; 0 0 0]]

function rhombo_reference(o, pot, species, dir)
    latp, frac = read_cell(joinpath(o.ref, "rhombo", "cell.txt"))
    L = o.n .* latp; cart = ideal_positions(latp, frac, o.n)
    xyz0 = joinpath(dir, "initial.xyz"); xyz = joinpath(dir, "structure.xyz")
    rdir = joinpath(dir, "relax"); mkpath(rdir)
    # dσ/dε (GPa, 引張が正) の初期推定: C11 ~ 400, C12 ~ 100, 2·C44 ~ 160．以後 Broyden で更新
    J = [400.0 100 100 0 0 0; 100 400 100 0 0 0; 100 100 400 0 0 0;
         0 0 0 160 0 0; 0 0 0 0 160 0; 0 0 0 0 0 160]
    rprev = nothing; dx = nothing; conv = false; t = time(); nouter = 0
    for outer in 1:30
        nouter = outer
        okpos = false; σ = zeros(6)
        for inner in 1:10
            write_xyz(xyz0, L, species, cart)
            atoms = readatoms(xyz0, pot)
            p = (; base_params(pot, rdir)..., input = xyz0, cell_dof = :none,
                 ftol = 2e-5, cgtol = 1e-7, maxsteps = 1500, output_interval = 10^6)
            atoms, okpos = silent(() -> FMD.Apps.relax!(atoms, p))
            cart = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:pos])) * L)
            l = split(last(filter(!isempty, readlines(joinpath(rdir, "log.txt")))))
            σ = parse.(Float64, l[4:9])                    # Voigt (xx yy zz yz xz xy), GPa, 引張が正
            okpos && break
        end
        @printf("    セル更新 %2d: 原子 %s，応力 (GPa) %s\n", outer, okpos ? "収束" : "未収束",
                join((@sprintf("%+.4f", s) for s in σ), " ")); flush(stdout)
        if okpos && maximum(abs, σ) < 0.01
            conv = true; break
        end
        if rprev !== nothing                                # Broyden (good) 更新
            J .+= ((σ - rprev) - J * dx) * dx' ./ dot(dx, dx)
        end
        dx = -(J \ σ)
        s = maximum(abs, dx); s > 0.005 && (dx .*= 0.005 / s)   # 1 回のひずみは 0.5% まで
        rprev = σ
        ε = sum(dx[k] .* VOIGT_E[k] for k in 1:6)          # せん断は ε_yz = ε_zy = dx (J の 160 = 2·C44 に対応)
        L = L * (I + ε); cart = cart * (I + ε)               # 原子も一様に変形 (行ベクトル)
    end
    write_xyz(xyz, L, species, cart)
    a = norm.(eachrow(L)) ./ o.n
    @printf("  [rhombo] 緩和 %s (セル更新 %d 回, %.0f s)，平均の擬立方晶 a = %.4f %.4f %.4f Å\n",
            conv ? "収束" : "未収束 (!)", nouter, time() - t, a...)
    xyz
end

# ----------------------------------------------------------------------------- 力の定数 (全原子)
function force_constants(xyz, o, pot, dir)
    atoms0 = readatoms(xyz, pot)
    p = (; base_params(pot, dir)..., input = xyz, cgtol = 1e-9)
    atoms, p, arrtyp, dom = FMD.Apps._setup_frame(atoms0, p, "phonon")
    fs, atoms = FMD.Apps.build_force_stack(atoms, p, arrtyp, dom)
    N = length(atoms); L = lat_bohr(atoms); Linv = inv(L)
    ids0 = Array(atoms.arrays[:id])
    getF() = (Array(atoms.arrays[:id]) == ids0 || error("原子の並びが変わった"); byid(atoms, Array(atoms.arrays[:forces])))
    FMD.Apps.evaluate_forces!(atoms, fs, p)
    F0 = getF()
    @printf("  参照構造の残留力 max|F| = %.2e eV/Å\n", maximum(abs, F0) * UNITS[:eV] / BOHR); flush(stdout)
    sd0 = copy(atoms.arrays[:shelldisp]); pos0 = copy(atoms.arrays[:pos])
    masses = vec(byid(atoms, reshape(Array(atoms.arrays[:masses]), :, 1)))
    row = zeros(Int, N); row[ids0] .= 1:N                  # id → 配列の行
    δ = o.delta / BOHR
    Φ = zeros(3N, 3N)
    t = time(); next = 0.1
    for i in 1:N, α in 1:3
        Fpm = map((+1, -1)) do sgn
            atoms.arrays[:pos] .= pos0; atoms.arrays[:shelldisp] .= sd0
            dr = zeros(3); dr[α] = sgn * δ
            atoms.arrays[:pos][row[i], :] .+= vec(dr' * Linv)
            atoms = FMD.Apps.rebuild_lists!(fs, atoms, p, arrtyp, dom)
            FMD.Apps.evaluate_forces!(atoms, fs, p)
            vec(getF()')                                    # (j,β) → 3(j−1)+β
        end
        Φ[3(i-1)+α, :] .= -(Fpm[1] .- Fpm[2]) ./ (2δ)
        frac_done = (3(i - 1) + α) / 3N
        if frac_done >= next
            el = time() - t
            @printf("    有限変位 %3.0f%%  (%.0f s 経過，残り約 %.0f s)\n", 100frac_done, el, el / frac_done * (1 - frac_done)); flush(stdout)
            next += 0.1
        end
    end
    atoms.arrays[:pos] .= pos0
    R = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:pos])) * L)
    asr = maximum(abs, [sum(Φ[3(i-1)+α, β:3:end]) for i in 1:N, α in 1:3, β in 1:3])
    for _ in 1:3                                            # 対称化と音響総和則を交互に
        Φ .= (Φ .+ Φ') ./ 2
        for i in 1:N, α in 1:3, β in 1:3
            Φ[3(i-1)+α, 3(i-1)+β] -= sum(Φ[3(i-1)+α, β:3:end])
        end
    end
    Φ .= (Φ .+ Φ') ./ 2
    @printf("  有限変位 %d 回 (%.0f s)，音響総和則の破れ (補正前) max|ΣΦ| = %.2e Ha/Bohr²\n", 6N, time() - t, asr); flush(stdout)

    # ε∞ と原子ごとの Z*
    at = readatoms(xyz, pot)
    for k in (:becex, :becey, :becez); at.arrays[k] = zeros(N, 3); end
    at.info[:dielectric_tensor] = zeros(6)
    pe = (; p..., ewald_tolerance = 1e-6); pe = (; pe..., alpha = FMD.ewaldcoeff(pe), efield = zeros(3))
    ew = FMD.EwaldInfo(at.info[:lattice], pe)
    nl = FMD.neighborlist(at, pe.rc, pe.skin)
    FMD.linear_response!(at, nl, ew, pe; tol = 1e-7, maxiter = 200)
    e6 = at.info[:dielectric_tensor]
    einf = [e6[1] e6[6] e6[5]; e6[6] e6[2] e6[4]; e6[5] e6[4] e6[3]]
    Z = zeros(N, 3, 3)                                      # Z[j,α,β] = ∂P_α/∂u_jβ
    for (α, k) in enumerate((:becex, :becey, :becez))
        Z[:, α, :] .= byid(at, Array(at.arrays[k]))
    end
    for α in 1:3, β in 1:3; Z[:, α, β] .-= mean(Z[:, α, β]); end   # 電荷中性
    (; Φ, masses, R, L, Z, einf)
end

# ----------------------------------------------------------------------------- 解析
const STARS = ["G", "X", "M", "R"]
function qstar(h, k, l, n)
    c = count(==(n ÷ 2), (h, k, l)) * iseven(n)
    z = count(==(0), (h, k, l))
    z == 3 ? "G" : (z + c == 3 ? STARS[c+1] : "other")
end

function analyze(fc, species, n)
    N = length(species)
    m = fc.masses
    D = fc.Φ ./ sqrt.(kron(m, ones(3)) * kron(m, ones(3))')
    λ, E = eigen(Symmetric(D))
    f = @. sign(λ) * sqrt(abs(λ)) * THZ
    # 参加率
    groups = Dict(s => findall(==(s), species) for s in ("K", "Rb", "Nb", "O"))
    amp = reshape(sum(reshape(abs2.(E), 3, N, :), dims = 1), N, :)      # amp[j,m]
    part = Dict(s => vec(sum(amp[idx, :], dims = 1)) for (s, idx) in groups)
    # アンフォールディング: W_m(q) = (1/n³) Σ_κα |Σ_l e_m(lκα) e^{−2πi q·l}|²
    cells = cellindex(n)
    qs = [(h, k, l) for l in 0:n-1 for k in 0:n-1 for h in 0:n-1]
    W = Dict(s => zeros(3N) for s in vcat(STARS, "other"))
    for (h, k, l) in qs
        ph = [cis(-2π * (h * c[1] + k * c[2] + l * c[3]) / n) for c in cells]   # セルごと
        w = zeros(3N)
        for κ in 1:5, α in 1:3
            rows = [3(5(ci - 1) + κ - 1) + α for ci in eachindex(cells)]
            w .+= abs2.(transpose(ph) * E[rows, :])[:]
        end
        W[qstar(h, k, l, n)] .+= w ./ n^3
    end
    # 誘電率: Z̃_mα = Σ_jβ Z_j,αβ e_m(jβ)/√M_j
    Ω = abs(det(fc.L))
    Zt = zeros(3, 3N)
    for j in 1:N, α in 1:3, β in 1:3
        Zt[α, :] .+= fc.Z[j, α, β] .* E[3(j-1)+β, :] ./ sqrt(m[j])
    end
    acoustic = sortperm(abs.(λ))[1:3]
    deps = zeros(3, 3, 3N); stable = trues(3N)
    for k in 1:3N
        k in acoustic && continue
        if λ[k] <= 0; stable[k] = false; continue; end
        deps[:, :, k] .= 4π / Ω .* (Zt[:, k] * Zt[:, k]') ./ λ[k]
    end
    stable[acoustic] .= false
    nunstable = count(k -> λ[k] < 0 && !(k in acoustic), 1:3N)
    eps0 = fc.einf .+ dropdims(sum(deps, dims = 3), dims = 3)
    (; f, part, W, Zt, deps, eps0, nunstable, acoustic, Ω)
end

function report(dir, label, fc, an, species)
    N = length(species); nrb = count(==("Rb"), species); nA = count(s -> s in ("K", "Rb"), species)
    open(joinpath(dir, "modes.tsv"), "w") do io
        println(io, "# f in THz (negative = imaginary); p_* = share of |e|^2; W_* = unfolded weight on the q-star; ",
                "Z2 = |Z~|^2 (e^2/m_e); deps = trace(dε)/3")
        println(io, "mode\tf\tp_K\tp_Rb\tp_Nb\tp_O\tW_G\tW_X\tW_M\tW_R\tW_other\tZ2\tdeps")
        for k in eachindex(an.f)
            @printf(io, "%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4e\t%.4f\n", k, an.f[k],
                    an.part["K"][k], an.part["Rb"][k], an.part["Nb"][k], an.part["O"][k],
                    (an.W[s][k] for s in vcat(STARS, "other"))..., sum(abs2, an.Zt[:, k]), tr(an.deps[:, :, k]) / 3)
        end
    end
    lines = String[]
    push!(lines, @sprintf("# %s  N = %d 原子，Rb %d / A サイト %d (x = %.4f)", label, N, nrb, nA, nrb / nA))
    push!(lines, @sprintf("# 不安定モード (音響 3 本を除く) %d 本", an.nunstable))
    fair = nrb / N                                           # 一様に散らばったときの Rb の |e|² 配分
    for s in STARS
        idx = sortperm(an.f)
        idx = filter(k -> an.W[s][k] > 0.02 && !(k in an.acoustic), idx)
        push!(lines, "## $s 点: 重み > 0.02 の低い 8 モード  [f (THz), 重み W, p_Rb, p_Rb/(一様分布の値)]")
        for k in idx[1:min(8, end)]
            push!(lines, @sprintf("  %8.3f  W=%.3f  p_K=%.3f p_Rb=%.3f (×%.2f) p_Nb=%.3f p_O=%.3f", an.f[k], an.W[s][k],
                                  an.part["K"][k], an.part["Rb"][k], nrb > 0 ? an.part["Rb"][k] / fair : 0.0,
                                  an.part["Nb"][k], an.part["O"][k]))
        end
        # 重み付き平均 (最も低い 3 本分の重みまで)
        wsum = 0.0; fs = 0.0
        for k in idx; w = an.W[s][k]; take = min(w, 3.0 - wsum); fs += take * an.f[k]; wsum += take; wsum >= 3.0 - 1e-9 && break; end
        push!(lines, @sprintf("  最も低い 3 本分の重み付き平均 f = %.3f THz", fs / max(wsum, eps())))
    end
    push!(lines, "## ε∞ (xx yy zz yz xz xy)")
    e = fc.einf; push!(lines, @sprintf("  %.3f %.3f %.3f %.3f %.3f %.3f", e[1,1], e[2,2], e[3,3], e[2,3], e[1,3], e[1,2]))
    if an.nunstable == 0
        e = an.eps0
        push!(lines, "## ε₀ (xx yy zz yz xz xy)")
        push!(lines, @sprintf("  %.3f %.3f %.3f %.3f %.3f %.3f", e[1,1], e[2,2], e[3,3], e[2,3], e[1,3], e[1,2]))
        ev = eigen(Symmetric(e))
        push!(lines, @sprintf("  固有値 %.3f %.3f %.3f  (R 相では [111] 方向 = 分極に平行の成分を確認)", ev.values...))
        p111 = normalize([1.0, 1, 1]); push!(lines, @sprintf("  ε₀ の [111] 成分 %.3f，垂直成分の平均 %.3f", p111' * e * p111, (tr(e) - p111' * e * p111) / 2))
        top = sortperm([tr(an.deps[:, :, k]) for k in eachindex(an.f)], rev = true)[1:6]
        push!(lines, "  ε₀ への寄与が大きいモード [f, tr(dε)/3, p_Rb]")
        for k in top
            push!(lines, @sprintf("    %8.3f THz  %.3f  p_Rb=%.3f", an.f[k], tr(an.deps[:, :, k]) / 3, an.part["Rb"][k]))
        end
    else
        push!(lines, "## 不安定モードがあるので ε₀ は計算しない (安定なモードだけの寄与は modes.tsv の deps)")
    end
    write(joinpath(dir, "summary.txt"), join(lines, "\n") * "\n")
    println(join(lines, "\n")); flush(stdout)
end

# ----------------------------------------------------------------------------- main
function main(args)
    o = parse_cli(args)
    pot = FMD.loadpotential(o.pot)
    mkpath(o.out)
    rows = String[]
    for seed in o.seeds, ph in o.phases
        dir = joinpath(o.out, ph, "seed$seed"); mkpath(dir)
        rbcells = choose_rb(o.n, o.x, seed)
        species = species_list(o.n, rbcells)
        label = @sprintf("%s  x = %.2f  n = %d  seed %d", ph, o.x, o.n, seed)
        println("== ", label); flush(stdout)
        jls = joinpath(dir, "fc.jls")
        fc = if ph in o.reuse && isfile(jls)
            println("  ", jls, " を再利用"); deserialize(jls)
        else
            xyz = ph == "cubic" ? cubic_reference(o, pot, species, dir) :
                  ph == "rhombo" ? rhombo_reference(o, pot, species, dir) : error("phase $ph は未対応 (cubic, rhombo)")
            fc = force_constants(xyz, o, pot, dir)
            serialize(jls, fc); fc
        end
        an = analyze(fc, species, o.n)
        report(dir, label, fc, an, species)
        lowest(s) = (idx = filter(k -> an.W[s][k] > 0.1 && !(k in an.acoustic), sortperm(an.f)); isempty(idx) ? NaN : an.f[idx[1]])
        a = norm.(eachrow(fc.L)) .* BOHR ./ o.n
        e = an.eps0; p111 = normalize([1.0, 1, 1])
        push!(rows, join([ph, string(seed), @sprintf("%.4f", count(==("Rb"), species) / o.n^3),
                          @sprintf("%.5f", mean(a)), string(an.nunstable),
                          (@sprintf("%.4f", lowest(s)) for s in STARS)...,
                          an.nunstable == 0 ? @sprintf("%.3f\t%.3f", p111' * e * p111, (tr(e) - p111' * e * p111) / 2) : "NaN\tNaN"], "\t"))
    end
    open(joinpath(o.out, "summary.tsv"), "w") do io
        println(io, "# f_* = lowest mode with unfolded weight > 0.1 on that q-star (THz, negative = imaginary); eps0 only when no unstable mode")
        println(io, "phase\tseed\tx_actual\ta_pc\tn_unstable\tf_G\tf_X\tf_M\tf_R\teps0_111\teps0_perp")
        foreach(r -> println(io, r), rows)
    end
    println("wrote ", joinpath(o.out, "summary.tsv"))
end

main(ARGS)
