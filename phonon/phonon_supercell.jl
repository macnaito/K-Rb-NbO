# 0 K 調和フォノン — A サイトをランダムに Rb で置換した (K₁₋ₓRbₓ)NbO₃ スーパーセル (全原子の有限変位法) と，
# 擬立方晶の基本セルの q へアンフォールドした分散．
#
#   julia -t 8 --project=env_mac phonon/phonon_supercell.jl --ref output_result/harmonic_0K_Rb0.00_n10
#         [--x 0.01] [--n 6] [--seed 1] [--phases cubic,tetra,ortho,rhombo] [--delta 0.01]
#         [--paths G-X-Mxy-G-Y-Myz-G-R] [--dens 40] [--out output_result/harmonic_sc_Rb0.01_n6_seed1] [--reuse tetra,...]
#
# phonon_harmonic.jl は「すべての単位胞が等価」を使って単位胞 0 の 5 原子だけを動かすが，Rb を置くと並進対称性が
# 壊れるので，スーパーセルの全原子 N を ±δ ずつ x,y,z に動かす (力の計算 6N 回)．
#
# 手順 (相ごと):
#   1. 純 KNbO₃ のその相の単位胞 (--ref/<phase>/cell.txt．phonon_harmonic.jl の出力) を n×n×n に並べ，
#      A サイト n³ 個のうち round(x·n³) 個を乱数 (seed) で Rb にする．
#   2. 参照構造: 相の対称性を拘束した全緩和 (全原子 + セル)．
#        原子: 配置そのものの対称操作 g (1 個目の Rb のサイトのまわりの相の点群 S × Rb の集合を自分に移す並進) で
#              変位を平均し直しながら FIRE で緩和する．tetra・ortho は鞍点 (rhombo へ落ちる不安定モードを持つ) で，
#              cubic は強誘電相へ落ちるので，対称性を破る方向へは動かさない (純 KNbO₃ の phonon_harmonic.jl と同じ考え方)．
#        セル: 相の対称性が許すひずみ (cubic 等方，tetra a=b と c，ortho a と b=c と yz，rhombo a=b=c と角度) だけを，
#              残った応力から Broyden 法で更新する．応力が消えるまで (原子緩和 ↔ セル更新) を繰り返す．
#      対称性を保ったまま崩れる不安定モードは止められないので，Rb から遠い原子の変位 (局所的な歪みなら小さい) を出して確認する．
#   3. 全原子の有限変位 → 力の定数 Φ (3N×3N)．対称化と音響総和則．linear_response! で ε∞ と原子ごとの Z*．
#   4. 経路上の各 q で，スーパーセルの動的行列 D(K = q) を作って対角化し，各モードを基本セルの q に射影した重み
#        W_m(q) = (1/N_cell) Σ_κα |Σ_l e_m(lκα)|²   (Σ_m W_m(q) = 15，純結晶なら q の 15 本だけが W = 1)
#      を付ける (アンフォールディング)．長距離の双極子–双極子項は phonon_harmonic.jl と同じ Gonze 法を，原子ごとの
#      Z* とスーパーセルの逆格子で組む (q → 0 の LO–TO 分裂を含む)．
#
# 出力 (<out>/<phase>/):
#   initial.xyz, structure.xyz   緩和前 (純 KNbO₃ の位置に Rb を置いたもの) と参照構造 (extxyz, id 付き)
#   relax.log                    拘束つき緩和の履歴
#   fc.jls                       力の定数・Z*・ε∞ など (Serialization．--reuse でアンフォールドだけやり直せる)
#   unfolded_<path>.tsv          q ごとのモード (f THz, 重み W > 1e-3 のものだけ)
#   summary.txt                  Rb の位置，残留力・応力，高対称点の低い分枝
include(joinpath(@__DIR__, "phonon_harmonic.jl"))
using Random
using Serialization

function parse_cli_sc(args)
    o = Dict{String,String}("x" => "0.01", "n" => "6", "seed" => "1", "phases" => "cubic,tetra,ortho,rhombo",
                            "delta" => "0.01", "paths" => "G-X-Mxy-G-Y-Myz-G-R", "dens" => "40",
                            "out" => "", "pot" => joinpath(@__DIR__, "..", "data", "ACEP.jld2"), "ref" => "", "reuse" => "")
    i = 1
    while i <= length(args)
        k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        i < length(args) || error("option $(args[i]) needs a value")
        o[k] = args[i+1]; i += 2
    end
    x = parse(Float64, o["x"]); n = parse(Int, o["n"]); seed = parse(Int, o["seed"])
    r = (; x, n, seed, phases = split(o["phases"], ","),
         delta = parse(Float64, o["delta"]), paths = split(o["paths"], ","), dens = parse(Int, o["dens"]),
         out = isempty(o["out"]) ? @sprintf("output_result/harmonic_sc_Rb%.2f_n%d_seed%d", x, n, seed) : o["out"],
         pot = o["pot"], ref = o["ref"], reuse = filter(!isempty, split(o["reuse"], ",")))
    isempty(r.ref) && error("--ref <dir> is required (a phonon_harmonic.jl output with <phase>/cell.txt)")
    for ph in r.phases
        haskey(PHASES, ph) || error("unknown phase '$ph'")
        isfile(joinpath(r.ref, ph, "cell.txt")) || error("$(joinpath(r.ref, ph, "cell.txt")) not found")
    end
    for ph in r.reuse; ph in r.phases || error("--reuse: '$ph' is not in --phases"); end
    for p in r.paths; haskey(PATHFILE, p) || error("unknown path '$p' (one of $(join(PATHS, ", ")))"); end
    0 <= r.x <= 1 || error("--x must be in [0, 1]")
    r.n >= 1 || error("--n must be ≥ 1")
    r.delta > 0 && r.dens >= 1 || error("--delta > 0, --dens ≥ 1")
    r.x > 0 && round(Int, r.x * r.n^3) == 0 && error("--x $(r.x) gives no Rb in $(r.n)³ A sites")
    r
end

# ----------------------------------------------------------------------------- 構造
# 原子の並び (id 順): セル c = n1 + n·n2 + n²·n3 (0 始まり)，その中で κ = A, Nb, O1, O2, O3．id = 5c + κ
cellindex(n) = [(n1, n2, n3) for n3 in 0:n-1 for n2 in 0:n-1 for n1 in 0:n-1]
choose_rb(n, x, seed) = sort(randperm(MersenneTwister(seed), n^3)[1:round(Int, x * n^3)] .- 1)   # Rb のセル番号
species_list(n, rbcells) = [κ == 1 ? (c in rbcells ? "Rb" : "K") : BASIS_SPECIES[κ] for c in 0:n^3-1 for κ in 1:5]
ideal_positions(latp, frac, n) = reduce(vcat, [((frac[κ, :] .+ [c...])' * latp) for c in cellindex(n) for κ in 1:5])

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

byid(atoms, A) = (B = similar(A, size(A)); B[Array(atoms.arrays[:id]), :] .= A; B)   # 行を id 順に並べ替え

mic(L) = (Linv = inv(L); d -> (f = vec(d' * Linv); f .-= round.(f); vec(f' * L)))    # 最小像 (デカルト)

# 力の計算の準備 (FMD の内部 API．phonon_harmonic.jl と同じ使い方)．rebuild_lists! が atoms を作り直しうるので可変
mutable struct ForceSetup
    atoms; p; arrtyp; dom; fs
end
function setup_forces(xyz, pot, dir; cgtol)
    atoms0 = readatoms(xyz, pot)
    p = (; base_params(pot, dir)..., input = xyz, cgtol = cgtol)
    atoms, p, arrtyp, dom = FMD.Apps._setup_frame(atoms0, p, "phonon")
    fs, atoms = FMD.Apps.build_force_stack(atoms, p, arrtyp, dom)
    ForceSetup(atoms, p, arrtyp, dom, fs)
end

# FIRE (質量つき) で全原子を緩和する (セル固定)．pos は id 順の分率座標 (その位置から始める)．
# ops を与えると毎ステップ力を対称化する (対称な位置から始めれば，位置は厳密に対称なまま動く)．
# 戻り値: 最後に評価した構造の pos，max|F|，ステップ数，収束したか，応力 σ (GPa, Voigt, 引張が正)，エネルギー (eV)
function fire!(s::ForceSetup, pos; ftol = 2e-5, maxsteps = 150, logio = devnull, ops = nothing)
    N = length(s.atoms); L = lat_bohr(s.atoms); Linv = inv(L)
    m = vec(byid(s.atoms, reshape(Array(s.atoms.arrays[:masses]), :, 1)))
    pos = copy(pos); v = zeros(N, 3)
    fs1 = 1 / UNITS[:fs]                                                   # 1 fs (a.u.)．md.jl と同じ (UNITS[:fs] = fs / a.u.)
    dt, dtmax, α, npos = 1.0fs1, 4.0fs1, 0.1, 0
    dmax = 0.1                                                             # 1 ステップの最大変位 (Bohr)
    for step in 0:maxsteps
        s.atoms.arrays[:pos] .= pos[Array(s.atoms.arrays[:id]), :]
        s.atoms = FMD.Apps.rebuild_lists!(s.fs, s.atoms, s.p, s.arrtyp, s.dom)
        FMD.Apps.evaluate_forces!(s.atoms, s.fs, s.p)
        F = byid(s.atoms, Matrix{Float64}(Array(s.atoms.arrays[:forces])))
        ops === nothing || (F = symmetrize_vectors(F, ops))
        fmax = maximum(abs, F)
        E = Array(s.atoms.info[:potential_energy])[1] * UNITS[:eV]
        @printf(logio, "%5d  max|F| = %.3e eV/Å  E = %.6f eV  dt = %.2f fs\n", step, fmax * UNITS[:eV] / BOHR, E, dt / fs1)
        if fmax < ftol || step == maxsteps
            σ = FMD.Cores.stress(s.atoms, false) .* UNITS[:GPa]
            return (; pos, fmax, steps = step, conv = fmax < ftol, σ, E)
        end
        P = sum(F .* v)
        if P > 0
            v .= (1 - α) .* v .+ α .* norm(v) .* F ./ norm(F)
            npos += 1
            npos > 5 && (dt = min(1.1dt, dtmax); α *= 0.99)
        else
            v .= 0; dt /= 2; α = 0.1; npos = 0
        end
        v .+= dt .* F ./ m
        dr = dt .* v
        smax = maximum(norm.(eachrow(dr))); smax > dmax && (dr .*= dmax / smax; v .*= dmax / smax)
        pos .+= dr * Linv
    end
end

# 純相の点群 (擬立方晶の軸，A サイトを原点)．cubic: O_h，tetra: C4v (z 軸)，ortho: C2v (P∥[011]: x→−x と y↔z)，rhombo: C3v ([111])
const PERMS = ((1, 2, 3), (2, 3, 1), (3, 1, 2), (1, 3, 2), (3, 2, 1), (2, 1, 3))
function site_ops(ph)
    I3 = Matrix(1.0I, 3, 3)
    ph == "cubic"  && return [Diagonal([s1, s2, s3]) * I3[collect(p), :] for p in PERMS for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)]
    ph == "tetra"  && return vcat(vec([[s1 0 0; 0 s2 0; 0 0 1.0] for s1 in (1, -1), s2 in (1, -1)]),
                                  vec([[0 s1 0; s2 0 0; 0 0 1.0] for s1 in (1, -1), s2 in (1, -1)]))
    ph == "ortho"  && return [I3, [-1 0 0; 0 1 0; 0 0 1.0], [1 0 0; 0 0 1; 0 1 0.0], [-1 0 0; 0 0 1; 0 1 0.0]]
    ph == "rhombo" && return [I3[collect(p), :] for p in PERMS]
    error("unknown phase $ph")
end

# 相の対称性が許すセルのひずみの基底 (対称テンソル)
function strain_basis(ph)
    ph == "cubic"  && return [Matrix(1.0I, 3, 3)]
    ph == "tetra"  && return [diagm([1.0, 1, 0]), diagm([0.0, 0, 1])]
    ph == "ortho"  && return [diagm([1.0, 0, 0]), diagm([0.0, 1, 1]), [0.0 0 0; 0 0 1; 0 1 0]]
    ph == "rhombo" && return [Matrix(1.0I, 3, 3), [0.0 1 1; 1 0 1; 1 1 0]]
    error("unknown phase $ph")
end

# 配置の対称操作 g: x → o + S (x − o) + t (o = 1 個目の Rb，S ∈ 相の点群，t = Rb どうしの差ベクトル)．
# 構造 cart0 (純相に Rb を置いたもの) を自分自身に移すものだけを残す．戻り値 [(S, map)]，map[j] = g が原子 j を移す先．
function config_ops(ph, L, cart0, species; tol = 0.05)
    N = length(species); Linv = inv(L)
    rb = findall(==("Rb"), species); o = cart0[rb[1], :]
    F0 = cart0 * Linv
    code = [findfirst(==(sp), unique(species)) for sp in species]
    ops = Tuple{Matrix{Float64},Vector{Int}}[]
    for S in site_ops(ph), k in rb
        tf = F0[k, :] .- F0[rb[1], :]
        T = (o' .+ (cart0 .- o') * S') * Linv .+ tf'                      # 移した先 (分率)
        mp = zeros(Int, N); ok = true
        for j in 1:N
            for i in 1:N
                code[i] == code[j] || continue
                d1 = F0[i, 1] - T[j, 1]; d2 = F0[i, 2] - T[j, 2]; d3 = F0[i, 3] - T[j, 3]
                d1 -= round(d1); d2 -= round(d2); d3 -= round(d3)
                x = d1 * L[1, 1] + d2 * L[2, 1] + d3 * L[3, 1]
                y = d1 * L[1, 2] + d2 * L[2, 2] + d3 * L[3, 2]
                z = d1 * L[1, 3] + d2 * L[2, 3] + d3 * L[3, 3]
                if x * x + y * y + z * z < tol^2
                    mp[j] = i; break
                end
            end
            mp[j] == 0 && (ok = false; break)
        end
        ok && isperm(mp) && push!(ops, (Matrix{Float64}(S), mp))
    end
    isempty(ops) && error("config_ops: no symmetry operation found (the identity must map the structure onto itself)")
    ops
end

# 原子ごとのベクトル (変位・力) を対称操作で平均 (群の平均 = 対称な部分空間への射影): v_sym(g j) = (1/|G|) Σ_g S_g v(j)
function symmetrize_vectors(v, ops)
    acc = zeros(size(v))
    for (S, mp) in ops, j in axes(v, 1)
        acc[mp[j], :] .+= S * v[j, :]
    end
    acc ./ length(ops)
end

# 変位 u = (frac − frac0)·L を対称化した位置
function symmetrize_positions(frac, frac0, L, ops)
    d = frac .- frac0; d .-= round.(d)
    frac0 .+ symmetrize_vectors(d * L, ops) * inv(L)
end

# 純相の単位胞 (latp Å, frac) に相の点群を課す (A サイトが原点)．phonon_harmonic.jl は rhombo を対称化しないので，
# ここで全相を同じように揃える (すでに対称なら変わらない)
function symmetrize_cell(ph, latp, frac)
    Ps = site_ops(ph)
    L = sum(P * latp * P' for P in Ps) / length(Ps)
    d = (frac .- BASIS_FRAC) * latp; dn = zeros(5, 3)
    for P in Ps, k in 1:5
        o = mod.(P * BASIS_FRAC[k, :], 1.0)
        k2 = findfirst(i -> isapprox(o, BASIS_FRAC[i, :]), 1:5)
        k2 === nothing && error("symmetrize_cell: basis site $k is not mapped onto a basis site by the $ph point group")
        dn[k2, :] .+= P * d[k, :] ./ length(Ps)
    end
    L, BASIS_FRAC .+ dn * inv(L)
end

# 配置の対称性 (原子) と相の対称性 (セル) を拘束した全緩和．L0 (Å, 行 = 格子ベクトル)，cart0 (Å, id 順)
# σt: 目標の応力 (GPa, Voigt)．同じ n・PME で計算した純結晶の応力を与えると，セルの変化が Rb の効果だけになる
function constrained_relax(ph, L0, cart0, species, pot, dir; ftol = 2e-5, stol = 0.003, σt = zeros(6), logio = devnull)
    ops = config_ops(ph, L0, cart0, species)
    Eb = strain_basis(ph)
    proj(Sg) = [sum(Sg .* Ek) / sum(Ek .* Ek) for Ek in Eb]
    # dσ/dε (GPa, 引張が正) の初期推定: C11 = 400, C12 = 100, C44 = 80．以後 Broyden で更新
    Cσ(ε) = [i == j ? 300.0 * ε[i, i] + 100.0 * tr(ε) : 160.0 * ε[i, j] for i in 1:3, j in 1:3]
    J = reduce(hcat, [proj(Cσ(Ek)) for Ek in Eb])
    L = copy(L0); frac0 = cart0 * inv(L0); frac = copy(frac0)
    xyz = joinpath(dir, "relax_current.xyz")
    rprev = nothing; dx = nothing; nsteps = 0; E0 = NaN; res = nothing
    @printf(logio, "# %s: 配置の対称操作 %d 個，セルのひずみの自由度 %d，目標の応力 (GPa) %s\n", ph, length(ops), length(Eb),
            join((@sprintf("%+.4f", v) for v in σt), " "))
    for outer in 1:30
        write_xyz(xyz, L, species, frac * L)
        s = setup_forces(xyz, pot, dir; cgtol = 1e-7)
        frac = symmetrize_positions(frac, frac0, L, ops)
        res = fire!(s, frac; ftol, logio, ops, maxsteps = 3000)           # 力も毎ステップ対称化
        isnan(E0) && (E0 = res.E)
        frac = res.pos; nsteps += res.steps
        res.conv || error("[$ph] セル更新 $outer: 対称性を拘束した原子緩和が 3000 ステップで収束しなかった")
        σ = res.σ; dσ = σ .- σt
        r = proj([dσ[1] dσ[6] dσ[5]; dσ[6] dσ[2] dσ[4]; dσ[5] dσ[4] dσ[3]])
        @printf(logio, "# セル更新 %d: 応力 (GPa) %s，射影 %s，E = %.6f eV\n", outer, join((@sprintf("%+.4f", v) for v in σ), " "),
                join((@sprintf("%+.4f", v) for v in r), " "), res.E)
        maximum(abs, r) < stol && return (; L, frac, frac0, ops, nops = length(ops), outer, steps = nsteps, σ, dE = res.E - E0)
        rprev !== nothing && (J .+= ((r - rprev) - J * dx) * dx' ./ dot(dx, dx))   # Broyden (good) 更新
        dx = -(J \ r)
        smax = maximum(abs, dx); smax > 0.005 && (dx .*= 0.005 / smax)  # 1 回のひずみは 0.5% まで
        rprev = r
        L = L * (I + sum(dx[k] .* Eb[k] for k in eachindex(Eb)))         # 原子も一様に変形 (分率座標はそのまま)
    end
    error("[$ph] セル更新 30 回で応力が $stol GPa 未満にならなかった")
end

# 緩和の診断 (Å)．u = 緩和後 − (緩和前の分率座標を緩和後のセルに乗せた位置)
#   symviol: max_g,j |u(g j) − S_g u(j)| (拘束が効いていれば丸め誤差程度)
#   far:     Rb からの距離が遠い方 20% の原子の max|u| / max|u|．局所的な歪みなら小さく，相が崩れると 1 に近づく
function relax_diagnostics(L, frac0, frac1, species, ops)
    d = frac1 .- frac0; d .-= round.(d); u = d * L
    umax = maximum(norm.(eachrow(u)))
    symviol = maximum(norm(u[mp[j], :] .- S * u[j, :]) for (S, mp) in ops for j in axes(u, 1))
    mi = mic(L); cart = frac0 * L; rb = findall(==("Rb"), species)
    dist = [minimum(norm(mi(cart[j, :] .- cart[i, :])) for i in rb) for j in axes(cart, 1)]
    farset = dist .>= quantile(dist, 0.8)
    far = umax > 0 ? maximum(norm.(eachrow(u[farset, :]))) / umax : 0.0
    (; umax, symviol, far)
end

function reference_structure(ph, o, pot, species, dir)
    latp, frac = symmetrize_cell(ph, read_cell(joinpath(o.ref, ph, "cell.txt"))...)
    L = o.n .* latp; cart = ideal_positions(latp, frac, o.n)
    write_xyz(joinpath(dir, "initial.xyz"), L, species, cart)
    xyz = joinpath(dir, "structure.xyz")
    if !("Rb" in species)                                                 # 純結晶: 参照の単位胞がすでに緩和構造
        write_xyz(xyz, L, species, cart)
        return xyz, (; nops = 0, outer = 0, steps = 0, umax = 0.0, symviol = 0.0, far = 0.0, dE = 0.0,
                     abc0 = norm.(eachrow(latp)), abc = norm.(eachrow(latp)), σpure = fill(NaN, 6))
    end
    # 鞍点相 (cubic, tetra, ortho) は，配置が相の点群をすべて保つときだけ拘束で崩れを防げる
    ops = config_ops(ph, L, cart, species)
    nS = length(unique(first.(ops)))
    if ph != "rhombo" && nS < length(site_ops(ph))
        error("[$ph] この Rb 配置は相の点群 ($(length(site_ops(ph))) 個) のうち $nS 個しか保たないので，鞍点相の崩れを" *
              "対称性で防げない．相の点群を保つ配置 (例: Rb 2 個を半周期ずらす) を選ぶこと")
    end
    # 目標の応力: 同じ n・PME の純結晶 (PME の精度によるずれを差し引き，セルの変化を Rb の効果だけにする)
    xp = joinpath(dir, "pure.xyz"); write_xyz(xp, L, species_list(o.n, Int[]), cart)
    sp = setup_forces(xp, pot, dir; cgtol = 1e-7)
    silent(() -> FMD.Apps.evaluate_forces!(sp.atoms, sp.fs, sp.p))
    σpure = FMD.Cores.stress(sp.atoms, false) .* UNITS[:GPa]; rm(xp)
    t = time()
    r = open(joinpath(dir, "relax.log"), "w") do io
        silent(() -> constrained_relax(ph, L, cart, species, pot, dir; σt = σpure, logio = io))
    end
    rm(joinpath(dir, "relax_current.xyz"); force = true)
    write_xyz(xyz, r.L, species, r.frac * r.L)
    dg = relax_diagnostics(r.L, r.frac0, r.frac, species, r.ops)
    abc0 = norm.(eachrow(L)) ./ o.n; abc = norm.(eachrow(r.L)) ./ o.n
    @printf("  [%s] 拘束つき緩和: 対称操作 %d 個，セル更新 %d 回，FIRE %d ステップ (%.0f s)，ΔE = %.4f eV\n",
            ph, r.nops, r.outer, r.steps, time() - t, r.dE)
    @printf("  [%s] 擬立方晶 a,b,c %.5f %.5f %.5f → %.5f %.5f %.5f Å，応力 (GPa) %s (目標 = 純結晶 %s)\n", ph, abc0..., abc...,
            join((@sprintf("%+.4f", v) for v in r.σ), " "), join((@sprintf("%+.4f", v) for v in σpure), " "))
    @printf("  [%s] 変位の最大 %.4f Å，Rb から遠い 20%% の原子での比 %.3f，対称性の破れ %.1e Å\n", ph, dg.umax, dg.far, dg.symviol)
    dg.far > 0.5 && error("[$ph] Rb から遠い原子まで Rb のそばと同じくらい動いた (比 $(round(dg.far; digits = 3)))．対称性を保ったまま相が崩れた")
    dg.far > 0.3 && @warn "[$ph] Rb から遠い原子もかなり動いた (比 $(round(dg.far; digits = 3)))"
    xyz, (; nops = r.nops, outer = r.outer, steps = r.steps, dg..., dE = r.dE, abc0, abc, σpure)
end

silent(f) = with_logger(Logging.ConsoleLogger(stderr, Logging.Warn)) do; f(); end

# ----------------------------------------------------------------------------- 力の定数 (全原子)
function sc_force_constants(xyz, o, pot, dir)
    s = setup_forces(xyz, pot, dir; cgtol = 1e-9)
    atoms = s.atoms
    N = length(atoms); L = lat_bohr(atoms); Linv = inv(L)
    getF() = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:forces])))
    FMD.Apps.evaluate_forces!(atoms, s.fs, s.p)
    F0 = getF()
    σ = FMD.Cores.stress(atoms, false) .* UNITS[:GPa]       # 引張が正 (relax の log と同じ)
    @printf("  参照構造の残留力 max|F| = %.2e eV/Å，応力 (GPa) %s\n", maximum(abs, F0) * UNITS[:eV] / BOHR,
            join((@sprintf("%+.4f", v) for v in σ), " ")); flush(stdout)
    pos0 = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:pos])))
    sd0 = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:shelldisp])))
    restore!() = (ids = Array(atoms.arrays[:id]); atoms.arrays[:pos] .= pos0[ids, :]; atoms.arrays[:shelldisp] .= sd0[ids, :])
    masses = vec(byid(atoms, reshape(Array(atoms.arrays[:masses]), :, 1)))
    δ = o.delta / BOHR
    Φ = zeros(3N, 3N)                                   # Φ[3(i−1)+α, 3(j−1)+β] = ∂²E/∂u_iα∂u_jβ (Ha/Bohr²)
    t = time(); next = 0.05
    for i in 1:N, α in 1:3
        Fpm = map((+1, -1)) do sgn
            restore!()
            dr = zeros(3); dr[α] = sgn * δ
            row = findfirst(==(i), Array(atoms.arrays[:id]))
            atoms.arrays[:pos][row, :] .+= vec(dr' * Linv)
            atoms = FMD.Apps.rebuild_lists!(s.fs, atoms, s.p, s.arrtyp, s.dom)
            FMD.Apps.evaluate_forces!(atoms, s.fs, s.p)
            vec(getF()')                                # (j,β) → 3(j−1)+β
        end
        Φ[3(i-1)+α, :] .= -(Fpm[1] .- Fpm[2]) ./ (2δ)
        done = (3(i - 1) + α) / 3N
        if done >= next
            el = time() - t
            @printf("    有限変位 %3.0f%%  (%.0f s 経過，残り約 %.0f s)\n", 100done, el, el / done * (1 - done)); flush(stdout)
            next += 0.05
        end
    end
    restore!()
    R = pos0 * L                                        # 参照位置 (Bohr, id 順)
    asr = maximum(abs, [sum(Φ[3(i-1)+α, β:3:end]) for i in 1:N, α in 1:3, β in 1:3])
    for _ in 1:3                                        # 対称化と音響総和則を交互に
        Φ .= (Φ .+ Φ') ./ 2
        for i in 1:N, α in 1:3, β in 1:3
            Φ[3(i-1)+α, 3(i-1)+β] -= sum(Φ[3(i-1)+α, β:3:end])
        end
    end
    Φ .= (Φ .+ Φ') ./ 2
    asr1 = maximum(abs, [sum(Φ[3(i-1)+α, β:3:end]) for i in 1:N, α in 1:3, β in 1:3])
    @printf("  有限変位 %d 回 (%.0f s)，音響総和則の破れ max|ΣΦ| 補正前 %.2e → 補正後 %.2e Ha/Bohr²\n", 6N, time() - t, asr, asr1); flush(stdout)

    # ε∞ と原子ごとの Z*
    at = readatoms(xyz, pot)
    for k in (:becex, :becey, :becez); at.arrays[k] = zeros(N, 3); end
    at.info[:dielectric_tensor] = zeros(6)
    pe = (; s.p..., ewald_tolerance = 1e-6); pe = (; pe..., alpha = FMD.ewaldcoeff(pe), efield = zeros(3))
    ew = FMD.EwaldInfo(at.info[:lattice], pe)
    nl = FMD.neighborlist(at, pe.rc, pe.skin)
    FMD.linear_response!(at, nl, ew, pe; tol = 1e-7, maxiter = 200)
    e6 = at.info[:dielectric_tensor]
    einf = [e6[1] e6[6] e6[5]; e6[6] e6[2] e6[4]; e6[5] e6[4] e6[3]]
    Z = zeros(N, 3, 3)                                  # Z[j,α,β] = ∂P_α/∂u_jβ
    for (α, k) in enumerate((:becex, :becey, :becez))
        Z[:, α, :] .= byid(at, Matrix{Float64}(Array(at.arrays[k])))
    end
    for α in 1:3, β in 1:3; Z[:, α, β] .-= mean(Z[:, α, β]); end   # 総和則 (電荷中性)
    (; Φ, masses, R, L, Z, einf, n = o.n, F0max = maximum(abs, F0) * UNITS[:eV] / BOHR, stress = σ)
end

# ----------------------------------------------------------------------------- アンフォールド分散
# 各原子対の最小像 (同距離の像は等分)．d0 = 折り返した差ベクトル，shifts = 同距離の像の格子ずれ (最大 8)
function sc_images(R, L)
    N = size(R, 1); Linv = inv(L)
    T = [vec([a, b, c]' * L) for a in -1:1 for b in -1:1 for c in -1:1]
    d0 = zeros(3, N, N); nimg = zeros(Int8, N, N); sh = zeros(Int8, 8, N, N)
    Threads.@threads for j in 1:N
        for i in 1:N
            local s = vec((R[j, :] .- R[i, :])' * Linv); s .-= round.(s); local d = vec(s' * L)
            local ln = [norm(d .+ t) for t in T]
            local mn = minimum(ln)
            local sel = findall(<=(mn + 1e-3), ln)
            length(sel) <= 8 || error("too many equidistant images")
            d0[:, i, j] .= d; nimg[i, j] = length(sel); sh[1:length(sel), i, j] .= sel
        end
    end
    (; d0, nimg, sh, T)
end

# Gonze–Lee の双極子–双極子項 (phonon_harmonic.jl の cdd を原子ごとの Z* とスーパーセルの逆格子に一般化)
#   C(K)_{iα,jβ} = (4π/Ω) Σ_{G, K+G≠0} (Q·Z_i)_α (Q·Z_j)_β / (Q·ε∞·Q) · exp(−Q·ε∞·Q/4Λ²) · e^{−iG·(R_j − R_i)},  Q = K + G
# K + G = 0 になる G があれば (K がスーパーセルの逆格子点)，その項は qdir 方向の極限 (非解析項) で置き換える．
# C = Σ_G a a†，a_j = √f (Q·Z_j) e^{iG·R_j} として G を分割して足す (メモリ節約)．
function sc_dd_setup(fc; Λ = 0.3)
    Ω = abs(det(fc.L)); B = 2π .* inv(fc.L)             # 列 = スーパーセルの逆格子ベクトル
    Kmax = 2Λ * sqrt(46 / minimum(eigvals(Symmetric(fc.einf))))
    (; Ω, B, Λ, Kmax)
end

function sc_cdd(fc, dd, K; qdir = nothing, gmax_extra = 0.0)
    N = size(fc.R, 1)
    rmax = dd.Kmax * 1.05 + norm(K)
    nmax = [ceil(Int, rmax / (2π) * norm(fc.L[i, :])) for i in 1:3]  # |G·a_i| ≤ rmax |a_i|
    Gs = Vector{Vector{Float64}}()
    for a in -nmax[1]:nmax[1], b in -nmax[2]:nmax[2], c in -nmax[3]:nmax[3]
        G = dd.B * [a, b, c]; Q = K .+ G
        nq = norm(Q)
        (nq <= dd.Kmax * 1.05 && nq > 1e-10) && push!(Gs, G)
    end
    C = zeros(ComplexF64, 3N, 3N)
    chunk = 512
    A = zeros(ComplexF64, 3N, chunk)
    for g0 in 1:chunk:length(Gs)
        gs = Gs[g0:min(end, g0 + chunk - 1)]
        Av = view(A, :, 1:length(gs))
        Threads.@threads for c in eachindex(gs)
            local G = gs[c]                                # local: スレッドごと (関数の変数と共有しない)
            local Q = K .+ G
            local qeq = dot(Q, fc.einf * Q)
            local w = sqrt(4π / dd.Ω * exp(-qeq / (4dd.Λ^2)) / qeq)
            for j in 1:N
                local ph = w * cis(dot(G, fc.R[j, :]))
                for β in 1:3
                    Av[3(j-1)+β, c] = ph * (Q[1] * fc.Z[j, 1, β] + Q[2] * fc.Z[j, 2, β] + Q[3] * fc.Z[j, 3, β])
                end
            end
        end
        BLAS.gemm!('N', 'C', 1.0 + 0im, Av, Av, 1.0 + 0im, C)
    end
    # K + G = 0 の項 (K がスーパーセルの逆格子点のとき): qdir 方向の極限
    nG = round.(inv(dd.B) * (-K))
    if norm(dd.B * nG .+ K) < 1e-8 && qdir !== nothing && norm(qdir) > 0
        G0 = dd.B * nG; qh = normalize(qdir)
        a0 = zeros(ComplexF64, 3N)
        for j in 1:N, β in 1:3
            a0[3(j-1)+β] = cis(dot(G0, fc.R[j, :])) * dot(qh, fc.Z[j, :, β])
        end
        C .+= (4π / dd.Ω / dot(qh, fc.einf * qh)) .* (a0 * a0')
    end
    C
end

# Φ_SR = Φ − Φ_dd．スーパーセルの力の定数に整合する K は 0 だけなので Φ_dd = C(K = 0) (K + G = 0 の項を除く)
function sc_gonze_split(fc; Λ = 0.3)
    dd = sc_dd_setup(fc; Λ)
    C0 = sc_cdd(fc, dd, zeros(3))
    maximum(abs, imag(C0)) < 1e-8 * maximum(abs, C0) || error("C(0) is not real")
    (; fc..., Φ = fc.Φ .- real(C0), dd)
end

# q (デカルト, Bohr⁻¹) でのスーパーセルの動的行列 → (振動数 THz, 重み W)
function sc_modes(fcd, img, q; qdir = nothing, mode = "gonze")
    N = size(fcd.R, 1); m = fcd.masses
    ph = zeros(ComplexF64, N, N)
    tq = [cis(dot(q, t)) for t in img.T]
    Threads.@threads for j in 1:N
        for i in 1:N
            local k = img.nimg[i, j]
            local s = sum(tq[img.sh[u, i, j]] for u in 1:k)
            ph[i, j] = cis(q[1] * img.d0[1, i, j] + q[2] * img.d0[2, i, j] + q[3] * img.d0[3, i, j]) * s / k
        end
    end
    D = mode == "gonze" ? sc_cdd(fcd, fcd.dd, q; qdir = qdir) : zeros(ComplexF64, 3N, 3N)
    Threads.@threads for j in 1:N
        for i in 1:N, α in 1:3, β in 1:3
            D[3(i-1)+α, 3(j-1)+β] += fcd.Φ[3(i-1)+α, 3(j-1)+β] * ph[i, j]
        end
    end
    sm = sqrt.(kron(m, ones(3)))
    D ./= sm * sm'
    λ, E = eigen(Hermitian((D + D') / 2))
    f = @. sign(λ) * sqrt(abs(λ)) * THZ
    # W_m(q) = (1/N_cell) Σ_κα |Σ_l e_m(lκα)|²   (id = 5c + κ)．位置ゲージの D(K = q) の固有ベクトルを，実際の
    # (緩和した) 位置での平面波 e^{iq·R_lκ} に射影した重み．緩和構造では q → q + G (基本セルの逆格子) で厳密には
    # 周期的でない (理想位置なら周期的)．経路は第 1 ブリルアンゾーン内なので，この定義で描く．
    nc = N ÷ 5
    W = zeros(3N)
    for κ in 1:5, α in 1:3
        rows = [3(5c + κ - 1) + α for c in 0:nc-1]
        W .+= vec(abs2.(sum(E[rows, :], dims = 1)))
    end
    f, W ./ nc
end

function unfold_path(fcd, img, path, dens, latp_bohr; mode = "gonze")
    pts, ticks = pathpoints(path; dens = dens)
    Linvp = inv(latp_bohr)
    out = Vector{Tuple{Float64,Vector{Float64},Vector{Float64},Vector{Float64}}}(undef, length(pts))
    t = time()
    for (k, (x, h, dirh, _)) in enumerate(pts)
        q = 2π .* (Linvp * h)
        qd = 2π .* (Linvp * dirh)                         # 非解析項の向き = 区間の向き
        f, W = sc_modes(fcd, img, q; qdir = qd, mode = mode)
        out[k] = (x, h, f, W)
        k == 1 && (@printf("    1 点目 %.0f s → 全 %d 点で約 %.0f s\n", time() - t, length(pts), (time() - t) * length(pts)); flush(stdout))
    end
    out, ticks
end

# ----------------------------------------------------------------------------- main
function main_sc(args)
    o = parse_cli_sc(args)
    pot = FMD.loadpotential(o.pot)
    mkpath(o.out)
    rbcells = choose_rb(o.n, o.x, o.seed)
    species = species_list(o.n, rbcells)
    nrb = length(rbcells)
    @printf("%d×%d×%d，Rb %d / A サイト %d (x = %.4f)，seed %d，Rb のセル (n1,n2,n3): %s\n", o.n, o.n, o.n, nrb, o.n^3,
            nrb / o.n^3, o.seed, join((string(cellindex(o.n)[c+1]) for c in rbcells), " ")); flush(stdout)
    for ph in o.phases
        dir = joinpath(o.out, ph); mkpath(dir)
        println("== ", ph, " (", PHASES[ph].name, ")"); flush(stdout)
        jls = joinpath(dir, "fc.jls")
        meta = (; n = o.n, x = o.x, seed = o.seed, rbcells, ref = abspath(o.ref), delta = o.delta, pot = abspath(o.pot),
                cell = read(joinpath(o.ref, ph, "cell.txt"), String))                    # 参照の単位胞そのもの (再計算されたら検出)
        fc = if ph in o.reuse && isfile(jls)
            println("  ", jls, " を再利用")
            fc = deserialize(jls)
            haskey(fc, :meta) || error("$jls has no metadata (made by an older version); recompute without --reuse")
            for k in (:n, :x, :seed, :rbcells, :ref, :delta, :pot, :cell)
                getfield(fc.meta, k) == getfield(meta, k) || error("--reuse: $jls was made with a different $k" * (k == :cell ? " (cell.txt changed)" : " ($(getfield(fc.meta, k)) ≠ $(getfield(meta, k)))"))
            end
            fc
        else
            xyz, rel = reference_structure(ph, o, pot, species, dir)
            fc = (; sc_force_constants(xyz, o, pot, dir)..., meta = (; meta..., rel...))
            serialize(jls, fc); fc
        end
        rel = fc.meta
        img = sc_images(fc.R, fc.L)
        fcd = sc_gonze_split(fc)
        latp_bohr = fc.L ./ o.n
        lines = String[]
        push!(lines, @sprintf("# %s  %d×%d×%d，Rb %d / %d (x = %.4f)，seed %d", PHASES[ph].name, o.n, o.n, o.n,
                              nrb, o.n^3, nrb / o.n^3, o.seed))
        push!(lines, "# Rb のセル (n1,n2,n3): " * join((string(cellindex(o.n)[c+1]) for c in rbcells), " "))
        push!(lines, @sprintf("# 拘束つき緩和: 対称操作 %d 個，セル更新 %d 回，FIRE %d ステップ，ΔE = %.4f eV；擬立方晶 a,b,c %.5f %.5f %.5f → %.5f %.5f %.5f Å",
                              rel.nops, rel.outer, rel.steps, rel.dE, rel.abc0..., rel.abc...))
        push!(lines, @sprintf("# 変位の最大 %.4f Å，Rb から遠い 20%% の原子での比 %.3f，対称性の破れ %.1e Å",
                              rel.umax, rel.far, rel.symviol))
        push!(lines, @sprintf("# 参照構造の残留力 max|F| = %.2e eV/Å ，応力 (GPa, xx yy zz yz xz xy) %s",
                              fc.F0max, join((@sprintf("%+.4f", v) for v in fc.stress), " ")))
        for path in o.paths
            println("  アンフォールド ", path); flush(stdout)
            res, ticks = unfold_path(fcd, img, path, o.dens, latp_bohr)
            open(joinpath(dir, "unfolded_$(PATHFILE[path]).tsv"), "w") do io
                println(io, "# unfolded 0 K harmonic phonons along $path; q = (h,k,l) in 2π/a (pseudocubic); f in THz (negative = imaginary); W = weight on q (sum over modes = 15); only W > 1e-3")
                println(io, "iq\tx\th\tk\tl\tf\tW")
                for (k, (x, h, f, W)) in enumerate(res), mm in eachindex(f)
                    W[mm] > 1e-3 && @printf(io, "%d\t%.6f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n", k, x, h..., f[mm], W[mm])
                end
            end
            # 高対称点: 重み > 0.3 の最も低いモード
            for (tx, lab) in ticks
                k = findfirst(r -> abs(r[1] - tx) < 1e-9, res)
                x, h, f, W = res[k]
                idx = filter(mm -> W[mm] > 0.3, sortperm(f))
                push!(lines, @sprintf("%s %-4s (%s): 重み > 0.3 の低い 4 モード %s", PATHFILE[path], lab == "G" ? "Γ" : lab,
                                      join((@sprintf("%.3g", v) for v in h), ","),
                                      join((@sprintf("%.2f(W=%.2f)", f[mm], W[mm]) for mm in idx[1:min(4, end)]), " ")))
            end
        end
        e = fc.einf
        push!(lines, @sprintf("ε∞ (xx yy zz yz xz xy) %.3f %.3f %.3f %.3f %.3f %.3f", e[1,1], e[2,2], e[3,3], e[2,3], e[1,3], e[1,2]))
        write(joinpath(dir, "summary.txt"), join(lines, "\n") * "\n")
        println(join(lines, "\n")); flush(stdout)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_sc(ARGS)   # include しただけでは走らない (テスト用)
