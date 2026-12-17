# 0 K 調和近似のフォノン分散 (有限変位法)．KNbO₃ (5 原子の擬立方晶単位胞) の 4 相．
#
#   (Mac では --project=env_mac．env_mac は ../FMD.jl を使い，MPI を同梱の MPICH_jll にした Mac 用環境)
#   julia -t 4 --project=<FMD の入った環境> phonon/phonon_harmonic.jl [--phases cubic,tetra,ortho,rhombo] [--n 6]
#         [--delta 0.01] [--out output_result/harmonic_0K_Rb0.00]
#         [--xrb 0.10]   ← 仮想結晶 (質量だけ Rb を混ぜる．力の定数・構造は KNbO₃ のまま．Rb 置換の「質量の効果」の切り分け用)
#         [--relax-only true]   ← 4 相の初期構造と 0 K 緩和構造だけ作って終わる (力の定数・分散は計算しない)
#
# 構造だけ欲しいとき:
#   julia --project=<FMD の入った環境> phonon/phonon_harmonic.jl --relax-only true --out output_result/harmonic_0K_Rb0.00_n6/structures_n2   (n6 の結果フォルダの中に置く)
#
# 手順 (相ごと):
#   1. n×n×n スーパーセルを作り，分極方向へ少しずらした初期構造から FIRE で 0 K 緩和 (原子 + セル, 応力 0)．
#        cubic: 変位なし・等方セル / tetra: P∥z・軸長のみ / ortho: P∥[011]・セル全体 / rhombo: P∥[111]・セル全体
#   2. 緩和後の構造を単位胞 (5 原子) に平均してから，完全な周期構造のスーパーセルを作り直す．
#   3. 単位胞 0 の 5 原子を ±δ ずつ x,y,z に動かし (30 回)，全原子の力から力の定数 Φ を作る (シェルは毎回緩和 = 断熱)．
#   4. linear_response! で ε∞ とボルン有効電荷 Z* を求め，Gonze 法 (双極子–双極子項を逆空間で解析的に扱う) で
#      長距離の 1/r³ の尾と Γ 近傍の LO–TO 分裂を入れる (--nac gonze|wang|false; wang だと Γ 近くに偽の虚数が出る)．
#   5. q の経路に沿って動的行列を対角化．負の ω² は虚数振動数として負で表す (不安定モード)．
#
# リポジトリ直下で実行する想定 (--out の既定 output_result/... は実行したフォルダからの相対パス)．
# 出力 (<out>/):
#   <phase>/initial_cell.xyz  初期構造の単位胞 (5 原子, extxyz)．立方晶 a0 で，Nb を分極方向へ +0.06 Å，O を −0.03 Å
#   <phase>/relaxed_cell.xyz  0 K 緩和後の単位胞 (5 原子, extxyz)．energy は 1 式量あたり (eV)
#   <phase>/relax/        緩和の log.txt と relaxed.xyz (n×n×n スーパーセル)
#   <phase>/cell.txt      緩和後の単位胞 (Å) と ε∞, Z* (--relax-only では単位胞まで．--reuse で読める)
#   harmonic_<path>.tsv   全相の分散 (THz)
#   harmonic.html         分散図 (相・経路・単位の切り替え)
#
# q は擬立方晶の単位胞の逆格子で表した (h,k,l) (2π/a 単位)．
using FMD
using FMD: UNITS
using LinearAlgebra
using Printf
using Statistics
using Logging

const BOHR = UNITS[:Å]                       # 1 Bohr = 0.529 Å
const THZ = 1 / (2π * UNITS[:second] * 1e12) # ω (a.u.) → f (THz)

# ----------------------------------------------------------------------------- CLI
function parse_cli(args)
    o = Dict{String,String}("phases" => "cubic,tetra,ortho,rhombo", "n" => "6", "delta" => "0.01",
                            "out" => "output_result/harmonic_0K_Rb0.00", "pot" => joinpath(@__DIR__, "..", "data", "ACEP.jld2"),
                            "a0" => "4.0", "reuse" => "", "nac" => "gonze", "xrb" => "0", "relax-only" => "false")
    i = 1
    while i <= length(args)
        k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        i < length(args) || error("option $(args[i]) needs a value")
        o[k] = args[i+1]; i += 2
    end
    r = (; phases = split(o["phases"], ","), n = parse(Int, o["n"]), delta = parse(Float64, o["delta"]),
         out = o["out"], pot = o["pot"], a0 = parse(Float64, o["a0"]), reuse = split(o["reuse"], ","), nac = o["nac"],
         xrb = parse(Float64, o["xrb"]), relax_only = parse(Bool, o["relax-only"]))
    for ph in r.phases; haskey(PHASES, ph) || error("unknown phase '$ph' (cubic, tetra, ortho, rhombo)"); end
    for ph in r.reuse; isempty(ph) || haskey(PHASES, ph) || error("--reuse: unknown phase '$ph'"); end
    r.nac in ("gonze", "wang", "false") || error("--nac must be gonze, wang or false (got '$(r.nac)')")
    r.n >= 2 || error("--n must be ≥ 2 (got $(r.n))")
    r.delta > 0 || error("--delta must be > 0 (got $(r.delta))")
    0 <= r.xrb <= 1 || error("--xrb must be in [0, 1] (got $(r.xrb))")
    r
end

# ----------------------------------------------------------------------------- 構造
const BASIS_SPECIES = ["K", "Nb", "O", "O", "O"]
const BASIS_FRAC = [0.0 0.0 0.0; 0.5 0.5 0.5; 0.5 0.5 0.0; 0.5 0.0 0.5; 0.0 0.5 0.5]
const PHASES = Dict(
    "cubic"  => (; pdir = [0.0, 0.0, 0.0], cell_dof = :iso,  name = "cubic Pm-3m"),
    "tetra"  => (; pdir = [0.0, 0.0, 1.0], cell_dof = :diag, name = "tetra P4mm (P∥z)"),
    "ortho"  => (; pdir = normalize([0.0, 1.0, 1.0]), cell_dof = :full, name = "ortho Amm2 (P∥[011])"),
    "rhombo" => (; pdir = normalize([1.0, 1.0, 1.0]), cell_dof = :full, name = "rhombo R3m (P∥[111])"),
)

# 単位胞 (行 = 格子ベクトル, Å) と基底の分率座標から n×n×n スーパーセルの xyz を書く．
# 原子の id = 5·(セル番号) + κ (1 始まり)，セル番号 = n1 + n·n2 + n²·n3．
function write_supercell(path, latp, frac, n)
    open(path, "w") do io
        L = n .* latp
        println(io, 5n^3)
        @printf(io, "Lattice=\"%s\" Properties=species:S:1:pos:R:3:id:I:1 pbc=\"T T T\"\n",
                join((@sprintf("%.10f", L[i, j]) for i in 1:3 for j in 1:3), " "))
        id = 0
        for n3 in 0:n-1, n2 in 0:n-1, n1 in 0:n-1, κ in 1:5
            id += 1
            r = (frac[κ, :] .+ [n1, n2, n3])' * latp
            @printf(io, "%s %.10f %.10f %.10f %d\n", BASIS_SPECIES[κ], r..., id)
        end
    end
end
# 単位胞 (5 原子) の extxyz．extra は 2 行目に足す key=value
function write_cell_xyz(path, latp, frac; extra = "")
    open(path, "w") do io
        println(io, 5)
        @printf(io, "Lattice=\"%s\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"%s\n",
                join((@sprintf("%.10f", latp[i, j]) for i in 1:3 for j in 1:3), " "), isempty(extra) ? "" : " " * extra)
        for κ in 1:5
            @printf(io, "%-2s %.10f %.10f %.10f\n", BASIS_SPECIES[κ], (frac[κ, :]' * latp)...)
        end
    end
end

# cell.txt の前半 (格子と基底)．read_cell は 3–5 行目と 8–12 行目を読む
function write_cell_head(io, title, latp, frac)
    println(io, title)
    println(io, "# 単位胞 (行 = 格子ベクトル, Å)")
    for i in 1:3; @printf(io, "%12.6f %12.6f %12.6f\n", latp[i, :]...); end
    @printf(io, "# 体積 %.4f Å³\n", abs(det(latp)))
    println(io, "# 基底 (分率座標)  と  立方晶位置からのずれ (Å, デカルト)")
    disp = frac .- BASIS_FRAC
    for κ in 1:5
        @printf(io, "%-3s %10.6f %10.6f %10.6f   %9.5f %9.5f %9.5f\n", BASIS_SPECIES[κ], frac[κ, :]...,
                vec(disp[κ, :]' * latp)...)
    end
end

# 緩和 log の最終行のエネルギー (Ha, スーパーセル) → 1 式量あたり eV．log が無ければ nothing
function relax_energy(dir, n)
    f = joinpath(dir, "relax", "log.txt")
    isfile(f) || return nothing
    l = split(last(filter(!isempty, readlines(f))))
    parse(Float64, l[3]) * UNITS[:eV] / n^3      # log は Ha (UNITS[:eV] = 1 Ha の eV 値)
end

cellof(id, n) =(c = (id - 1) ÷ 5; κ = (id - 1) % 5 + 1; (κ, c % n, (c ÷ n) % n, c ÷ n^2))

readatoms(path, pot) = (a = only(open(FMD.readxyz, path)); FMD.setelemid!(a, pot.elements); a)
lat_bohr(atoms) = Matrix{Float64}(Array(atoms.info[:lattice]))           # 行 = 格子ベクトル (Bohr)
cart_bohr(atoms) = Matrix{Float64}(Array(atoms.arrays[:pos])) * lat_bohr(atoms)

# 緩和したスーパーセルを単位胞に平均: 単位胞の格子 (Å) と基底の分率座標
function fold_to_cell(atoms, n)
    L = lat_bohr(atoms); s = Matrix{Float64}(Array(atoms.arrays[:pos])); ids = Array(atoms.arrays[:id])
    acc = zeros(5, 3); cnt = zeros(5)
    for i in eachindex(ids)
        κ, n1, n2, n3 = cellof(ids[i], n)
        f = s[i, :] .* n .- [n1, n2, n3]
        d = f .- BASIS_FRAC[κ, :]; d .-= round.(d)          # 周期の折り返し
        acc[κ, :] .+= d; cnt[κ] += 1
    end
    frac = BASIS_FRAC .+ acc ./ cnt
    frac .-= frac[1:1, :]                                      # K を原点に
    L ./ n .* BOHR, frac
end

# ----------------------------------------------------------------------------- params
function base_params(pot, outdir)
    p = (; pot..., input = "", output_dir = outdir, backend = :cpu, pme_meshsize = 1.0,
         efield = zeros(3), skin = 0.2, cgmaxiter = 500)
    (; FMD.default_params(Val(:Relax), p)..., p...)
end

function relax_phase(ph, o, pot, dir)
    P = PHASES[ph]
    a0 = o.a0
    latp = Matrix(a0 * I(3) * 1.0)
    frac = copy(BASIS_FRAC)
    # 分極方向へ少しずらす (Nb +, O −)．cubic は 0
    frac[2, :] .+= 0.06 / a0 .* P.pdir
    for κ in 3:5; frac[κ, :] .-= 0.03 / a0 .* P.pdir; end
    write_cell_xyz(joinpath(dir, "initial_cell.xyz"), latp, frac; extra = "phase=$ph")
    ph in o.reuse && isfile(joinpath(dir, "cell.txt")) && return read_cell(joinpath(dir, "cell.txt"))
    mkpath(joinpath(dir, "relax"))
    xyz = joinpath(dir, "relax", "initial.xyz")
    rdir = joinpath(dir, "relax")
    t = time()
    run_relax(latp, frac, cell_dof, maxsteps) = begin
        write_supercell(xyz, latp, frac, o.n)
        atoms = readatoms(xyz, pot)
        p = (; base_params(pot, rdir)..., input = xyz, cell_dof = cell_dof,
             target_stress = zeros(6), stol = 2e-7, ftol = 2e-5, cgtol = 1e-7, maxsteps = maxsteps,
             output_interval = 10^6)
        atoms, conv = with_logger(Logging.ConsoleLogger(stderr, Logging.Warn)) do   # 警告 (CG 未収束など) は見せる
            FMD.Apps.relax!(atoms, p)
        end
        l = split(last(filter(!isempty, readlines(joinpath(rdir, "log.txt")))))
        σ = parse.(Float64, l[4:9])                    # Voigt (xx yy zz yz xz xy), GPa, 引張が正
        (fold_to_cell(atoms, o.n)..., conv, σ)
    end
    if !(ph in ("ortho", "tetra"))
        latp, frac, conv, σ = run_relax(latp, frac, P.cell_dof, 4000)
        conv || error("[$ph] 0 K 緩和が収束しなかった (maxsteps 4000)．未緩和の構造でフォノンを出さない")
        @printf("[%s] 緩和 収束 (%.0f s)\n", ph, time() - t); flush(stdout)
        return symmetrize(ph, latp, frac)
    end
    # 斜方晶・正方晶は鞍点 (より低い菱面体晶へ落ちる不安定モードを持つ) なので，セルまで動かす FIRE だと
    # 数値雑音がその方向に育ち，区切ると格子が振動して収束しない．そこで
    #   (a) セル固定で原子だけ緩和 (区切りごとに対称性を課し直す)
    #   (b) 残った応力からひずみを見積もってセルを更新
    # を応力が消えるまで繰り返す．
    conv = false; σ = zeros(6); nouter = 0
    # セルの独立なひずみ成分 (相の対称性を保つもの) と，応力の射影
    E = ph == "ortho" ? [diagm([1.0, 0, 0]), diagm([0.0, 1, 1]), [0.0 0 0; 0 0 1; 0 1 0]] :
                        [diagm([1.0, 1, 0]), diagm([0.0, 0, 1])]
    proj(S) = [sum(S .* Ek) / sum(Ek .* Ek) for Ek in E]
    # dσ/dε (GPa, 引張が正) の初期推定 (C11~350, C12~100, C44~80 程度の弾性定数から)．以後 Broyden で更新
    J = ph == "ortho" ? [350.0 200 0; 100 450 0; 0 0 160] : [450.0 100; 200 250]
    rprev = nothing; dx = nothing
    for outer in 1:25
        nouter = outer
        okpos = false
        for inner in 1:20
            latp, frac = symmetrize(ph, latp, frac)
            latp, frac, okpos, σ = run_relax(latp, frac, :none, 150)
            okpos && break
        end
        okpos || error("[$ph] セル更新 $outer: セル固定の原子緩和が収束しなかった (150 × 20 steps)")
        latp, frac = symmetrize(ph, latp, frac)
        S = [σ[1] σ[6] σ[5]; σ[6] σ[2] σ[4]; σ[5] σ[4] σ[3]]
        S = symmetrize_stress(ph, S)
        @printf("  [%s] セル更新 %d: 応力 (GPa) xx %.4f yy %.4f zz %.4f yz %.4f\n", ph, outer, S[1,1], S[2,2], S[3,3], S[2,3]); flush(stdout)
        if maximum(abs, S) < 0.01
            conv = true; break
        end
        r = proj(S)
        if rprev !== nothing                            # Broyden (good) 更新
            J .+= ((r - rprev) - J * dx) * dx' ./ dot(dx, dx)
        end
        dx = -(J \ r)
        s = maximum(abs, dx); s > 0.005 && (dx .*= 0.005 / s)   # 1 回のひずみは 0.5% まで
        rprev = r
        latp = latp * (I + sum(dx[k] .* E[k] for k in eachindex(E)))
    end
    conv || error("[$ph] セル更新 $nouter 回で応力が 0.01 GPa 未満にならなかった．未緩和の構造でフォノンを出さない")
    @printf("[%s] 緩和 収束 (セル更新 %d 回, %.0f s)\n", ph, nouter, time() - t); flush(stdout)
    latp, frac
end

function symmetrize_stress(ph, S)
    S = (S + S') / 2
    if ph == "ortho"
        b = (S[2, 2] + S[3, 3]) / 2
        [S[1, 1] 0 0; 0 b S[2, 3]; 0 S[2, 3] b]
    elseif ph == "tetra"
        a = (S[1, 1] + S[2, 2]) / 2
        [a 0 0; 0 a 0; 0 0 S[3, 3]]
    else
        S
    end
end

function read_cell(path)
    ls = readlines(path)
    L = reduce(vcat, [parse.(Float64, split(ls[i]))' for i in 3:5])
    f = reduce(vcat, [parse.(Float64, split(ls[i])[2:4])' for i in 8:12])
    println("  ", path, " を再利用")
    L, f
end

# 相の対称性を課す (立方晶位置からのずれ d と格子)
function symmetrize(ph, latp, frac)
    L = copy(latp); f = copy(frac)
    d = (frac .- BASIS_FRAC) * latp                 # デカルトのずれ (Å)
    if ph == "ortho"          # Amm2, P∥[011]: 鏡映 x→−x と y↔z (O1 ↔ O2, Nb/K/O3 は y=z)
        d[:, 1] .= 0
        for κ in (1, 2, 5); m = (d[κ, 2] + d[κ, 3]) / 2; d[κ, 2] = d[κ, 3] = m; end
        a = (d[3, :] .+ d[4, [1, 3, 2]]) ./ 2; d[3, :] .= a; d[4, :] .= a[[1, 3, 2]]
        b = (L[2, 2] + L[3, 3]) / 2; c = (L[2, 3] + L[3, 2]) / 2
        L = [L[1, 1] 0 0; 0 b c; 0 c b]
    elseif ph == "tetra"      # P4mm, P∥z: x,y のずれ 0，O2 ↔ O3，a = b
        d[:, 1:2] .= 0
        m = (d[4, 3] + d[5, 3]) / 2; d[4, 3] = d[5, 3] = m
        a = (L[1, 1] + L[2, 2]) / 2
        L = [a 0 0; 0 a 0; 0 0 L[3, 3]]
    elseif ph == "cubic"
        d .= 0; a = mean(diag(L)); L = a * Matrix(1.0I, 3, 3)
    else
        return latp, frac
    end
    L, BASIS_FRAC .+ d * inv(L)
end

# ----------------------------------------------------------------------------- 力の定数
function force_constants(latp, frac, o, pot, dir)
    xyz = joinpath(dir, "supercell.xyz")
    write_supercell(xyz, latp, frac, o.n)
    atoms0 = readatoms(xyz, pot)
    p = (; base_params(pot, dir)..., input = xyz, cgtol = 1e-9)
    atoms, p, arrtyp, dom = FMD.Apps._setup_frame(atoms0, p, "phonon")
    fs, atoms = FMD.Apps.build_force_stack(atoms, p, arrtyp, dom)
    N = length(atoms)
    L = lat_bohr(atoms); Linv = inv(L)
    getF() = (F = zeros(N, 3); F[Array(atoms.arrays[:id]), :] .= Array(atoms.arrays[:forces]); F)
    FMD.Apps.evaluate_forces!(atoms, fs, p)
    F0 = getF()
    # 参照の分率座標とシェル変位を id 順で持つ (rebuild_lists! が cell list を作り直すと行が並べ替わりうるので，
    # 戻すときは毎回その時点の id で引く)
    pos0 = zeros(N, 3); sd0 = zeros(N, 3)
    pos0[Array(atoms.arrays[:id]), :] .= Array(atoms.arrays[:pos])
    sd0[Array(atoms.arrays[:id]), :] .= Array(atoms.arrays[:shelldisp])
    restore!() = (ids = Array(atoms.arrays[:id]); atoms.arrays[:pos] .= pos0[ids, :]; atoms.arrays[:shelldisp] .= sd0[ids, :])
    @printf("  参照構造の残留力 max|F| = %.2e eV/Å\n", maximum(abs, F0) * UNITS[:eV] / BOHR); flush(stdout)
    masses = zeros(N); masses[Array(atoms.arrays[:id])] .= Array(atoms.arrays[:masses])
    δ = o.delta / BOHR
    Φ = zeros(5, 3, N, 3)                       # Φ[κ,α,j,β] = ∂²E/∂u_κα∂u_jβ (Ha/Bohr²)
    t = time()
    for κ in 1:5, α in 1:3
        Fpm = map((+1, -1)) do sgn
            restore!()
            i = findfirst(==(κ), Array(atoms.arrays[:id]))   # 単位胞 0 の原子 κ (id = κ)
            dr = zeros(3); dr[α] = sgn * δ
            atoms.arrays[:pos][i, :] .+= vec(dr' * Linv)
            atoms = FMD.Apps.rebuild_lists!(fs, atoms, p, arrtyp, dom)
            FMD.Apps.evaluate_forces!(atoms, fs, p)
            getF()
        end
        Φ[κ, α, :, :] .= -(Fpm[1] .- Fpm[2]) ./ (2δ)
    end
    @printf("  有限変位 30 回 (%.0f s)\n", time() - t); flush(stdout)
    # 参照位置 (Bohr, id 順)
    restore!()
    R = zeros(N, 3); R[Array(atoms.arrays[:id]), :] .= cart_bohr(atoms)
    asr = maximum(abs, sum(Φ, dims = 3))
    for κ in 1:5, α in 1:3, β in 1:3               # 音響総和則を自己項で強制
        Φ[κ, α, κ, β] -= sum(Φ[κ, α, :, β])
    end
    @printf("  音響総和則の破れ (補正前) max|ΣΦ| = %.2e Ha/Bohr²\n", asr); flush(stdout)

    # ε∞ と Z* (完全結晶で)
    at = readatoms(xyz, pot)
    for k in (:becex, :becey, :becez); at.arrays[k] = zeros(N, 3); end
    at.info[:dielectric_tensor] = zeros(6)
    pe = (; p..., ewald_tolerance = 1e-6); pe = (; pe..., alpha = FMD.ewaldcoeff(pe), efield = zeros(3))
    ew = FMD.EwaldInfo(at.info[:lattice], pe)
    nl = FMD.neighborlist(at, pe.rc, pe.skin)
    FMD.linear_response!(at, nl, ew, pe; tol = 1e-7, maxiter = 200)
    e6 = at.info[:dielectric_tensor]
    einf = [e6[1] e6[6] e6[5]; e6[6] e6[2] e6[4]; e6[5] e6[4] e6[3]]
    ids = Array(at.arrays[:id])
    Z = zeros(5, 3, 3)                           # Z[κ,α,β] = ∂F_β/∂E_α = ∂P_α/∂u_β
    for (α, k) in enumerate((:becex, :becey, :becez))
        B = Array(at.arrays[k])
        for κ in 1:5
            ii = findall(i -> (ids[i] - 1) % 5 + 1 == κ, eachindex(ids))
            Z[κ, α, :] .= vec(mean(B[ii, :], dims = 1))
        end
    end
    for α in 1:3, β in 1:3; Z[:, α, β] .-= mean(Z[:, α, β]); end   # 総和則を強制
    (; Φ, R, masses, Lsup = L, einf, Z, ncell = o.n^3)
end

# ----------------------------------------------------------------------------- 動的行列
# 最小像 (同距離の像は等分)．どの像が同距離かは理想位置 (id = 5c + κ のセル c と BASIS_FRAC の理想分率座標を
# 実際の格子 Lsup に乗せたもの．セルの形は実際のまま) で決める．
# 実際の位置 (極性変位を含む) で決めると，半周期のそばの対が片方の像だけに割り振られ，像の選び方が
# 相ごとの微小な変位で不連続に変わる (phonon_supercell.jl の sc_images と同じ規則)．
function images(fc)
    N = size(fc.R, 1); L = fc.Lsup; Linv = inv(L)
    n = round(Int, cbrt(fc.ncell)); 5n^3 == N || error("images: N = $N is not 5n³")
    Fid = reduce(vcat, [((BASIS_FRAC[κ, :] .+ [n1, n2, n3]) ./ n)' for n3 in 0:n-1 for n2 in 0:n-1 for n1 in 0:n-1 for κ in 1:5])
    img = Matrix{Vector{Tuple{Vector{Float64},Float64}}}(undef, 5, N)
    shifts = [[a, b, c] for a in -1:1 for b in -1:1 for c in -1:1]
    for κ in 1:5, j in 1:N
        si = Fid[j, :] .- Fid[κ, :]; si .-= round.(si)
        s = vec((fc.R[j, :] .- fc.R[κ, :])' * Linv); s .-= round.(s .- si); d = vec(s' * L)
        cands = [d .+ vec(t' * L) for t in shifts]
        ln = norm.([vec((si .+ t)' * L) for t in shifts]); m = minimum(ln)
        sel = cands[ln .<= m + 1e-3]
        img[κ, j] = [(v, 1 / length(sel)) for v in sel]
    end
    img
end

# ---- Gonze–Lee の双極子–双極子項 (逆空間, ガウス減衰つき) -------------------------------------
# C(q)_{κα,κ'β} = (4π/Ω) Σ_{G, K=q+G≠0} (Kᵀ Z_κ)_α (Kᵀ Z_κ')_β / (K·ε∞·K) · exp(−K·ε∞·K / 4Λ²) · e^{−iG·(τ_κ' − τ_κ)}
# (位置ゲージ = dynmat と同じ位相の取り方)．q = 0 では K = 0 を除く (スーパーセルの PME = 導体境界と同じ)．
# qdir を与えると K → 0 の極限 (非解析項) をその向きで足す．
# 力の定数から同じ関数を差し引いて (短距離部分 Φ_SR) から補間し，最後に C(q) を足し戻すので，
# 長距離の 1/r³ の尾をスーパーセルで打ち切る誤差がなくなる (Gonze & Lee, PRB 55, 10355 (1997))．
function dd_setup(fc, n; Λ = 0.3)              # Λ: Bohr⁻¹
    Lp = fc.Lsup ./ n; Ω = abs(det(Lp)); B = 2π .* inv(Lp)   # 列 = 逆格子ベクトル
    τ = fc.R[1:5, :]
    Kmax = 2Λ * sqrt(46 / minimum(eigvals(Symmetric(fc.einf))))   # exp(−46) ≈ 1e-20 まで
    gmax = ceil(Int, Kmax / minimum(norm.(eachcol(B)))) + 2
    Gs = [B * [a, b, c] for a in -gmax:gmax for b in -gmax:gmax for c in -gmax:gmax]
    (; Ω, τ, Gs, Λ, Kmax, B)
end

function cdd(fc, dd, qc; qdir = nothing)
    C = zeros(ComplexF64, 15, 15)
    add!(K, fac, G) = begin
        kek = dot(K, fc.einf * K)
        zk = [vec(K' * fc.Z[κ, :, :]) for κ in 1:5]
        for κ in 1:5, κ2 in 1:5
            ph = fac * cis(-dot(G, dd.τ[κ2, :] .- dd.τ[κ, :])) / kek
            for α in 1:3, β in 1:3
                C[3(κ-1)+α, 3(κ2-1)+β] += zk[κ][α] * zk[κ2][β] * ph
            end
        end
    end
    for G in dd.Gs
        K = qc .+ G; k = norm(K)
        (k < 1e-10 || k > dd.Kmax * 1.05) && continue
        add!(K, 4π / dd.Ω * exp(-dot(K, fc.einf * K) / (4dd.Λ^2)), G)
    end
    if norm(qc) < 1e-10 && qdir !== nothing && norm(qdir) > 0      # Γ の非解析項
        add!(normalize(qdir), 4π / dd.Ω, zeros(3))
    end
    C
end

# Φ_SR = Φ − Φ_dd．Φ_dd はスーパーセルに整合する q 格子で C(q) を逆フーリエ変換したもの
function gonze_split(fc, n)
    dd = dd_setup(fc, n)
    N = size(fc.R, 1)
    qs = [dd.B * ([a, b, c] ./ n) for a in 0:n-1 for b in 0:n-1 for c in 0:n-1]
    Cq = [cdd(fc, dd, q) for q in qs]
    ΦSR = copy(fc.Φ)
    Threads.@threads for j in 1:N
        κ2 = (j - 1) % 5 + 1
        for κ in 1:5
            d = fc.R[j, :] .- fc.R[κ, :]
            for α in 1:3, β in 1:3
                s = sum(Cq[m][3(κ-1)+α, 3(κ2-1)+β] * cis(-dot(qs[m], d)) for m in eachindex(qs))
                ΦSR[κ, α, j, β] -= real(s) / n^3
            end
        end
    end
    @printf("  Gonze 法: Λ = %.2f Bohr⁻¹，G ベクトル %d 個，max|Φ_dd| / max|Φ| = %.3f\n", dd.Λ,
            count(G -> norm(G) <= dd.Kmax * 1.05 + norm(dd.B[:, 1]), dd.Gs), maximum(abs, fc.Φ .- ΦSR) / maximum(abs, fc.Φ))
    flush(stdout)
    (; fc..., Φ = ΦSR, dd)
end

function dynmat(fc, img, qc, qdir; mode = "gonze")
    N = size(fc.R, 1); m = fc.masses
    D = zeros(ComplexF64, 15, 15)
    nac = zeros(15, 15)
    if mode == "gonze"
        C = cdd(fc, fc.dd, qc; qdir = qdir)
        for κ in 1:5, κ2 in 1:5, α in 1:3, β in 1:3
            D[3(κ-1)+α, 3(κ2-1)+β] += C[3(κ-1)+α, 3(κ2-1)+β] / sqrt(m[κ] * m[κ2])
        end
    elseif mode == "wang" && qdir !== nothing && norm(qdir) > 0
        qh = normalize(qdir); V = abs(det(fc.Lsup)) / fc.ncell
        den = dot(qh, fc.einf * qh)
        qz = [vec(qh' * fc.Z[κ, :, :]) for κ in 1:5]
        for κ in 1:5, κ2 in 1:5, α in 1:3, β in 1:3
            nac[3(κ-1)+α, 3(κ2-1)+β] = 4π / V * qz[κ][α] * qz[κ2][β] / den
        end
    end
    for κ in 1:5, j in 1:N
        κ2 = (j - 1) % 5 + 1
        ph = sum(w * cis(dot(qc, v)) for (v, w) in img[κ, j])
        for α in 1:3, β in 1:3
            D[3(κ-1)+α, 3(κ2-1)+β] += (fc.Φ[κ, α, j, β] + nac[3(κ-1)+α, 3(κ2-1)+β] / fc.ncell) * ph /
                                       sqrt(m[κ] * m[κ2])
        end
    end
    λ = eigvals(Hermitian((D + D') / 2))
    @. sign(λ) * sqrt(abs(λ)) * THZ
end

const HSP = Dict("G" => [0, 0, 0], "X" => [0.5, 0, 0], "Y" => [0, 0.5, 0], "Z" => [0, 0, 0.5],
                 "Mxy" => [0.5, 0.5, 0], "Myz" => [0, 0.5, 0.5], "Mxz" => [0.5, 0, 0.5], "R" => [0.5, 0.5, 0.5])
const PATHS = ["G-X-Mxy-G-R-X", "G-X-Mxy-G-Y-Myz-G-R", "R-X-G-Mxy-R-G"]
const PATHFILE = Dict("G-X-Mxy-G-R-X" => "path", "G-X-Mxy-G-Y-Myz-G-R" => "aniso", "R-X-G-Mxy-R-G" => "cubic")

# 経路上の点: (x, hkl, 区間の向き)．x は hkl の累積距離
function pathpoints(path; dens = 80)
    labs = split(path, "-"); pts = []; x0 = 0.0; ticks = [(0.0, labs[1])]
    for s in 1:length(labs)-1
        a = Float64.(HSP[labs[s]]); b = Float64.(HSP[labs[s+1]]); len = norm(b - a)
        nseg = max(8, round(Int, dens * len))
        for i in 0:nseg
            push!(pts, (x0 + len * i / nseg, a .+ (b - a) .* (i / nseg), b - a, s))
        end
        x0 += len; push!(ticks, (x0, labs[s+1]))
    end
    pts, ticks
end

jn(x) = x == 0 ? "0" : @sprintf("%.5g", x)
ja(v) = "[" * join(jn.(v), ",") * "]"

# ----------------------------------------------------------------------------- main
function main(args)
    o = parse_cli(args)
    pot = FMD.loadpotential(o.pot)
    mkpath(o.out)
    results = Dict{String,Any}()
    for ph in o.phases
        dir = joinpath(o.out, ph); mkpath(dir)
        println("== ", ph, " (", PHASES[ph].name, ")")
        latp, frac = relax_phase(ph, o, pot, dir)
        E = relax_energy(dir, o.n)
        write_cell_xyz(joinpath(dir, "relaxed_cell.xyz"), latp, frac;
                       extra = "phase=$ph" * (E === nothing ? "" : @sprintf(" energy=%.8f", E)))
        @printf("[%s] a = %s Å，体積 %.4f Å³%s\n", ph, join((@sprintf("%.4f", norm(latp[i, :])) for i in 1:3), ", "),
                abs(det(latp)), E === nothing ? "" : @sprintf("，E = %.6f eV/式量", E))
        if o.relax_only
            ph in o.reuse || open(io -> write_cell_head(io, "# $(PHASES[ph].name)  $(o.n)×$(o.n)×$(o.n) スーパーセルで 0 K 緩和",
                                                        latp, frac), joinpath(dir, "cell.txt"), "w")
            results[ph] = (; latp, E)
            continue
        end
        fc = force_constants(latp, frac, o, pot, dir)
        if o.xrb > 0      # 仮想結晶 (質量だけ): A サイトの質量を K と Rb の組成平均にする．力の定数は KNbO₃ のまま
            mA = (1 - o.xrb) * FMD.Cores.ATOMIC_MASSES["K"] + o.xrb * FMD.Cores.ATOMIC_MASSES["Rb"]
            for j in eachindex(fc.masses); (j - 1) % 5 == 0 && (fc.masses[j] = mA); end
            @printf("  仮想結晶 (質量のみ): x_Rb = %.3f，A サイトの質量 %.3f u\n", o.xrb, mA / UNITS[:dalton])
        end
        img = images(fc)
        fcd = o.nac == "gonze" ? gonze_split(fc, o.n) : fc
        Lp = fc.Lsup ./ o.n; Linvp = inv(Lp)
        bands = Dict{String,Any}()
        for path in PATHS
            pts, ticks = pathpoints(path)
            F = zeros(length(pts), 15)
            Threads.@threads for i in eachindex(pts)
                x, h, dirh, s = pts[i]
                qc = 2π .* (Linvp * h)
                qd = norm(h) < 1e-9 ? 2π .* (Linvp * dirh) : nothing   # Γ では区間の向きから非解析項
                F[i, :] .= dynmat(fcd, img, qc, norm(h) < 1e-9 ? qd : qc; mode = o.nac)
            end
            bands[path] = (; pts, ticks, F)
        end
        # 記録
        open(joinpath(dir, "cell.txt"), "w") do io
            write_cell_head(io, "# $(PHASES[ph].name)  $(o.n)×$(o.n)×$(o.n) スーパーセル，δ = $(o.delta) Å", latp, frac)
            println(io, "# ε∞ (xx yy zz yz xz xy)")
            e = fc.einf; @printf(io, "%.4f %.4f %.4f %.4f %.4f %.4f\n", e[1,1], e[2,2], e[3,3], e[2,3], e[1,3], e[1,2])
            println(io, "# Z* (κ: 行 α = 分極, 列 β = 変位)")
            for κ in 1:5
                println(io, BASIS_SPECIES[κ], κ >= 3 ? "$(κ-2)" : "")
                for α in 1:3; @printf(io, "  %9.4f %9.4f %9.4f\n", fc.Z[κ, α, :]...); end
            end
        end
        g = bands["G-X-Mxy-G-R-X"].F[1, :]
        @printf("[%s] a = %s Å，Γ (区間 Γ→X 方向) の振動数 (THz): %s\n", ph,
                join((@sprintf("%.4f", norm(latp[i, :])) for i in 1:3), ", "),
                join((@sprintf("%.2f", v) for v in g), " "))
        results[ph] = (; bands, latp)
    end

    if o.relax_only
        open(joinpath(o.out, "structures.tsv"), "w") do io
            println(io, "# 0 K relaxed KNbO3 unit cells (Å); E in eV per formula unit, dE relative to the lowest phase")
            println(io, "phase\ta\tb\tc\tvolume\tE\tdE_meV")
            Es = [results[ph].E for ph in o.phases if results[ph].E !== nothing]
            Emin = isempty(Es) ? NaN : minimum(Es)
            for ph in o.phases
                L = results[ph].latp; E = something(results[ph].E, NaN)
                @printf(io, "%s\t%.6f\t%.6f\t%.6f\t%.4f\t%.6f\t%.2f\n", ph, (norm(L[i, :]) for i in 1:3)...,
                        abs(det(L)), E, 1000 * (E - Emin))
            end
        end
        println("wrote ", joinpath(o.out, "structures.tsv"))
        return
    end

    # tsv
    for path in PATHS
        open(joinpath(o.out, "harmonic_$(PATHFILE[path]).tsv"), "w") do io
            println(io, "# 0 K harmonic phonons along $path; q = (h,k,l) in 2π/a (pseudocubic); f in THz (negative = imaginary)")
            println(io, "phase\tx\th\tk\tl\t", join(("f$i" for i in 1:15), "\t"))
            for ph in o.phases
                b = results[ph].bands[path]
                for (i, p) in enumerate(b.pts)
                    println(io, ph, "\t", @sprintf("%.6f\t%.4f\t%.4f\t%.4f", p[1], p[2]...), "\t",
                            join((@sprintf("%.4f", v) for v in b.F[i, :]), "\t"))
                end
            end
        end
    end

    # html
    pj = String[]
    for path in PATHS
        pts, ticks = pathpoints(path)
        segs = [p[4] for p in pts]
        ph_js = String[]
        for ph in o.phases
            F = results[ph].bands[path].F
            push!(ph_js, "\"$ph\":[" * join([ja(F[:, b]) for b in 1:15], ",") * "]")
        end
        tk = "[" * join(["[" * jn(t[1]) * ",\"" * (t[2] == "G" ? "Γ" : t[2]) * "\"]" for t in ticks], ",") * "]"
        push!(pj, "{\"name\":\"$path\",\"x\":$(ja([p[1] for p in pts])),\"seg\":$(ja(segs)),\"ticks\":$tk," *
                  "\"bands\":{" * join(ph_js, ",") * "}}")
    end
    names = "{" * join(["\"$ph\":\"$(PHASES[ph].name)\"" for ph in o.phases], ",") * "}"
    data = "{\"phases\":[" * join(["\"$ph\"" for ph in o.phases], ",") * "],\"names\":$names,\"paths\":[" *
           join(pj, ",") * "],\"meta\":\"" * abspath(o.out) * "・$(o.n)×$(o.n)×$(o.n) スーパーセル・δ = $(o.delta) Å\"}"
    html = joinpath(o.out, "harmonic.html")
    write(html, replace(read(joinpath(@__DIR__, "phonon_harmonic_template.html"), String), "__DATA__" => data))
    println("wrote ", html)
end

abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)   # include しただけでは走らない (テスト用)
