# 0 K 調和フォノン — A サイトをランダムに Rb で置換した (K₁₋ₓRbₓ)NbO₃ スーパーセル (全原子の有限変位法) と，
# 擬立方晶の基本セルの q へアンフォールドした分散．
#
#   (Mac では --project=env_mac．env_mac は ../FMD.jl を使い，MPI を同梱の MPICH_jll にした Mac 用環境)
#   julia -t 8 --project=<FMD の入った環境> phonon/phonon_supercell.jl --ref output_result/harmonic_0K_Rb0.00_n10
#         [--x 0.01] [--n 6] [--seed 1] [--phases cubic,tetra,ortho,rhombo] [--delta 0.01]
#         [--paths G-X-Mxy-G-Y-Myz-G-R] [--dens 40] [--out output_result/harmonic_sc_Rb0.01_n6_seed1] [--reuse tetra,...]
#         [--period 0]     (m > 0: Rb を m×m×m ブロックごとに 1 個 (セル n1,n2,n3 がすべて m の倍数) の規則配列にする．x = 1/m³
#                           (--x は省くか，Rb の数が同じになる値だけ．--order も同じ)．
#                           力の定数はブロック内の 5m³ 原子だけを動かし，残りは m 周期の並進で埋める (力の計算が (n/m)³ 分の 1))
#         [--order rocksalt] (x = 1/2 の規則配列: セル (n1,n2,n3) の n1+n2+n3 が偶数の A サイトを Rb ([111] 方向に K/Rb が交互)．
#                           全相の点群を保ち，基本セルは 2 単位胞 (fcc 格子 (0,1,1),(1,0,1),(1,1,0)，10 原子)．n は偶数．
#                           n > 2 では --period 2 と同じく 2×2×2 ブロックの 40 原子だけを動かし，残りは並進で埋める．
#                           Φ と Z* は配置の並進群 ((1,1,0) 型も含む) で平均するので，prim_<path>.tsv は厳密に基本セルの分散)
#         [--order bcc]      (x = 1/4 の規則配列: セル (n1,n2,n3) がすべて同じ偶奇の A サイトを Rb (2×2×2 ブロックの (0,0,0) と (1,1,1)．
#                           Rb は 2a の bcc 格子)．全相の点群を保ち，基本セルは 4 単位胞 (格子 (1,1,1),(1,1,-1),(2,0,0) など，20 原子)．
#                           n は偶数．n > 2 では rocksalt と同じく 2×2×2 ブロックだけを動かし，残りは並進で埋める)
#         [--block 000,110,011] (2×2×2 ブロックの中の Rb のセル (n1n2n3 を 0/1 で) を指定した 2 周期の規則配列．x = 個数/8．
#                           内部では order = "block000-110-011" として扱う (n は偶数，n > 2 ではブロックだけを動かす)．
#                           鞍点相 (cubic, tetra, ortho) では配置が相の点群を保たないとエラー)
#         [--farmax 0.5]   (緩和の診断で Rb から遠い原子の変位比がこれを超えたら止める．n ≤ 2 では全原子が Rb の近傍なので 1 などに)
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
#   3. 全原子の有限変位 → 力の定数 Φ (3N×3N)．Rb 配置を自分に移すセルの並進 (純結晶ならすべて) で Φ と Z* を平均，
#      対称化と音響総和則．linear_response! で ε∞ と原子ごとの Z*．
#   4. 経路上の各 q で，スーパーセルの動的行列 D(K = q) を作って対角化し，各モードを基本セルの q に射影した重み
#        W_m(q) = (1/N_cell) Σ_κα |Σ_l e^{iq·δ_lκ} e_m(lκα)|²   (Σ_m W_m(q) = 15，純結晶なら q の 15 本だけが W = 1)
#      を付ける (アンフォールディング．δ = 理想位置からの緩和変位．射影の位相は理想位置で取る: Boykin & Klimeck,
#      PRB 71, 115215 の式 (10)–(13))．長距離の双極子–双極子項は phonon_harmonic.jl と同じ Gonze 法を，原子ごとの
#      Z* とスーパーセルの逆格子で組む (q → 0 の LO–TO 分裂を含む)．
#
# 出力 (<out>/<phase>/):
#   initial.xyz, structure.xyz   緩和前 (純 KNbO₃ の位置に Rb を置いたもの) と参照構造 (extxyz, id 付き)
#   relax.log                    拘束つき緩和の履歴
#   fc.jls                       力の定数・Z*・ε∞ など (Serialization．--reuse でアンフォールドだけやり直せる)
#   unfolded_<path>.tsv          q ごとのモード (f THz, 重み W > 1e-3 のものだけ)
#   prim_<path>.tsv              Rb 配置の並進群で決まる基本セル (規則配列のとき．rocksalt なら 10 原子) の分散 (全 3N_prim 本．
#                                重みなし．スーパーセルの D(K = q) を並進で不変な部分空間 = 基本セルの Bloch 関数に制限したもの)
#   summary.txt                  Rb の位置，残留力・応力，高対称点の低い分枝
include(joinpath(@__DIR__, "phonon_harmonic.jl"))
using Random
using Serialization

function parse_cli_sc(args)
    o = Dict{String,String}("x" => "0.01", "n" => "6", "seed" => "1", "phases" => "cubic,tetra,ortho,rhombo",
                            "delta" => "0.01", "paths" => "G-X-Mxy-G-Y-Myz-G-R", "dens" => "40",
                            "out" => "", "farmax" => "0.5", "period" => "0", "order" => "", "block" => "", "pot" => joinpath(@__DIR__, "..", "data", "ACEP.jld2"), "ref" => "", "reuse" => "")
    i = 1; given = Set{String}()
    while i <= length(args)
        k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        i < length(args) || error("option $(args[i]) needs a value")
        o[k] = args[i+1]; push!(given, k); i += 2
    end
    x = parse(Float64, o["x"]); n = parse(Int, o["n"]); seed = parse(Int, o["seed"]); period = parse(Int, o["period"])
    period < 0 && error("--period must be ≥ 0")
    order = o["order"]
    order in ("", "rocksalt", "bcc") || error("--order must be rocksalt or bcc")
    if !isempty(o["block"])
        order == "" || error("--order and --block are exclusive")
        order = "block" * join(sort(parse_block(o["block"])) .|> (c -> join(c)), "-")
    end
    order != "" && period != 0 && error("--order and --period are exclusive")
    # 規則配列では x は配置で決まる．--x を明示したなら Rb の数が配置と同じでなければエラー (黙って上書きしない)
    xo = if period > 0
        n % period == 0 || error("--period $period must divide --n $n")
        1 / period^3
    elseif order != ""
        iseven(n) || error("--order $order needs an even --n")
        order == "rocksalt" ? 0.5 : order == "bcc" ? 0.25 : length(parse_block(order[6:end])) / 8
    else
        x
    end
    if "x" in given && round(Int, x * n^3) != round(Int, xo * n^3)
        error("--x $x gives $(round(Int, x * n^3)) Rb in $(n)³ A sites, but " *
              (period > 0 ? "--period $period" : "--order $order") * " puts $(round(Int, xo * n^3)) (x = $xo); omit --x")
    end
    x = xo
    r = (; x, n, seed, period, order, phases = split(o["phases"], ","),
         delta = parse(Float64, o["delta"]), paths = split(o["paths"], ","), dens = parse(Int, o["dens"]),
         out = isempty(o["out"]) ? (order != "" ? @sprintf("output_result/harmonic_sc_Rb%.3f_n%d_%s", xo, n, order) : period > 0 ? @sprintf("output_result/harmonic_sc_Rb%.3f_n%d_ordered%d", x, n, period) :
                                @sprintf("output_result/harmonic_sc_Rb%.2f_n%d_seed%d", x, n, seed)) : o["out"],
         farmax = parse(Float64, o["farmax"]), pot = o["pot"], ref = o["ref"], reuse = filter(!isempty, split(o["reuse"], ",")))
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
# 規則配列: m×m×m ブロックごとに原点のセルを Rb に
ordered_rb(n, m) = [c - 1 for (c, (a, b, d)) in enumerate(cellindex(n)) if a % m == 0 && b % m == 0 && d % m == 0]
# rocksalt 型 (x = 1/2): n1 + n2 + n3 が偶数のセルを Rb に
rocksalt_rb(n) = [c - 1 for (c, (a, b, d)) in enumerate(cellindex(n)) if iseven(a + b + d)]
# bcc 型 (x = 1/4): n1, n2, n3 の偶奇がそろったセル (2×2×2 ブロックの (0,0,0) と (1,1,1)) を Rb に
bcc_rb(n) = [c - 1 for (c, (a, b, d)) in enumerate(cellindex(n)) if iseven(a - b) && iseven(b - d)]
order_rb(n, order) = order == "rocksalt" ? rocksalt_rb(n) : order == "bcc" ? bcc_rb(n) :
                     startswith(order, "block") ? block_rb(n, parse_block(order[6:end])) : error("unknown order '$order'")
# --block: "000,110,011" (または内部表記 "000-110-011") → [(0,0,0), (1,1,0), (0,1,1)]
function parse_block(str)
    toks = [strip(c) for c in split(str, r"[,-]") if !isempty(strip(c))]
    isempty(toks) && error("--block: no cells given")
    all(c -> occursin(r"^[01]{3}$", c), toks) || error("--block: each cell is three digits 0/1 (e.g. 000,110,011), got '$str'")
    cs = [Tuple(parse.(Int, collect(c))) for c in toks]
    allunique(cs) || error("--block: repeated cell in '$str'")
    cs
end
# 2×2×2 ブロックの中の指定セル (n1,n2,n3 の偶奇) を Rb に
block_rb(n, cells) = [c - 1 for (c, (a, b, d)) in enumerate(cellindex(n)) if (a % 2, b % 2, d % 2) in cells]
# Rb 配置を自分に移すセルの並進 t (0..n−1)³ (純結晶ならすべて)．個数 = n³ / (基本セルの単位胞の数)
function rb_translations(n, rbcells)
    ci = cellindex(n); S = Set(ci[c+1] for c in rbcells)
    [t for t in ci if Set(mod.(c .+ t, n) for c in S) == S]
end
# セルを t = (t1,t2,t3) だけ並進したときの原子 id の対応 (id = 5c + κ)
function translate_map(n, t)
    ci = cellindex(n); idx = Dict(c => k - 1 for (k, c) in enumerate(ci))
    [5idx[mod.(ci[(j-1)÷5+1] .+ t, n)] + (j - 1) % 5 + 1 for j in 1:5n^3]
end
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

# 鞍点相 (cubic, tetra, ortho) は，配置が相の点群をすべて保つときだけ拘束で崩れを防げる．保たなければエラー
function check_phase_symmetry(ph, L, cart, species)
    ops = config_ops(ph, L, cart, species)
    nS = length(unique(first.(ops)))
    if ph != "rhombo" && nS < length(site_ops(ph))
        error("[$ph] この Rb 配置は相の点群 ($(length(site_ops(ph))) 個) のうち $nS 個しか保たないので，鞍点相の崩れを" *
              "対称性で防げない．相の点群を保つ配置 (--order rocksalt/bcc，--period，対称な --block など) を選ぶか，" *
              "--phases から $ph を外すこと")
    end
    ops
end
# 全相の点群チェックを重い計算の前にまとめて行う (相の順番によって途中で止まらないように)
function check_all_phases(o, species)
    "Rb" in species || return
    for ph in o.phases
        latp, frac = symmetrize_cell(ph, read_cell(joinpath(o.ref, ph, "cell.txt"))...)
        check_phase_symmetry(ph, o.n .* latp, ideal_positions(latp, frac, o.n), species)
    end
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
    ops = check_phase_symmetry(ph, L, cart, species)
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
    dg.far > o.farmax && error("[$ph] Rb から遠い原子まで Rb のそばと同じくらい動いた (比 $(round(dg.far; digits = 3)))．対称性を保ったまま相が崩れた")
    dg.far > 0.6 * o.farmax && @warn "[$ph] Rb から遠い原子もかなり動いた (比 $(round(dg.far; digits = 3)))"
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
    m = get(o, :period, 0)
    m == 0 && get(o, :order, "") != "" && o.n > 2 && (m = 2)   # rocksalt・bcc・block も 2×2×2 周期 (ブロックだけ動かす)
    # 動かす原子: 規則配列 (m > 0) ならブロック (セル n1,n2,n3 < m) の 5m³ 個だけ，そうでなければ全原子
    ci = cellindex(o.n)
    disp = m > 0 ? [j for j in 1:N if all(ci[(j-1)÷5+1] .< m)] : collect(1:N)
    nd = length(disp)
    for (id_, i) in enumerate(disp), α in 1:3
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
        done = (3(id_ - 1) + α) / 3nd
        if done >= next
            el = time() - t
            @printf("    有限変位 %3.0f%%  (%.0f s 経過，残り約 %.0f s)\n", 100done, el, el / done * (1 - done)); flush(stdout)
            next += 0.05
        end
    end
    restore!()
    if m > 0                                            # 残りの行は m 周期の並進で埋める: Φ[T(i), T(j)] = Φ[i, j]
        k = o.n ÷ m
        for p in 0:k-1, q in 0:k-1, r in 0:k-1
            (p, q, r) == (0, 0, 0) && continue
            tm = translate_map(o.n, m .* (p, q, r))
            cols = [3(tm[j] - 1) + β for j in 1:N for β in 1:3]
            for i in disp, α in 1:3
                Φ[3(tm[i] - 1) + α, cols] .= Φ[3(i - 1) + α, :]
            end
        end
    end
    R = pos0 * L                                        # 参照位置 (Bohr, id 順)
    # Rb 配置を自分に移すセルの並進 ts (純結晶ならすべて) で Φ を平均: Φ ← (1/|ts|) Σ_t Φ[T(i), T(j)]．
    # 埋めた並進 (m 周期) 以外 (rocksalt の (1,1,0) 型など) でも D(q) が並進と可換になり，基本セルの分散 P'DP が厳密になる
    perms = sc_translation_perms(xyz, R, L, o.n)
    tviol = sc_translation_violation(Φ, perms)
    if length(perms) > 1
        acc = zeros(size(Φ)); for p in perms; acc .+= view(Φ, p, p); end
        Φ .= acc ./ length(perms)
    end
    asr = maximum(abs, [sum(Φ[3(i-1)+α, β:3:end]) for i in 1:N, α in 1:3, β in 1:3])
    for _ in 1:3                                        # 対称化と音響総和則を交互に
        Φ .= (Φ .+ Φ') ./ 2
        for i in 1:N, α in 1:3, β in 1:3
            Φ[3(i-1)+α, 3(i-1)+β] -= sum(Φ[3(i-1)+α, β:3:end])
        end
    end
    Φ .= (Φ .+ Φ') ./ 2
    asr1 = maximum(abs, [sum(Φ[3(i-1)+α, β:3:end]) for i in 1:N, α in 1:3, β in 1:3])
    @printf("  有限変位 %d 回 (%.0f s)，並進 %d 個で平均 (破れ max|Φ[T,T] − Φ| %.2e Ha/Bohr²)，音響総和則の破れ max|ΣΦ| 補正前 %.2e → 補正後 %.2e Ha/Bohr²\n",
            6nd, time() - t, length(perms), tviol, asr, asr1); flush(stdout)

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
    ap = [p[3:3:end] .÷ 3 for p in perms]               # 原子の置換
    Zs = zeros(size(Z)); for a in ap; Zs .+= view(Z, a, :, :); end
    Z .= Zs ./ length(ap)                               # Z* も並進で平均 (双極子項も並進と可換に)
    (; Φ, masses, R, L, Z, einf, n = o.n, F0max = maximum(abs, F0) * UNITS[:eV] / BOHR, stress = σ, tviol)
end

# 構造 xyz (write_xyz の出力，id 順) の Rb 配置を自分に移すセルの並進 t ごとに，自由度の置換 p (Φ[p, p] = Φ[T(i), T(j)])．
# 位置 R (Bohr) も t で自分に移ること (緩和は配置の対称操作で拘束してある) を確かめる．移らなければ平均は誤りなのでエラー
function sc_translation_perms(xyz, R, L, n)
    N = 5n^3
    sp = [split(l)[1] for l in readlines(xyz)[3:end] if !isempty(strip(l))]
    length(sp) == N || error("sc_translation_perms: $xyz has $(length(sp)) atoms, expected $N")
    rbcells = [c for c in 0:n^3-1 if sp[5c+1] == "Rb"]
    sp == species_list(n, rbcells) || error("sc_translation_perms: $xyz is not in the id order of species_list (A, Nb, O1, O2, O3 per cell)")
    mi = mic(L)
    map(rb_translations(n, rbcells)) do t
        tm = translate_map(n, t); tc = vec(collect(t)' * L) ./ n
        dev = maximum(norm(mi(R[tm[j], :] .- R[j, :] .- tc)) for j in 1:N)
        dev < 1e-6 || error("sc_translation_perms: the structure is not invariant under the Rb-ordering translation $t " *
                            "(max deviation $(dev) Bohr); averaging Φ over it would be wrong")
        [3(tm[j] - 1) + β for j in 1:N for β in 1:3]
    end
end
function sc_translation_violation(Φ, perms)
    v = 0.0
    for p in perms, b in axes(Φ, 2), a in axes(Φ, 1)
        v = max(v, abs(Φ[p[a], p[b]] - Φ[a, b]))
    end
    v
end

# ----------------------------------------------------------------------------- アンフォールド分散
# 各原子対の最小像 (同距離の像は等分)．d0 = 折り返した差ベクトル，shifts = 同距離の像の格子ずれ (最大 8)
# どの像が「同距離」かは，実際の位置ではなく理想位置 (id = 5c + κ のセル c と BASIS_FRAC の理想分率座標を実際の格子 L に
# 乗せたもの．セルの形は実際のまま) で決める．
# 実際の位置で決めると，緩和 (Rb のまわり，極性変位) でわずかにずれた半周期の対が片方の像だけに割り振られ，
# 小さいスーパーセル (n = 2 では多くの対がちょうど半周期) で高対称点の間に偽の不安定分枝が出る．
# 理想位置 (デカルト, R と同じ単位)．各原子の実際の位置にいちばん近い，理想分率座標 × 実際の格子 L の位置 (スーパーセルの格子並進ぶんを合わせる)
function sc_ideal(R, L)
    N = size(R, 1); n = round(Int, cbrt(N ÷ 5)); 5n^3 == N || error("sc_ideal: N = $N is not 5n³")
    Fid = reduce(vcat, [((BASIS_FRAC[κ, :] .+ [c...]) ./ n)' for c in cellindex(n) for κ in 1:5])
    s = R * inv(L) .- Fid
    (Fid .+ round.(s)) * L
end

function sc_images(R, L)
    N = size(R, 1); Linv = inv(L)
    n = round(Int, cbrt(N ÷ 5)); 5n^3 == N || error("sc_images: N = $N is not 5n³")
    ci = cellindex(n)
    Fid = reduce(vcat, [((BASIS_FRAC[κ, :] .+ [c...]) ./ n)' for c in ci for κ in 1:5])   # 理想位置 (分率)
    T = [vec([a, b, c]' * L) for a in -1:1 for b in -1:1 for c in -1:1]
    d0 = zeros(3, N, N); nimg = zeros(Int8, N, N); sh = zeros(Int8, 8, N, N)
    Threads.@threads for j in 1:N
        for i in 1:N
            local s = vec((R[j, :] .- R[i, :])' * Linv); local si = Fid[j, :] .- Fid[i, :]
            si .-= round.(si); s .-= round.(s .- si)                      # 折り返しも理想位置で決める (実際の差は理想の差のそば)
            local d = vec(s' * L); local di = vec(si' * L)
            local ln = [norm(di .+ t) for t in T]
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

# q (デカルト, Bohr⁻¹) でのスーパーセルの動的行列 (質量重み付き，位置ゲージ: 実際の位置の位相 e^{iq·x} を除いたもの)
function sc_dynmat(fcd, img, q; qdir = nothing, mode = "gonze")
    N = size(fcd.R, 1)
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
    m = fcd.masses
    Threads.@threads for j in 1:N
        for i in 1:N, α in 1:3, β in 1:3
            D[3(i-1)+α, 3(j-1)+β] += fcd.Φ[3(i-1)+α, 3(j-1)+β] * ph[i, j]
        end
    end
    sm = sqrt.(kron(m, ones(3)))
    D ./= sm * sm'
    D
end

# q (デカルト, Bohr⁻¹) でのスーパーセルの動的行列 → (振動数 THz, 重み W)
function sc_modes(fcd, img, q; qdir = nothing, mode = "gonze", vectors = false)
    N = size(fcd.R, 1)
    D = sc_dynmat(fcd, img, q; qdir, mode)
    λ, E = eigen(Hermitian((D + D') / 2))
    f = @. sign(λ) * sqrt(abs(λ)) * THZ
    W = unfold_weights(fcd, q, E)
    vectors ? (f, W, E) : (f, W)
end

function unfold_weights(fcd, q, E)
    N = size(fcd.R, 1)
    # W_m(q) = (1/N_cell) Σ_κα |Σ_l e^{iq·δ_lκ} e_m(lκα)|²   (id = 5c + κ)．位置ゲージの D(K = q) の固有ベクトル
    # (実際の位置 x の位相 e^{iq·x} が除いてある) を，理想位置 x⁰ = x − δ での平面波 e^{iq·x⁰} に射影した重み
    # (Boykin & Klimeck, PRB 71, 115215 の式 (10)–(13)．緩和構造でも和則 Σ_G W(K+G) = 1 と q → q + G の周期性が厳密)．
    nc = N ÷ 5
    δq = (fcd.R .- sc_ideal(fcd.R, fcd.L)) * q         # q·δ_i
    ph0 = kron(cis.(δq), ones(3))                      # e^{iq·δ_i} を自由度 (i, α) ごとに
    W = zeros(3N)
    for κ in 1:5, α in 1:3
        rows = [3(5c + κ - 1) + α for c in 0:nc-1]
        W .+= vec(abs2.(sum(ph0[rows] .* E[rows, :], dims = 1)))
    end
    W ./ nc
end

# ----------------------------------------------------------------------------- k の広がり (モードごとの診断)
# Allen, Berlijn, Casavant, Soler, PRB 87, 085322 (2013) の式 (7)–(8) と Sec. IV C の k̄，δk．
# スーパーセルの波数 K で D(K) を 1 回対角化し，各モード m を K に折り返される基本セルの nc = n³ 個の
# k = K + G (G = スーパーセルの逆格子，基本セルの逆格子を法として異なるもの) すべてに振り分ける:
#   W_m(K + G) = (1/nc) Σ_κα |Σ_l e^{−iG·x⁰_lκ} e^{iK·δ_lκ} e_m(lκα)|²   (x⁰ = 理想位置，δ = x − x⁰)
# 位置ゲージでは D(K + G) = U† D(K) U (U = diag e^{iG·x_i}) なので，これは sc_modes(K + G) の W と同じもの
# (経路の図と同じ定義．射影は Boykin & Klimeck, PRB 71, 115215 の式 (10)–(13) と同じく理想位置で取る)．
#   Wsum = Σ_G W_m(K+G)   … 論文の和則 (式 8)．緩和した構造でも厳密に 1
#   Nk   = Wsum² / Σ_G W²  … k 空間の参加数．1 = 純粋な Bloch 波，nc = k 空間で一様 (実空間で局在)
#   Ns   = Nk を |h| の殻 (Γ, X, M, R, … 等価な k の星をまとめたもの) で数えたもの．星の中の混ざり
#          (論文の 1 次元での ±k の定在波に当たる．規則配列では等価な X どうしが実際に混ざる) を数えない
#   k̄, δk                … |h| (擬立方晶の 2π/a 単位，第 1 BZ に折り返す) の重み付き平均と標準偏差 (論文 Fig. 4, 7 の横棒)
#   hmax, Wmax           … 最も重みの大きい k とその重み
#   pRb                  … 質量で重み付けた固有ベクトルのうち Rb 原子に乗っている割合 (Σ_Rb,α |e|²)
# 縮退したモードの組 (|Δf| < degtol THz) では，組の中で k に合わせた基底に取り直してから上の量を出す (下のコメント)．
function kspread(fcd, img, latp_bohr, rbatoms; K = zeros(3), qdir = nothing, mode = "gonze", degtol = 1e-3)
    f, _, E = sc_modes(fcd, img, K; qdir = qdir, mode = mode, vectors = true)
    kspread_vectors(f, E, fcd.R, fcd.L, latp_bohr, rbatoms; K = K, degtol = degtol)
end

# 固有ベクトル E (列 = モード，質量重み付き) から．テストで縮退した組の基底を回せるように分けてある
function kspread_vectors(f, E, R, L, latp_bohr, rbatoms; K = zeros(3), degtol = 1e-3)
    N = size(R, 1); n = round(Int, cbrt(N ÷ 5)); nc = n^3
    B = 2π .* inv(L)                                     # 列 = スーパーセルの逆格子ベクトル
    Gs = [B * [c...] for c in cellindex(n)]              # (0..n−1)³: 基本セルの逆格子を法として異なる nc 個
    hs = map(Gs) do G
        h = latp_bohr * (K .+ G) ./ 2π                   # 基本セルの逆格子の分率 (擬立方晶の 2π/a)
        h .- round.(h)                                   # 第 1 BZ へ (境界 ±1/2 は |h| が同じなのでどちらでもよい)
    end
    # 射影の位相は理想位置 x⁰ で取る (Boykin & Klimeck の式 (10)–(13))．位置ゲージの e (e^{iK·x} を除いたもの) に
    # e^{iK·δ} (δ = x − x⁰) を掛けて理想位置のゲージに直してから，e^{−iG·x⁰} で各 k = K + G に振り分ける
    R0 = sc_ideal(R, L)
    E = kron(cis.((R .- R0) * K), ones(3)) .* E          # 原子ごとの位相 (|e|² を使う pRb は変わらない)
    Ps = [[cis(-dot(G, R0[i, :])) for G in Gs, i in [5c + κ for c in 0:nc-1]] for κ in 1:5]   # 各 nc × nc
    rows(κ, α) = [3(5c + κ - 1) + α for c in 0:nc-1]
    # 縮退した組 (|Δf| < degtol THz)
    o = sortperm(f); groups = Vector{Vector{Int}}(); g0 = 1
    for i in 2:3N+1
        (i > 3N || f[o[i]] - f[o[i-1]] > degtol) && (i - g0 > 1 && push!(groups, o[g0:i-1]); g0 = i)
    end
    # 組の中の基底は任意なので，k に合わせた基底に取り直す: M_k = (組に制限した k への射影，d×d) として
    # Σ_k c_k M_k (c_k = 1, 2, …, nc) を対角化する．各モードが 1 つの k に乗る基底があれば (M_k が可換なら) それが選ばれ，
    # 等価な k の星で縮退しているだけのモードは Nk = 1 になる．元の基底にはよらない
    if !isempty(groups)
        for grp in groups
            d = length(grp); H = zeros(ComplexF64, d, d)
            for κ in 1:5, α in 1:3
                A = Ps[κ] * E[rows(κ, α), grp]           # nc × d
                for k in 1:nc
                    H .+= k .* (A[k, :] * A[k, :]')     # (A[k,:] は列ベクトル) → ⟨i|P_k|j⟩ の複素共役，固有ベクトルの共役で戻す
                end
            end
            U = eigen(Hermitian((H + H') / 2)).vectors
            E[:, grp] = E[:, grp] * conj.(U)
        end
    end
    Wk = zeros(nc, 3N)
    for κ in 1:5, α in 1:3
        Wk .+= abs2.(Ps[κ] * E[rows(κ, α), :])
    end
    Wk ./= nc
    a = norm.(hs)
    Wsum = vec(sum(Wk, dims = 1))
    Nk = Wsum .^ 2 ./ vec(sum(abs2, Wk, dims = 1))
    shells = unique(round.(a; digits = 6))                # |h| の殻 (Γ, X, M, R, …)
    S = [round(a[ig]; digits = 6) == sh for sh in shells, ig in 1:nc]   # 殻 × k
    Ws = S * Wk
    Ns = Wsum .^ 2 ./ vec(sum(abs2, Ws, dims = 1))
    kbar = vec(a' * Wk) ./ Wsum
    dk = sqrt.(max.(vec((a .^ 2)' * Wk) ./ Wsum .- kbar .^ 2, 0.0))
    imax = [argmax(view(Wk, :, m)) for m in 1:3N]
    rbrows = isempty(rbatoms) ? Int[] : reduce(vcat, [3(i - 1) .+ (1:3) for i in rbatoms])
    pRb = isempty(rbrows) ? zeros(3N) : vec(sum(abs2, E[rbrows, :], dims = 1))
    (; f, Wk, hs, Wsum, Nk, kbar, dk, hmax = hs[imax], Wmax = [Wk[imax[m], m] for m in 1:3N], pRb, groups, Ns)
end

# ----------------------------------------------------------------------------- 規則配列の基本セル
# Rb 配置の並進群 ts (rb_translations) で原子を軌道に分け，各軌道で一様な (位置ゲージで) 変位の基底 P (3N × 3N_prim)．
# 位置ゲージの D(K = q) は ts の並進と可換なので，P' D(q) P が基本セル (N_prim = N / |ts| 原子) の波数 q の動的行列
# (固有値は D(q) の固有値の一部．ほかは q + G (G = 基本セルの逆格子 ∖ スーパーセルの逆格子) の基本セルの分枝)
function prim_projector(n, ts)
    ci = cellindex(n); idx = Dict(c => k - 1 for (k, c) in enumerate(ci))
    reps = Int[]; seen = falses(n^3)
    for (k, c) in enumerate(ci)
        seen[k] && continue
        push!(reps, k - 1)
        for t in ts; seen[idx[mod.(c .+ t, n)] + 1] = true; end
    end
    length(reps) * length(ts) == n^3 || error("prim_projector: translations do not form a group")
    P = zeros(15n^3, 15length(reps)); w = 1 / sqrt(length(ts))
    for (r, c0) in enumerate(reps), κ in 1:5, α in 1:3
        col = 15(r - 1) + 3(κ - 1) + α
        for t in ts
            j = 5idx[mod.(ci[c0+1] .+ t, n)] + κ
            P[3(j-1)+α, col] = w
        end
    end
    P, reps
end

function unfold_path(fcd, img, path, dens, latp_bohr; mode = "gonze", P = nothing)
    pts, ticks = pathpoints(path; dens = dens)
    Linvp = inv(latp_bohr)
    out = Vector{Tuple{Float64,Vector{Float64},Vector{Float64},Vector{Float64},Vector{Float64}}}(undef, length(pts))
    t = time()
    for (k, (x, h, dirh, _)) in enumerate(pts)
        q = 2π .* (Linvp * h)
        qd = 2π .* (Linvp * dirh)                         # 非解析項の向き = 区間の向き
        D = sc_dynmat(fcd, img, q; qdir = qd, mode = mode)
        λ, E = eigen(Hermitian((D + D') / 2))
        f = @. sign(λ) * sqrt(abs(λ)) * THZ
        W = unfold_weights(fcd, q, E)
        fp = if P === nothing
            Float64[]
        else
            Dp = P' * D * P; λp = eigvals(Hermitian((Dp + Dp') / 2))
            @. sign(λp) * sqrt(abs(λp)) * THZ
        end
        out[k] = (x, h, f, W, fp)
        k == 1 && (@printf("    1 点目 %.0f s → 全 %d 点で約 %.0f s\n", time() - t, length(pts), (time() - t) * length(pts)); flush(stdout))
    end
    out, ticks
end

# ----------------------------------------------------------------------------- main
function main_sc(args)
    o = parse_cli_sc(args)
    pot = FMD.loadpotential(o.pot)
    mkpath(o.out)
    rbcells = o.order != "" ? order_rb(o.n, o.order) : o.period > 0 ? ordered_rb(o.n, o.period) : choose_rb(o.n, o.x, o.seed)
    ts = rb_translations(o.n, rbcells)
    P = length(ts) > 1 ? first(prim_projector(o.n, ts)) : nothing
    P === nothing || @printf("Rb 配置の並進 %d 個 → 基本セル %d 単位胞 (%d 原子，%d 分枝) の分散も出す\n",
                             length(ts), o.n^3 ÷ length(ts), 5o.n^3 ÷ length(ts), 15o.n^3 ÷ length(ts))
    species = species_list(o.n, rbcells)
    nrb = length(rbcells)
    @printf("%d×%d×%d，Rb %d / A サイト %d (x = %.4f)，seed %d，Rb のセル (n1,n2,n3): %s\n", o.n, o.n, o.n, nrb, o.n^3,
            nrb / o.n^3, o.seed, join((string(cellindex(o.n)[c+1]) for c in rbcells), " ")); flush(stdout)
    check_all_phases(o, species)
    for ph in o.phases
        dir = joinpath(o.out, ph); mkpath(dir)
        println("== ", ph, " (", PHASES[ph].name, ")"); flush(stdout)
        jls = joinpath(dir, "fc.jls")
        meta = (; n = o.n, x = o.x, seed = o.seed, period = o.period, order = o.order, rbcells, ref = abspath(o.ref), delta = o.delta, pot = abspath(o.pot),
                cell = read(joinpath(o.ref, ph, "cell.txt"), String))                    # 参照の単位胞そのもの (再計算されたら検出)
        ph in o.reuse && !isfile(jls) && error("--reuse $ph: $jls not found (drop $ph from --reuse to compute it)")
        fc = if ph in o.reuse
            println("  ", jls, " を再利用")
            fc = deserialize(jls)
            haskey(fc, :meta) || error("$jls has no metadata (made by an older version); recompute without --reuse")
            haskey(fc, :tviol) || error("$jls was made before Φ and Z* were averaged over the Rb-ordering translations (Issue #20); recompute without --reuse")
            for k in (:n, :x, :seed, :period, :order, :rbcells, :ref, :delta, :pot, :cell)
                get(fc.meta, k, k == :period ? 0 : k == :order ? "" : nothing) == getfield(meta, k) || error("--reuse: $jls was made with a different $k" * (k == :cell ? " (cell.txt changed)" : " ($(getfield(fc.meta, k)) ≠ $(getfield(meta, k)))"))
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
            res, ticks = unfold_path(fcd, img, path, o.dens, latp_bohr; P)
            open(joinpath(dir, "unfolded_$(PATHFILE[path]).tsv"), "w") do io
                println(io, "# unfolded 0 K harmonic phonons along $path; q = (h,k,l) in 2π/a (pseudocubic); f in THz (negative = imaginary); W = weight on q (sum over modes = 15); only W > 1e-3")
                println(io, "iq\tx\th\tk\tl\tf\tW")
                for (k, (x, h, f, W, _)) in enumerate(res), mm in eachindex(f)
                    W[mm] > 1e-3 && @printf(io, "%d\t%.6f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\n", k, x, h..., f[mm], W[mm])
                end
            end
            if P !== nothing
                nb = size(P, 2)
                open(joinpath(dir, "prim_$(PATHFILE[path]).tsv"), "w") do io
                    println(io, "# 0 K harmonic phonons of the $(5o.n^3 ÷ length(ts))-atom primitive cell of the Rb ordering ($nb branches, no weights) along $path; q = (h,k,l) in 2π/a (pseudocubic); f in THz (negative = imaginary), ascending")
                    println(io, "iq\tx\th\tk\tl\t" * join(("f$b" for b in 1:nb), "\t"))
                    for (k, (x, h, _, _, fp)) in enumerate(res)
                        @printf(io, "%d\t%.6f\t%.4f\t%.4f\t%.4f\t%s\n", k, x, h..., join((@sprintf("%.4f", v) for v in fp), "\t"))
                    end
                end
            end
            # 高対称点: 重み > 0.3 の最も低いモード
            for (tx, lab) in ticks
                k = findfirst(r -> abs(r[1] - tx) < 1e-9, res)
                x, h, f, W, fp = res[k]
                idx = filter(mm -> W[mm] > 0.3, sortperm(f))
                push!(lines, @sprintf("%s %-4s (%s): 重み > 0.3 の低い 4 モード %s", PATHFILE[path], lab == "G" ? "Γ" : lab,
                                      join((@sprintf("%.3g", v) for v in h), ","),
                                      join((@sprintf("%.2f(W=%.2f)", f[mm], W[mm]) for mm in idx[1:min(4, end)]), " ")))
                isempty(fp) || push!(lines, @sprintf("%s %-4s 基本セル %d 分枝の低い 6 本 %s", PATHFILE[path], lab == "G" ? "Γ" : lab,
                                                     length(fp), join((@sprintf("%.2f", v) for v in fp[1:6]), " ")))
            end
        end
        # モードごとの k の広がり (スーパーセルの Γ = 基本セルの (0..n−1)³/n の k 点すべて)．非解析項は擬立方晶 x 方向
        rbatoms = [5c + 1 for c in rbcells]
        ks = kspread(fcd, img, latp_bohr, rbatoms; qdir = 2π .* (inv(latp_bohr) * [1.0, 0, 0]))
        open(joinpath(dir, "kspread_G.tsv"), "w") do io
            println(io, "# modes of the supercell at its Γ, spread over the $(o.n^3) primitive k = (0..n-1)^3/n (2π/a, pseudocubic, folded to the 1st BZ); NAC along pseudocubic x")
            println(io, "# Allen et al. PRB 87, 085322: Wsum = Σ_k W (= 1; projected at ideal positions, Boykin & Klimeck PRB 71, 115215), Nk = k-space participation (1 = Bloch, $(o.n^3) = uniform; degenerate modes in a k-adapted basis), Ns = participation over |h| shells, kbar/dk = weighted mean/rms of |h|; pRb = mass-weighted fraction on Rb ($(length(rbatoms)) of $(size(fc.R, 1)) atoms)")
            println(io, "m\tf\tWsum\tNk\tNs\tkbar\tdk\tWmax\th\tk\tl\tpRb")
            for m in eachindex(ks.f)
                @printf(io, "%d\t%.4f\t%.4f\t%.3f\t%.3f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.5f\n", m, ks.f[m], ks.Wsum[m], ks.Nk[m], ks.Ns[m],
                        ks.kbar[m], ks.dk[m], ks.Wmax[m], ks.hmax[m]..., ks.pRb[m])
            end
        end
        push!(lines, @sprintf("k の広がり (スーパーセルの Γ，%d 個の k): 和則 Σ_k W = %.4f ± %.4f (最小 %.4f)，k 空間の参加数 Nk 中央値 %.2f，|k| の殻で Ns 中央値 %.2f",
                              o.n^3, mean(ks.Wsum), std(ks.Wsum), minimum(ks.Wsum), median(ks.Nk), median(ks.Ns)))
        for m in filter(m -> abs(ks.f[m]) > 0.05, sortperm(ks.f))[1:min(end, 6)]   # 並進 3 モード (f ≈ 0) を除いた低い 6 モード
            push!(lines, @sprintf("  f %7.3f THz  Nk %6.2f  Ns %5.2f  k̄ %.3f ± %.3f  最大 W %.3f at (%s)  pRb %.4f", ks.f[m], ks.Nk[m], ks.Ns[m], ks.kbar[m],
                                  ks.dk[m], ks.Wmax[m], join((@sprintf("%.3g", v) for v in ks.hmax[m]), ","), ks.pRb[m]))
        end
        e = fc.einf
        push!(lines, @sprintf("ε∞ (xx yy zz yz xz xy) %.3f %.3f %.3f %.3f %.3f %.3f", e[1,1], e[2,2], e[3,3], e[2,3], e[1,3], e[1,2]))
        write(joinpath(dir, "summary.txt"), join(lines, "\n") * "\n")
        println(join(lines, "\n")); flush(stdout)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_sc(ARGS)   # include しただけでは走らない (テスト用)
