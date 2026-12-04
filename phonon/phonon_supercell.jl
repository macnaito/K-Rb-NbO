# 0 K 調和フォノン — A サイトをランダムに Rb で置換した (K₁₋ₓRbₓ)NbO₃ スーパーセル (全原子の有限変位法) と，
# 擬立方晶の基本セルの q へアンフォールドした分散．
#
#   julia -t 8 --project=env_mac phonon/phonon_supercell.jl --ref output_result/harmonic_0K_Rb0.00_n10
#         [--x 0.01] [--n 6] [--seed 1] [--phases cubic,tetra,ortho,rhombo] [--rcut 7.0] [--delta 0.01]
#         [--paths G-X-Mxy-G-Y-Myz-G-R] [--dens 40] [--out output_result/harmonic_sc_Rb0.01_n6_seed1] [--reuse tetra,...]
#
# phonon_harmonic.jl は「すべての単位胞が等価」を使って単位胞 0 の 5 原子だけを動かすが，Rb を置くと並進対称性が
# 壊れるので，スーパーセルの全原子 N を ±δ ずつ x,y,z に動かす (力の計算 6N 回)．
#
# 手順 (相ごと):
#   1. 純 KNbO₃ のその相の単位胞 (--ref/<phase>/cell.txt．phonon_harmonic.jl の出力) を n×n×n に並べ，
#      A サイト n³ 個のうち round(x·n³) 個を乱数 (seed) で Rb にする．セルは純 KNbO₃ のまま固定する．
#   2. 参照構造
#        cubic : 原子は理想位置のまま (緩和すると強誘電相へ落ちる．平均構造としての立方晶)．
#        tetra / ortho / rhombo: Rb から距離 rcut 以内の原子だけを FIRE で緩和し，それ以外は純 KNbO₃ の位置に固定する．
#          正方晶・斜方晶は q ≠ 0 にも不安定モードを持つ鞍点なので，全原子を動かすと相そのものが崩れる．
#          「平均構造はその相のまま，Rb のまわりだけ歪む」という定義にするための局所緩和．
#   3. 全原子の有限変位 → 力の定数 Φ (3N×3N)．対称化と音響総和則．linear_response! で ε∞ と原子ごとの Z*．
#   4. 経路上の各 q で，スーパーセルの動的行列 D(K = q) を作って対角化し，各モードを基本セルの q に射影した重み
#        W_m(q) = (1/N_cell) Σ_κα |Σ_l e_m(lκα)|²   (Σ_m W_m(q) = 15，純結晶なら q の 15 本だけが W = 1)
#      を付ける (アンフォールディング)．長距離の双極子–双極子項は phonon_harmonic.jl と同じ Gonze 法を，原子ごとの
#      Z* とスーパーセルの逆格子で組む (q → 0 の LO–TO 分裂を含む)．
#
# 出力 (<out>/<phase>/):
#   initial.xyz, structure.xyz   緩和前 (純 KNbO₃ の位置に Rb を置いたもの) と参照構造 (extxyz, id 付き)
#   relax.log                    局所緩和の履歴
#   fc.jls                       力の定数・Z*・ε∞ など (Serialization．--reuse でアンフォールドだけやり直せる)
#   unfolded_<path>.tsv          q ごとのモード (f THz, 重み W > 1e-3 のものだけ)
#   summary.txt                  Rb の位置，残留力・応力，高対称点の低い分枝
include(joinpath(@__DIR__, "phonon_harmonic.jl"))
using Random
using Serialization

function parse_cli_sc(args)
    o = Dict{String,String}("x" => "0.01", "n" => "6", "seed" => "1", "phases" => "cubic,tetra,ortho,rhombo",
                            "rcut" => "7.0", "delta" => "0.01", "paths" => "G-X-Mxy-G-Y-Myz-G-R", "dens" => "40",
                            "out" => "", "pot" => joinpath(@__DIR__, "..", "data", "ACEP.jld2"), "ref" => "", "reuse" => "")
    i = 1
    while i <= length(args)
        k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])")
        i < length(args) || error("option $(args[i]) needs a value")
        o[k] = args[i+1]; i += 2
    end
    x = parse(Float64, o["x"]); n = parse(Int, o["n"]); seed = parse(Int, o["seed"])
    r = (; x, n, seed, phases = split(o["phases"], ","), rcut = parse(Float64, o["rcut"]),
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
    r.delta > 0 && r.rcut >= 0 && r.dens >= 1 || error("--delta > 0, --rcut ≥ 0, --dens ≥ 1")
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

# 最小像の距離 (Å) で Rb から rcut 以内の原子
function near_rb(L, cart, species, rcut)
    Linv = inv(L); rb = findall(==("Rb"), species)
    map(eachindex(species)) do j
        any(rb) do i
            s = vec((cart[j, :] .- cart[i, :])' * Linv); s .-= round.(s)
            norm(vec(s' * L)) <= rcut
        end
    end
end

# 力の計算の準備 (FMD の内部 API．phonon_harmonic.jl と同じ使い方)
function setup_forces(xyz, pot, dir; cgtol)
    atoms0 = readatoms(xyz, pot)
    p = (; base_params(pot, dir)..., input = xyz, cgtol = cgtol)
    atoms, p, arrtyp, dom = FMD.Apps._setup_frame(atoms0, p, "phonon")
    fs, atoms = FMD.Apps.build_force_stack(atoms, p, arrtyp, dom)
    (; atoms, p, arrtyp, dom, fs)
end

# free の原子だけを FIRE (質量つき) で緩和する．他の原子は動かさない．位置・力は id 順で扱う．
function local_relax(xyz, pot, dir, free; ftol = 2e-5, maxsteps = 5000, logio = devnull)
    s = setup_forces(xyz, pot, dir; cgtol = 1e-7)
    atoms = s.atoms
    N = length(atoms); L = lat_bohr(atoms); Linv = inv(L)
    m = vec(byid(atoms, reshape(Array(atoms.arrays[:masses]), :, 1)))
    pos = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:pos])))          # 分率座標
    pos0 = copy(pos)
    v = zeros(N, 3)
    fs1 = 1 / UNITS[:fs]                                                   # 1 fs (a.u.)．md.jl と同じ (UNITS[:fs] = fs / a.u.)
    dt, dtmax, α, npos = 1.0fs1, 4.0fs1, 0.1, 0
    dmax = 0.1                                                             # 1 ステップの最大変位 (Bohr)
    for step in 0:maxsteps
        FMD.Apps.evaluate_forces!(atoms, s.fs, s.p)
        F = byid(atoms, Matrix{Float64}(Array(atoms.arrays[:forces])))
        fall = maximum(abs, F)
        F[.!free, :] .= 0
        fmax = maximum(abs, F)
        @printf(logio, "%5d  max|F|_free = %.3e  max|F|_all = %.3e eV/Å  dt = %.2f fs\n", step,
                fmax * UNITS[:eV] / BOHR, fall * UNITS[:eV] / BOHR, dt / fs1)
        if fmax < ftol
            @assert pos[.!free, :] == pos0[.!free, :]
            return (; pos, L, fmax, fall, steps = step)
        end
        P = sum(F .* v)                                                    # FIRE
        if P > 0
            v .= (1 - α) .* v .+ α .* norm(v) .* F ./ norm(F)
            npos += 1
            npos > 5 && (dt = min(1.1dt, dtmax); α *= 0.99)
        else
            v .= 0; dt /= 2; α = 0.1; npos = 0
        end
        v .+= dt .* F ./ m
        dr = dt .* v
        smax = maximum(norm.(eachrow(dr))); smax > dmax && (dr .*= dmax / smax)
        pos .+= dr * Linv
        atoms.arrays[:pos] .= pos[Array(atoms.arrays[:id]), :]
        atoms = FMD.Apps.rebuild_lists!(s.fs, atoms, s.p, s.arrtyp, s.dom)
    end
    error("局所緩和が $maxsteps ステップで収束しなかった")
end

function reference_structure(ph, o, pot, species, dir)
    latp, frac = read_cell(joinpath(o.ref, ph, "cell.txt"))
    L = o.n .* latp; cart = ideal_positions(latp, frac, o.n)
    write_xyz(joinpath(dir, "initial.xyz"), L, species, cart)
    xyz = joinpath(dir, "structure.xyz")
    if ph == "cubic" || !("Rb" in species)
        write_xyz(xyz, L, species, cart)
        return xyz, 0, 0
    end
    free = near_rb(L, cart, species, o.rcut)
    t = time()
    r = open(joinpath(dir, "relax.log"), "w") do io
        silent(() -> local_relax(joinpath(dir, "initial.xyz"), pot, dir, free; logio = io))
    end
    write_xyz(xyz, r.L .* BOHR, species, r.pos * r.L .* BOHR)
    @printf("  [%s] 局所緩和 (rcut %.1f Å，%d 原子) %d ステップ (%.0f s)：max|F| 動かした原子 %.1e，全原子 %.1e eV/Å\n",
            ph, o.rcut, count(free), r.steps, time() - t, r.fmax * UNITS[:eV] / BOHR, r.fall * UNITS[:eV] / BOHR)
    xyz, count(free), r.steps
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
    @printf("  有限変位 %d 回 (%.0f s)，音響総和則の破れ (補正前) max|ΣΦ| = %.2e Ha/Bohr²\n", 6N, time() - t, asr); flush(stdout)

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
    # W_m(q) = (1/N_cell) Σ_κα |Σ_l e_m(lκα)|²   (id = 5c + κ)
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
        nfree, nsteps = 0, 0
        fc = if ph in o.reuse && isfile(jls)
            println("  ", jls, " を再利用"); deserialize(jls)
        else
            xyz, nfree, nsteps = reference_structure(ph, o, pot, species, dir)
            fc = sc_force_constants(xyz, o, pot, dir)
            serialize(jls, fc); fc
        end
        img = sc_images(fc.R, fc.L)
        fcd = sc_gonze_split(fc)
        latp_bohr = fc.L ./ o.n
        lines = String[]
        push!(lines, @sprintf("# %s  %d×%d×%d，Rb %d / %d (x = %.4f)，seed %d，rcut %.1f Å", PHASES[ph].name, o.n, o.n, o.n,
                              nrb, o.n^3, nrb / o.n^3, o.seed, o.rcut))
        push!(lines, "# Rb のセル (n1,n2,n3): " * join((string(cellindex(o.n)[c+1]) for c in rbcells), " "))
        push!(lines, @sprintf("# 局所緩和した原子 %d (%d ステップ)．参照構造の残留力 max|F| = %.2e eV/Å，応力 (GPa, xx yy zz yz xz xy) %s",
                              nfree, nsteps, fc.F0max, join((@sprintf("%+.4f", v) for v in fc.stress), " ")))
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
