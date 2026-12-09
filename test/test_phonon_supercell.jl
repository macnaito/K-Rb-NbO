# phonon_supercell.jl のテスト．リポジトリ直下で
#   julia -t 4 --project=env_mac test/test_phonon_supercell.jl
# 2×2×2 (40 原子) で，純結晶なら 5 原子版 (phonon_harmonic.jl) と一致すること，和則，局所緩和を確かめる．
using Test
using LinearAlgebra
using Random
using Serialization

cd(joinpath(@__DIR__, ".."))
include(joinpath(@__DIR__, "..", "phonon", "phonon_supercell.jl"))

const POT = FMD.loadpotential(joinpath(@__DIR__, "..", "data", "ACEP.jld2"))
const TMP = mktempdir()
const O2 = (; n = 2, delta = 0.01)

qcart(latp_bohr, h) = 2π .* (inv(latp_bohr) * Float64.(h))

# 純結晶の単位胞 (latp Å, frac) から: 5 原子版と全原子版の両方の力の定数
function both(latp, frac, tag; species = nothing)
    d5 = joinpath(TMP, "$(tag)_5"); mkpath(d5)
    f5 = force_constants(latp, frac, (; n = 2, delta = 0.01), POT, d5)
    dsc = joinpath(TMP, "$(tag)_sc"); mkpath(dsc)
    sp = species === nothing ? species_list(2, Int[]) : species
    xyz = joinpath(dsc, "structure.xyz")
    write_xyz(xyz, 2 .* latp, sp, ideal_positions(latp, frac, 2))
    fsc = sc_force_constants(xyz, O2, POT, dsc)
    (; f5, g5 = gonze_split(f5, 2), img5 = images(f5), fsc, gsc = sc_gonze_split(fsc), imgsc = sc_images(fsc.R, fsc.L))
end

# R3m (C3v: 軸の置換 6 個) を単位胞と基底に課す
function c3v(latp, frac)
    Ps = [Matrix(1.0I, 3, 3)[collect(p), :] for p in ((1, 2, 3), (2, 3, 1), (3, 1, 2), (1, 3, 2), (3, 2, 1), (2, 1, 3))]
    L = sum(P * latp * P' for P in Ps) / 6
    d = frac .- BASIS_FRAC; dn = zeros(5, 3)
    for P in Ps, k in 1:5
        o = mod.(P * BASIS_FRAC[k, :], 1.0); k2 = findfirst(i -> isapprox(o, BASIS_FRAC[i, :]), 1:5)
        dn[k2, :] .+= P * d[k, :] ./ 6
    end
    L, BASIS_FRAC .+ dn
end

const LOWSYM_L = [3.97 0 0; 0 4.0 0.03; 0 0.03 4.0]
const LOWSYM_F = BASIS_FRAC .+ 0.003 .* [0 0 0; 1.0 2.3 1.4; -0.7 0.4 -1.1; 0.5 -1.2 -0.6; -0.9 -0.3 0.8]

@testset "phonon_supercell.jl" begin
    @testset "CLI の検証" begin
        ref = joinpath(TMP, "ref"); mkpath(joinpath(ref, "cubic")); touch(joinpath(ref, "cubic", "cell.txt"))
        @test_throws ErrorException parse_cli_sc(["--phases", "cubic"])                       # --ref が無い
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "tetra"])          # cell.txt が無い
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--x", "0.001", "--n", "2"])  # Rb 0 個
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--paths", "G-X"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--reuse", "tetra"])
        o = parse_cli_sc(["--ref", ref, "--phases", "cubic"])
        @test o.n == 6 && o.x == 0.01 && round(Int, o.x * o.n^3) == 2
        @test choose_rb(6, 0.01, 1) == choose_rb(6, 0.01, 1) && length(choose_rb(6, 0.01, 1)) == 2
        sp = species_list(2, [3]); @test sp[16] == "Rb" && count(==("Rb"), sp) == 1 && count(==("K"), sp) == 7
    end

    # ---- 純結晶 (対称性の低い構造，Z* が非対称): 全原子版のアンフォールド = 5 原子版 (Gonze 込み)
    lw = both(LOWSYM_L, LOWSYM_F, "lowsym")
    @testset "純結晶: アンフォールドした分散が 5 原子版と一致 (Gonze 法込み)" begin
        @test lw.fsc.einf ≈ lw.f5.einf atol = 1e-8
        for κ in 1:5; @test lw.fsc.Z[κ, :, :] ≈ lw.f5.Z[κ, :, :] atol = 1e-6; end   # 単位胞 0 の原子 = id 1..5
        Lp = lw.fsc.L ./ 2
        for h in ([0.17, 0.31, -0.08], [0.05, 0.02, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.5], [0.3, 0.3, 0.0], [0.0, 0.0, 0.0])
            q = qcart(Lp, h)
            qd = norm(h) < 1e-12 ? qcart(Lp, [1.0, -0.4, 0.7]) : nothing
            f, W = sc_modes(lw.gsc, lw.imgsc, q; qdir = qd)
            @test sum(W) ≈ 15 rtol = 1e-10                              # Σ_m W_m(q) = 15
            @test all(-1e-12 .<= W .<= 1 + 1e-12)
            sel = W .> 0.5
            @test count(sel) == 15 && all(w -> w > 0.999 || w < 1e-3, W)   # 純結晶: q の 15 本だけが W = 1
            f5 = dynmat(lw.g5, lw.img5, q, norm(h) < 1e-12 ? qd : q; mode = "gonze")
            @test maximum(abs, sort(f[sel]) .- f5) < 3e-3          # 成分ごと (≈ はノルム)
            # 素の力の定数 (NAC なし) でも一致
            f0, W0 = sc_modes(lw.fsc, lw.imgsc, q; mode = "false")
            @test maximum(abs, sort(f0[W0 .> 0.5]) .- dynmat(lw.f5, lw.img5, q, nothing; mode = "false")) < 3e-3
        end
    end

    @testset "kspread: 純結晶は Nk = 1，和則 = 1，k は (0..n−1)³/n" begin
        Lp = lw.fsc.L ./ 2
        ks = kspread(lw.gsc, lw.imgsc, Lp, Int[]; qdir = qcart(Lp, [1.0, -0.4, 0.7]))
        @test size(ks.Wk) == (8, 120)
        @test all(h -> all(v -> isapprox(abs(v), 0.5; atol = 1e-12) || abs(v) < 1e-12, h), ks.hs)   # Γ, X, M, R
        @test maximum(abs, ks.Wsum .- 1) < 1e-10                    # 理想位置: 論文の式 (8) が厳密
        @test maximum(abs, ks.Nk .- 1) < 1e-6 && all(ks.Wmax .> 1 - 1e-6) && maximum(abs, ks.Ns .- 1) < 1e-6
        @test maximum(ks.dk) < 1e-3 && all(ks.pRb .== 0)
        @test vec(sum(ks.Wk, dims = 2)) ≈ fill(15.0, 8) rtol = 1e-10  # k ごとには Σ_m W = 15
    end

    @testset "スーパーセルと整合する q では Gonze = 素の力の定数" begin
        Lp = lw.fsc.L ./ 2
        for h in ([0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5], [0, 0, 0])
            q = qcart(Lp, h)
            fa, Wa = sc_modes(lw.gsc, lw.imgsc, q; mode = "gonze")       # qdir なし (K+G = 0 の項を除く)
            fb, Wb = sc_modes(lw.fsc, lw.imgsc, q; mode = "false")
            @test fa ≈ fb atol = 1e-6
        end
    end

    @testset "規則配列 (--period): ブロックだけ動かして並進で埋めた Φ = 全原子の有限変位" begin
        @test ordered_rb(6, 2) |> length == 27 && ordered_rb(2, 2) == [0] && ordered_rb(4, 2) == [0, 2, 8, 10, 32, 34, 40, 42]
        tm = translate_map(2, (1, 0, 0)); @test sort(tm) == 1:40 && tm[1] == 6 && tm[6] == 1
        ref = joinpath(TMP, "ref_period"); mkpath(joinpath(ref, "cubic")); touch(joinpath(ref, "cubic", "cell.txt"))
        o4 = parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "4", "--period", "2"])
        @test o4.x == 0.125 && o4.period == 2
        @test parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "4", "--period", "2", "--x", "0.125"]).x == 0.125
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "4", "--period", "2", "--x", "0.01"])  # 明示した --x と矛盾
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "6", "--period", "4"])
        # period 1 (全 A サイトが Rb) なら単位胞の 5 原子だけ動かす．対称性の低い構造で全原子版と比べる
        dp = joinpath(TMP, "period"); mkpath(dp)
        xyz = joinpath(dp, "structure.xyz")
        write_xyz(xyz, 2 .* LOWSYM_L, species_list(2, collect(0:7)), ideal_positions(LOWSYM_L, LOWSYM_F, 2))
        ff = sc_force_constants(xyz, O2, POT, dp)
        fb = sc_force_constants(xyz, (; O2..., period = 1), POT, dp)
        @test maximum(abs, fb.Φ .- ff.Φ) < 1e-5 * maximum(abs, ff.Φ)
        @test fb.Z ≈ ff.Z && fb.einf ≈ ff.einf
    end

    @testset "基本セルの分散 (prim_projector): 純結晶なら 5 原子版と一致" begin
        ts = rb_translations(2, Int[]); @test length(ts) == 8
        P, reps = prim_projector(2, ts); @test size(P) == (120, 15) && reps == [0]
        @test P' * P ≈ I
        Lp = lw.fsc.L ./ 2
        for h in ([0.17, 0.31, -0.08], [0.5, 0.5, 0.5], [0.3, 0.3, 0.0])
            q = qcart(Lp, h)
            D = sc_dynmat(lw.gsc, lw.imgsc, q)
            λ = eigvals(Hermitian(P' * D * P)); fp = @. sign(λ) * sqrt(abs(λ)) * THZ
            @test maximum(abs, fp .- dynmat(lw.g5, lw.img5, q, q; mode = "gonze")) < 3e-3
        end
    end

    @testset "rocksalt (x = 1/2): 並進 4 個，10 原子 30 分枝，D(q) の固有値の一部，R は Γ に折り返る" begin
        @test rocksalt_rb(2) == [0, 3, 5, 6]
        ts = rb_translations(2, rocksalt_rb(2)); @test sort(ts) == sort([(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
        @test length(rb_translations(2, [4])) == 1
        ref = joinpath(TMP, "ref_rs"); mkpath(joinpath(ref, "cubic")); touch(joinpath(ref, "cubic", "cell.txt"))
        ors = parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "rocksalt"])
        @test ors.x == 0.5 && ors.order == "rocksalt" && endswith(ors.out, "Rb0.500_n2_rocksalt")
        @test parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "rocksalt", "--x", "0.5"]).x == 0.5
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "rocksalt", "--x", "0.125"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "rocksalt", "--period", "2"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "3", "--order", "rocksalt"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "layer"])
        P, reps = prim_projector(2, ts); @test size(P) == (120, 30) && length(reps) == 2
        drs = joinpath(TMP, "rocksalt"); mkpath(drs)
        xyz = joinpath(drs, "structure.xyz")
        write_xyz(xyz, 2 .* LOWSYM_L, species_list(2, rocksalt_rb(2)), ideal_positions(LOWSYM_L, LOWSYM_F, 2))
        fr = sc_force_constants(xyz, O2, POT, drs); gr = sc_gonze_split(fr); ir = sc_images(fr.R, fr.L)
        Lp = fr.L ./ 2
        prim(h) = (D = sc_dynmat(gr, ir, qcart(Lp, h)); A = P' * D * P; λ = eigvals(Hermitian((A + A') / 2)); @. sign(λ) * sqrt(abs(λ)) * THZ)
        for h in ([0.17, 0.31, -0.08], [0.5, 0.0, 0.0], [0.3, 0.3, 0.0])
            D = sc_dynmat(gr, ir, qcart(Lp, h)); λs = eigvals(Hermitian((D + D') / 2)); fs = @. sign(λs) * sqrt(abs(λs)) * THZ
            fp = prim(h)
            @test length(fp) == 30 && all(v -> minimum(abs.(fs .- v)) < 1e-4, fp)
        end
        @test prim([0.5, 0.5, 0.5]) ≈ prim([0.0, 0.0, 0.0]) atol = 1e-4       # (½,½,½) は rocksalt の逆格子ベクトル
        @test prim([0.13, 0.4, -0.2]) ≈ prim([0.63, 0.9, 0.3]) atol = 1e-4
        # 構造が並進で不変でなければ (Φ を平均してはいけない) エラー
        R1 = copy(fr.R); R1[7, 2] += 1e-3
        @test_throws ErrorException sc_translation_perms(xyz, R1, fr.L, 2)
    end

    @testset "bcc (x = 1/4): Rb は (0,0,0) と (1,1,1)，並進 2 個，20 原子 60 分枝，M は Γ に折り返る" begin
        @test bcc_rb(2) == [0, 7]
        @test length(bcc_rb(4)) == 16 && all(c -> (a = cellindex(4)[c+1]; iseven(a[1] - a[2]) && iseven(a[2] - a[3])), bcc_rb(4))
        ts = rb_translations(2, bcc_rb(2)); @test sort(ts) == sort([(0, 0, 0), (1, 1, 1)])
        ref = joinpath(TMP, "ref_bcc"); mkpath(joinpath(ref, "cubic")); touch(joinpath(ref, "cubic", "cell.txt"))
        ob = parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "bcc"])
        @test ob.x == 0.25 && ob.order == "bcc" && endswith(ob.out, "Rb0.250_n2_bcc")
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "bcc", "--x", "0.5"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "3", "--order", "bcc"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--order", "bcc", "--period", "2"])
        P, _ = prim_projector(2, ts); @test size(P) == (120, 60)
        db = joinpath(TMP, "bcc"); mkpath(db)
        xyz = joinpath(db, "structure.xyz")
        write_xyz(xyz, 2 .* LOWSYM_L, species_list(2, bcc_rb(2)), ideal_positions(LOWSYM_L, LOWSYM_F, 2))
        fb = sc_force_constants(xyz, O2, POT, db); gb = sc_gonze_split(fb); ib = sc_images(fb.R, fb.L)
        Lp = fb.L ./ 2
        prim(h) = (D = sc_dynmat(gb, ib, qcart(Lp, h)); A = P' * D * P; λ = eigvals(Hermitian((A + A') / 2)); @. sign(λ) * sqrt(abs(λ)) * THZ)
        h = [0.17, 0.31, -0.08]
        D = sc_dynmat(gb, ib, qcart(Lp, h)); λs = eigvals(Hermitian((D + D') / 2)); fs = @. sign(λs) * sqrt(abs(λs)) * THZ
        @test all(v -> minimum(abs.(fs .- v)) < 1e-4, prim(h))
        @test prim([0.5, 0.5, 0.0]) ≈ prim([0.0, 0.0, 0.0]) atol = 1e-4       # (½,½,0) は bcc 配列の逆格子ベクトル
        @test prim([0.13, 0.4, -0.2]) ≈ prim([0.63, 0.4, 0.3]) atol = 1e-4    # (½,0,½) も
    end

    @testset "--block: 2×2×2 ブロックの Rb のセルを指定 (x = 3/8: 000,110,011 は Rb のない fcc 点 101 のまわりで全点群を保つ)" begin
        @test parse_block("000,110,011") == [(0, 0, 0), (1, 1, 0), (0, 1, 1)]
        @test_throws ErrorException parse_block("002")
        @test_throws ErrorException parse_block("000,000")
        @test parse_block(" 000, 110 ") == [(0, 0, 0), (1, 1, 0)]           # 空白は無視
        @test_throws ErrorException parse_block("00a")                       # 自前のエラー (ArgumentError でなく)
        @test block_rb(4, parse_block("000,111")) == bcc_rb(4)
        @test block_rb(4, parse_block("000,110,101,011")) == rocksalt_rb(4)
        ref = joinpath(TMP, "ref_block"); mkpath(joinpath(ref, "cubic")); touch(joinpath(ref, "cubic", "cell.txt"))
        ob = parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "6", "--block", "011,000,110"])
        @test ob.x == 0.375 && ob.order == "block000-011-110" && endswith(ob.out, "Rb0.375_n6_block000-011-110")
        @test order_rb(6, ob.order) == block_rb(6, [(0, 0, 0), (1, 1, 0), (0, 1, 1)])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "2", "--block", "000", "--order", "bcc"])
        @test_throws ErrorException parse_cli_sc(["--ref", ref, "--phases", "cubic", "--n", "3", "--block", "000"])
        rb = order_rb(2, ob.order); sp = species_list(2, rb)
        Lc = Matrix(4.0I, 3, 3); cart = ideal_positions(Lc, BASIS_FRAC, 2)
        for ph in ("cubic", "tetra", "ortho")
            @test length(unique(first.(config_ops(ph, 2 .* Lc, cart, sp)))) == length(site_ops(ph))
        end
        @test length(rb_translations(2, rb)) == 1
        # 点群を破る配置 (000,110 は cubic の O_h を保たない) は重い計算の前に check_phase_symmetry で止まる
        sp2 = species_list(2, order_rb(2, "block000-110"))
        @test_throws ErrorException check_phase_symmetry("cubic", 2 .* Lc, cart, sp2)
        @test length(check_phase_symmetry("rhombo", 2 .* Lc, cart, sp2)) > 0   # rhombo は判定しない
    end

    @testset "rocksalt n = 4: 2×2×2 ブロックから埋めた Φ を (1,1,0) 型の並進でも平均 → P'DP は厳密に D(q) の固有値の一部" begin
        n = 4; rb = rocksalt_rb(n); ts = rb_translations(n, rb)
        @test length(ts) == 32                                           # (1,1,0) 型を含む (2×2×2 の倍数だけなら 8)
        d4 = joinpath(TMP, "rocksalt4"); mkpath(d4)
        xyz = joinpath(d4, "structure.xyz")
        write_xyz(xyz, n .* LOWSYM_L, species_list(n, rb), ideal_positions(LOWSYM_L, LOWSYM_F, n))
        f4 = sc_force_constants(xyz, (; n, delta = 0.01, order = "rocksalt"), POT, d4)
        perms = sc_translation_perms(xyz, f4.R, f4.L, n); @test length(perms) == 32
        @test f4.tviol > 1e-10 * maximum(abs, f4.Φ)                      # 平均の前は破れている (ブロックの有限変位のノイズ，~4e-7 相対)
        @test sc_translation_violation(f4.Φ, perms) < 1e-12 * maximum(abs, f4.Φ)
        @test maximum(maximum(abs, f4.Z[p[3:3:end] .÷ 3, :, :] .- f4.Z) for p in perms) < 1e-12
        g4 = sc_gonze_split(f4); i4 = sc_images(f4.R, f4.L)
        P, reps = prim_projector(n, ts); @test size(P) == (960, 30) && length(reps) == 2
        Lp = f4.L ./ n
        for h in ([0.17, 0.31, -0.08], [0.5, 0.0, 0.0], [0.3, 0.3, 0.0], [0.25, 0.0, 0.25])
            D = sc_dynmat(g4, i4, qcart(Lp, h))
            A = P' * D * P
            @test maximum(abs, D * P .- P * A) < 1e-10 * maximum(abs, D)  # P の張る部分空間は D(q) で不変
            λs = eigvals(Hermitian((D + D') / 2)); λp = eigvals(Hermitian((A + A') / 2))
            @test all(v -> minimum(abs.(λs .- v)) < 1e-10 * maximum(abs, λs), λp)
        end
    end

    # ---- Rb を 1 個 (8 個中) 置いた立方晶 (理想位置)
    sp = species_list(2, [4])                                            # id 21 = セル 4 の A サイト
    dcub = joinpath(TMP, "rbcubic"); mkpath(dcub)
    xyz = joinpath(dcub, "structure.xyz")
    a = 3.9841; write_xyz(xyz, 2a * Matrix(1.0I, 3, 3), sp, ideal_positions(a * Matrix(1.0I, 3, 3), BASIS_FRAC, 2))
    rc = sc_force_constants(xyz, O2, POT, dcub)
    rcg = sc_gonze_split(rc); rci = sc_images(rc.R, rc.L)
    @testset "kspread: Rb 置換．D(K) から振り分けた W = sc_modes(K + G) の W" begin
        Lp = rc.L ./ 2
        K = qcart(Lp, [0.07, 0.11, -0.04])                               # 一般の K (縮退なし)
        ks = kspread(rcg, rci, Lp, [21]; K = K)
        @test maximum(abs, ks.Wsum .- 1) < 1e-10                        # 理想位置なので厳密
        B = 2π .* inv(rc.L)
        for (ig, c) in enumerate(cellindex(2))
            fq, Wq = sc_modes(rcg, rci, K .+ B * [c...])
            @test maximum(abs, fq .- ks.f) < 1e-8
            @test maximum(abs, Wq .- ks.Wk[ig, :]) < 1e-8
        end
        @test any(>(1.5), ks.Nk)                                         # 乱れで k に広がるモードがある
        @test sum(ks.pRb) ≈ 3 rtol = 1e-10                                 # Rb 1 原子の 3 自由度
        k0 = kspread(rcg, rci, Lp, [21]; qdir = qcart(Lp, [1, 0, 0]))   # スーパーセルの Γ (非解析項あり) でも和則
        @test maximum(abs, k0.Wsum .- 1) < 1e-10
        # 縮退した組の基底をランダムに回しても Nk, Ns, pRb は変わらない (k に合わせた基底に取り直すので)
        @test !isempty(k0.groups)
        f0, _, E0 = sc_modes(rcg, rci, zeros(3); qdir = qcart(Lp, [1, 0, 0]), vectors = true)
        E1 = copy(E0)
        for g in k0.groups
            E1[:, g] = E0[:, g] * Matrix(qr(randn(MersenneTwister(3), ComplexF64, length(g), length(g))).Q)
        end
        k1 = kspread_vectors(f0, E1, rc.R, rc.L, Lp, [21])
        @test maximum(abs, k1.Nk .- k0.Nk) < 1e-8 && maximum(abs, k1.Ns .- k0.Ns) < 1e-8 && maximum(abs, k1.pRb .- k0.pRb) < 1e-8
        @test all(k0.Ns .<= k0.Nk .+ 1e-10)                             # 殻でまとめると参加数は増えない
    end

    @testset "緩和した位置でも射影は理想位置 (Boykin & Klimeck): 和則・周期性が厳密" begin
        Lp = rc.L ./ 2
        δ = 0.04 .* randn(MersenneTwister(7), size(rc.R))                # 緩和を模した変位 (Bohr)
        @test sc_ideal(rc.R .+ δ, rc.L) ≈ rc.R                             # 理想位置に戻る
        rd = (; rc..., R = rc.R .+ δ); rdg = sc_gonze_split(rd); rdi = sc_images(rd.R, rd.L)
        K = qcart(Lp, [0.07, 0.11, -0.04])
        ks = kspread(rdg, rdi, Lp, [21]; K = K)
        @test maximum(abs, ks.Wsum .- 1) < 1e-10                        # 実際の位置で射影すると ~1e-2 ずれる
        B = 2π .* inv(rd.L)
        for (ig, c) in enumerate(cellindex(2))
            fq, Wq = sc_modes(rdg, rdi, K .+ B * [c...])
            @test maximum(abs, Wq .- ks.Wk[ig, :]) < 1e-8
        end
        for G in ([1, 0, 0], [0, -1, 1])                                  # 基本セルの逆格子で周期的
            _, Wa = sc_modes(rdg, rdi, K)
            _, Wb = sc_modes(rdg, rdi, K .+ qcart(Lp, G))
            @test Wa ≈ Wb atol = 1e-8
        end
    end

    @testset "Rb 置換: 和則・音響モード・周期性" begin
        Lp = rc.L ./ 2
        f, W = sc_modes(rcg, rci, zeros(3); qdir = qcart(Lp, [1, 0, 0]))
        @test maximum(abs, sort(f, by = abs)[1:3]) < 5e-3                # 並進 3 モード
        @test sum(W) ≈ 15 rtol = 1e-10
        @test any(w -> 0.05 < w < 0.95, W)                               # 乱れで重みが分かれる
        @test sum(abs, sum(rc.Z, dims = 1)) < 1e-8                       # Z* の総和則
        @test rc.masses[21] > 2 * rc.masses[1]                           # id 21 = セル 4 の A サイト = Rb
        # スーパーセルの逆格子点 (X, M, R) では K+G = 0 の項を経路方向の極限で足す → すぐ隣の q と連続
        for (h, d) in (([0.5, 0, 0], [1.0, 0, 0]), ([0.5, 0.5, 0], [1.0, 1.0, 0]), ([0.5, 0.5, 0.5], [0, 1.0, 1.0]))
            fa, _ = sc_modes(rcg, rci, qcart(Lp, h); qdir = qcart(Lp, d))
            fb, _ = sc_modes(rcg, rci, qcart(Lp, h .+ 1e-5 .* normalize(d)))
            @test maximum(abs, fa .- fb) < 2e-3
            f0, _ = sc_modes(rcg, rci, qcart(Lp, h))                     # 極限を足さないと不連続 (LO が分かれない)
            @test maximum(abs, f0 .- fb) > 0.05
        end
        for h in ([0.17, 0.31, -0.08], [0.25, 0.1, 0.0]), G in ([1, 0, 0], [0, -1, 1])
            fa, Wa = sc_modes(rcg, rci, qcart(Lp, h))
            fb, Wb = sc_modes(rcg, rci, qcart(Lp, h .+ G))
            @test fa ≈ fb atol = 1e-6
            @test Wa ≈ Wb atol = 1e-6                                     # 理想位置なので重みも周期的
        end
    end

    # ---- 拘束つき緩和
    @testset "FIRE と対称操作と拘束つき緩和" begin
        # 菱面体晶 (純 KNbO₃ の 2×2×2 で緩和し C3v を課す) に Rb を 1 個
        o = (; parse_cli(["--n", "2", "--out", TMP])..., reuse = [""])
        dr = joinpath(TMP, "rh"); mkpath(dr)
        lr, fr_ = relax_phase("rhombo", o, POT, dr)
        latp, frac = symmetrize_cell("rhombo", lr, fr_)
        # テスト側の独立な C3v (分率座標で平均) と同じ．symmetrize_cell はデカルトで平均するので，元の非対称の程度 (~1e-5) の 2 次だけ違う
        lc, fc_ = c3v(lr, fr_)
        @test maximum(abs, latp .- lc) < 1e-10 && maximum(abs, frac .- fc_) < 1e-5
        @test maximum(abs, lr .- latp) > 1e-5                            # relax_phase の rhombo は実際に少し非対称
        L = 2 .* latp; cart = ideal_positions(latp, frac, 2)
        d1 = joinpath(TMP, "relax_rb"); mkpath(d1); x1 = joinpath(d1, "s.xyz")
        write_xyz(x1, L, sp, cart)
        # FIRE (セル固定・拘束なし) は FMD の relax! と同じ極小に着く
        s1 = setup_forces(x1, POT, d1; cgtol = 1e-7)
        r1 = fire!(s1, cart * inv(L); maxsteps = 4000)
        @test r1.conv
        at = readatoms(x1, POT)
        p = (; base_params(POT, d1)..., input = x1, cell_dof = :none, ftol = 2e-5, cgtol = 1e-7, maxsteps = 4000,
             output_interval = 10^6)
        at, conv = silent(() -> FMD.Apps.relax!(at, p))
        @test conv
        cart_fmd = byid(at, Matrix{Float64}(Array(at.arrays[:pos]))) * lat_bohr(at) .* BOHR
        dd = r1.pos * L .- cart_fmd; dd .-= mean(dd, dims = 1)          # 全体の並進は任意
        @test maximum(abs, dd) < 2e-3                                    # Å
        # 純結晶の理想的な立方晶は力 0 → 0 ステップで止まる
        d0 = joinpath(TMP, "pure"); mkpath(d0); x0 = joinpath(d0, "s.xyz")
        write_xyz(x0, 2a * Matrix(1.0I, 3, 3), species_list(2, Int[]), ideal_positions(a * Matrix(1.0I, 3, 3), BASIS_FRAC, 2))
        r0 = fire!(setup_forces(x0, POT, d0; cgtol = 1e-7), ideal_positions(Matrix(1.0I, 3, 3), BASIS_FRAC, 2) ./ 2)
        @test r0.conv && r0.steps == 0

        # 対称操作: 点群 × (Rb を Rb に移す並進)．群になっていること
        ops = config_ops("rhombo", L, cart, sp)
        @test length(ops) == 6
        @test any(((S, mp),) -> S ≈ I && mp == 1:40, ops)
        for (S1, m1) in ops, (S2, m2) in ops                             # 積で閉じる
            @test any(((S, mp),) -> S ≈ S1 * S2 && mp == m1[m2], ops)
        end
        a3 = a * Matrix(1.0I, 3, 3); cc = ideal_positions(a3, BASIS_FRAC, 2)
        @test length(config_ops("cubic", 2a3, cc, species_list(2, [0, 7]))) == 96   # O_h × (半周期ずれた 2 個目の Rb への並進)
        @test length(config_ops("cubic", 2a3, cc, species_list(2, [0, 1]))) == 32   # [100] に半周期: x 軸を保つ D4h (16) × 入れ替え
        mkpath(joinpath(TMP, "te")); lt, ft = relax_phase("tetra", o, POT, joinpath(TMP, "te"))
        @test all(symmetrize_cell("tetra", lt, ft) .≈ (lt, ft))         # phonon_harmonic.jl の tetra はすでに対称
        @test all(symmetrize_cell("rhombo", latp, frac) .≈ (latp, frac)) # 冪等
        # Rb 3 個の一般の配置でも群になる (閉包)
        og = config_ops("cubic", 2a3, cc, species_list(2, [0, 1, 3]))
        @test 1 <= length(og) < 48
        for (S1, m1) in og, (S2, m2) in og
            @test any(((S, mp),) -> S ≈ S1 * S2 && mp == m1[m2], og)
        end
        @test length(config_ops("tetra", 2 .* lt, ideal_positions(lt, ft, 2), sp)) == 8
        # 対称化: 結果は対称で，もう一度かけても変わらない
        f0 = cart * inv(L); fr = f0 .+ 0.003 .* randn(40, 3)
        fs1 = symmetrize_positions(fr, f0, L, ops)
        @test relax_diagnostics(L, f0, fs1, sp, ops).symviol < 1e-12
        @test symmetrize_positions(fs1, f0, L, ops) ≈ fs1 atol = 1e-12

        # 鞍点相 (tetra) は，配置が相の点群をすべて保たないとエラー．rhombo (極小) はかまわない
        refg = joinpath(TMP, "ref_guard")
        for (ph, (l_, f_)) in (("tetra", (lt, ft)), ("rhombo", (latp, frac)))
            mkpath(joinpath(refg, ph)); open(io -> write_cell_head(io, "# test", l_, f_), joinpath(refg, ph, "cell.txt"), "w")
        end
        # 3×3×3 で Rb を (0,0,0) と (1,0,0) に: C4 回転はどんな並進と組んでも Rb を Rb に移さない (x 鏡映は入れ替えと組めば残る)
        og2 = parse_cli_sc(["--ref", refg, "--n", "3", "--x", "0.07", "--phases", "tetra,rhombo"])
        sp3 = species_list(3, [0, 1])
        dg_ = joinpath(TMP, "guard"); mkpath(dg_)
        @test 0 < length(unique(first.(config_ops("tetra", 3 .* lt, ideal_positions(lt, ft, 3), sp3)))) < 8
        @test_throws ErrorException reference_structure("tetra", og2, POT, sp3, dg_)
        _, relg = reference_structure("rhombo", og2, POT, sp3, dg_)       # rhombo (極小) は点群が欠けても緩和してよい
        @test relg.nops < 2 * 6 && relg.symviol < 1e-10

        # セル固定 (stol を大きく) なら，拘束つき緩和は拘束なしの FIRE と同じ (rhombo の極小は C3v を保つ)
        rc = constrained_relax("rhombo", L, cart, sp, POT, d1; stol = 1e9)
        @test rc.L == L && rc.outer == 1
        dd = rc.frac * L .- r1.pos * L; dd .-= round.(dd * inv(L)) * L; dd .-= mean(dd, dims = 1)
        @test maximum(abs, dd) < 2e-3
        # セルも緩和: 応力が消え，セルは菱面体晶のまま，対称性も保つ，エネルギーは下がる
        rf = constrained_relax("rhombo", L, cart, sp, POT, d1)
        @test abs(mean(rf.σ[1:3])) < 0.003 && abs(mean(rf.σ[4:6])) < 0.003          # rhombo のひずみ 2 成分への射影
        for P in site_ops("rhombo"); @test P * rf.L * P' ≈ rf.L atol = 1e-10; end
        @test relax_diagnostics(rf.L, rf.frac0, rf.frac, sp, ops).symviol < 1e-10
        @test rf.dE < 0 && rf.dE <= rc.dE + 1e-5                        # セルの分のエネルギー変化はごく小さい
        @test norm(rf.L[1, :]) > norm(L[1, :])                          # Rb で膨らむ

        # 立方晶 + Rb: O_h を保ったまま (Rb は動かない，分極 0) 緩和し，セルは立方晶のまま
        dcu = joinpath(TMP, "cu"); mkpath(dcu)
        sp2 = species_list(2, [0, 7])
        rcu = constrained_relax("cubic", 2a3, cc, sp2, POT, dcu)
        @test rcu.L ≈ rcu.L[1, 1] * I atol = 1e-10
        u = (rcu.frac .- rcu.frac0) * rcu.L
        @test maximum(abs, u[1, :]) < 1e-10                              # id 1 = セル 0 の Rb
        @test norm(sum(u[2:5:end, :], dims = 1)) < 1e-10                 # Nb の変位の和 = 0 (分極なし)
        @test maximum(norm.(eachrow(u))) > 1e-3                          # 実際に緩和した
    end

    @testset "main_sc: 2×2×2，Rb 1 個，cubic と rhombo (tsv と plot_unfolded.py)" begin
        ref = joinpath(TMP, "ref_main")
        o = (; parse_cli(["--n", "2", "--out", ref])..., reuse = [""])
        for ph in ("cubic", "rhombo")
            d = joinpath(ref, ph); mkpath(d)
            latp, frac = relax_phase(ph, o, POT, d)
            ph == "rhombo" && ((latp, frac) = c3v(latp, frac))
            open(io -> write_cell_head(io, "# test", latp, frac), joinpath(d, "cell.txt"), "w")
        end
        out = joinpath(TMP, "sc")
        main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic,rhombo", "--dens", "6", "--out", out])
        for ph in ("cubic", "rhombo")
            f = joinpath(out, ph, "unfolded_aniso.tsv")
            @test isfile(f) && isfile(joinpath(out, ph, "structure.xyz")) && isfile(joinpath(out, ph, "summary.txt"))
            rows = [split(l, "\t") for l in readlines(f) if !startswith(l, "#") && !startswith(l, "iq")]
            byq = Dict{Int,Float64}()
            for r in rows; byq[parse(Int, r[1])] = get(byq, parse(Int, r[1]), 0.0) + parse(Float64, r[7]); end
            @test length(byq) == length(pathpoints("G-X-Mxy-G-Y-Myz-G-R"; dens = 6)[1])
            @test all(v -> abs(v - 15) < 0.2, values(byq))                # W > 1e-3 だけ書くので 15 からわずかに欠ける
            kr = [split(l, "\t") for l in readlines(joinpath(out, ph, "kspread_G.tsv")) if !startswith(l, "#") && !startswith(l, "m")]
            @test length(kr) == 120
            ws = [parse(Float64, r[3]) for r in kr]
            @test length(kr[1]) == 12
            @test all(w -> abs(w - 1) < 0.05, ws)                           # 緩和した位置でも和則はほぼ 1
            @test occursin("k の広がり", read(joinpath(out, ph, "summary.txt"), String))
        end
        @test isfile(joinpath(out, "cubic", "fc.jls"))
        @test occursin("拘束つき緩和", read(joinpath(out, "rhombo", "summary.txt"), String))
        # --reuse でアンフォールドだけやり直せる．作ったときと条件 (seed など) が違えばエラー
        main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic", "--dens", "6", "--out", out, "--reuse", "cubic"])
        @test_throws ErrorException main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--seed", "2", "--phases", "cubic",
                                             "--dens", "6", "--out", out, "--reuse", "cubic"])
        @test_throws ErrorException main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic",   # fc.jls が無い
                                             "--dens", "6", "--out", joinpath(TMP, "sc_none"), "--reuse", "cubic"])
        # 並進で平均する前の版の fc.jls (tviol が無い) は --reuse で使わない
        fold = deserialize(joinpath(out, "cubic", "fc.jls"))
        outold = joinpath(TMP, "sc_old"); mkpath(joinpath(outold, "cubic"))
        serialize(joinpath(outold, "cubic", "fc.jls"), Base.structdiff(fold, NamedTuple{(:tviol,)}))
        @test_throws ErrorException main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic",
                                             "--dens", "6", "--out", outold, "--reuse", "cubic"])
        # rocksalt を拘束つき緩和から通す: 緩和した構造が並進 4 個で不変 (sc_translation_perms がエラーにならない)，prim の 30 分枝
        outrs = joinpath(TMP, "sc_rs")
        main_sc(["--ref", ref, "--n", "2", "--order", "rocksalt", "--phases", "rhombo", "--paths", "G-X-Mxy-G-R-X", "--dens", "4", "--farmax", "1", "--out", outrs])   # n = 2 は全原子が Rb の近傍
        frs = deserialize(joinpath(outrs, "rhombo", "fc.jls"))
        @test frs.meta.nops > 0 && frs.meta.umax > 1e-3                   # 実際に緩和した
        @test sc_translation_violation(frs.Φ, sc_translation_perms(joinpath(outrs, "rhombo", "structure.xyz"), frs.R, frs.L, 2)) <
              1e-12 * maximum(abs, frs.Φ)
        prow = [l for l in readlines(joinpath(outrs, "rhombo", "prim_$(PATHFILE["G-X-Mxy-G-R-X"]).tsv")) if !startswith(l, "#") && !startswith(l, "iq")]
        @test !isempty(prow) && all(r -> length(split(r, "\t")) == 5 + 30, prow)
        png = joinpath(out, "rhombo.png")
        run(`python3 phonon/plot_unfolded.py $out --phase rhombo --path aniso -o $png`)
        @test filesize(png) > 0
    end
end
