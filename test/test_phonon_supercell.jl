# phonon_supercell.jl のテスト．リポジトリ直下で
#   julia -t 4 --project=env_mac test/test_phonon_supercell.jl
# 2×2×2 (40 原子) で，純結晶なら 5 原子版 (phonon_harmonic.jl) と一致すること，和則，局所緩和を確かめる．
using Test
using LinearAlgebra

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

    @testset "スーパーセルと整合する q では Gonze = 素の力の定数" begin
        Lp = lw.fsc.L ./ 2
        for h in ([0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5], [0, 0, 0])
            q = qcart(Lp, h)
            fa, Wa = sc_modes(lw.gsc, lw.imgsc, q; mode = "gonze")       # qdir なし (K+G = 0 の項を除く)
            fb, Wb = sc_modes(lw.fsc, lw.imgsc, q; mode = "false")
            @test fa ≈ fb atol = 1e-6
        end
    end

    # ---- Rb を 1 個 (8 個中) 置いた立方晶 (理想位置)
    sp = species_list(2, [4])                                            # id 21 = セル 4 の A サイト
    dcub = joinpath(TMP, "rbcubic"); mkpath(dcub)
    xyz = joinpath(dcub, "structure.xyz")
    a = 3.9841; write_xyz(xyz, 2a * Matrix(1.0I, 3, 3), sp, ideal_positions(a * Matrix(1.0I, 3, 3), BASIS_FRAC, 2))
    rc = sc_force_constants(xyz, O2, POT, dcub)
    rcg = sc_gonze_split(rc); rci = sc_images(rc.R, rc.L)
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
        end
        @test isfile(joinpath(out, "cubic", "fc.jls"))
        @test occursin("拘束つき緩和", read(joinpath(out, "rhombo", "summary.txt"), String))
        # --reuse でアンフォールドだけやり直せる．作ったときと条件 (seed など) が違えばエラー
        main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic", "--dens", "6", "--out", out, "--reuse", "cubic"])
        @test_throws ErrorException main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--seed", "2", "--phases", "cubic",
                                             "--dens", "6", "--out", out, "--reuse", "cubic"])
        png = joinpath(out, "rhombo.png")
        run(`python3 phonon/plot_unfolded.py $out --phase rhombo --path aniso -o $png`)
        @test filesize(png) > 0
    end
end
