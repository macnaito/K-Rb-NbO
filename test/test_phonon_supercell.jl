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
        for h in ([0.17, 0.31, -0.08], [0.25, 0.1, 0.0]), G in ([1, 0, 0], [0, -1, 1])
            fa, Wa = sc_modes(rcg, rci, qcart(Lp, h))
            fb, Wb = sc_modes(rcg, rci, qcart(Lp, h .+ G))
            @test fa ≈ fb atol = 1e-6
            @test Wa ≈ Wb atol = 1e-6                                     # 理想位置なので重みも周期的
        end
    end

    # ---- 局所緩和
    @testset "局所緩和" begin
        # 純粋な立方晶 (理想位置) は力 0 → 何も動かない
        d0 = joinpath(TMP, "relax_pure"); mkpath(d0); x0 = joinpath(d0, "s.xyz")
        write_xyz(x0, 2a * Matrix(1.0I, 3, 3), species_list(2, Int[]), ideal_positions(a * Matrix(1.0I, 3, 3), BASIS_FRAC, 2))
        r0 = local_relax(x0, POT, d0, trues(40))
        @test r0.steps == 0 && r0.fall < 2e-5
        # 菱面体晶 (純 KNbO₃ の 2×2×2 で緩和) に Rb を 1 個
        o = (; parse_cli(["--n", "2", "--out", TMP])..., reuse = [""])
        dr = joinpath(TMP, "rh"); mkpath(dr)
        latp, frac = relax_phase("rhombo", o, POT, dr)
        d1 = joinpath(TMP, "relax_rb"); mkpath(d1); x1 = joinpath(d1, "s.xyz")
        L = 2 .* latp; cart = ideal_positions(latp, frac, 2)
        write_xyz(x1, L, sp, cart)
        # 全原子を自由にすると FMD の relax! (セル固定) と同じ極小に着く
        rall = local_relax(x1, POT, d1, trues(40))
        at = readatoms(x1, POT)
        p = (; base_params(POT, d1)..., input = x1, cell_dof = :none, ftol = 2e-5, cgtol = 1e-7, maxsteps = 4000,
             output_interval = 10^6)
        at, conv = silent(() -> FMD.Apps.relax!(at, p))
        @test conv
        cart_fmd = byid(at, Matrix{Float64}(Array(at.arrays[:pos]))) * lat_bohr(at) .* BOHR
        dcart = rall.pos * rall.L .* BOHR .- cart_fmd
        dcart .-= mean(dcart, dims = 1)                                  # 全体の並進は任意
        @test maximum(abs, dcart) < 2e-3                                 # Å
        @test maximum(abs, rall.pos * rall.L .* BOHR .- cart) > 1e-3     # Rb のまわりは実際に動いた
        # rcut で選んだ原子だけ動き，他は 1 ビットも動かない
        free = near_rb(L, cart, sp, 3.0)
        @test 0 < count(free) < 40 && free[21]
        rl = local_relax(x1, POT, d1, free)
        dfix = rl.pos[.!free, :] .- (cart * inv(L))[.!free, :]; dfix .-= round.(dfix)   # FMD は分率座標を [0,1) に折り返す
        @test maximum(abs, dfix) < 1e-9          # xyz は Å で小数 10 桁 (分率で ~1e-11)．動いた原子は ~1e-3 Å
        @test rl.fmax < 2e-5
    end

    @testset "main_sc: 2×2×2，Rb 1 個，cubic と rhombo (tsv と plot_unfolded.py)" begin
        ref = joinpath(TMP, "ref_main")
        o = (; parse_cli(["--n", "2", "--out", ref])..., reuse = [""])
        for ph in ("cubic", "rhombo")
            d = joinpath(ref, ph); mkpath(d)
            latp, frac = relax_phase(ph, o, POT, d)
            open(io -> write_cell_head(io, "# test", latp, frac), joinpath(d, "cell.txt"), "w")
        end
        out = joinpath(TMP, "sc")
        main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic,rhombo", "--dens", "6", "--rcut", "4.0",
                 "--out", out])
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
        # --reuse でアンフォールドだけやり直せる
        main_sc(["--ref", ref, "--n", "2", "--x", "0.125", "--phases", "cubic", "--dens", "6", "--out", out, "--reuse", "cubic"])
        png = joinpath(out, "rhombo.png")
        run(`python3 phonon/plot_unfolded.py $out --phase rhombo --path aniso -o $png`)
        @test filesize(png) > 0
    end
end
