# phonon_harmonic.jl のテスト．リポジトリ直下で
#   julia --project=<FMD の入った環境> test/test_phonon_harmonic.jl
#   (Mac: julia -t 4 --project=env_mac test/test_phonon_harmonic.jl)
# 小さいスーパーセル (n = 2, 3) で，理論的に成り立つべき等式・等価性を確かめる．
using Test
using LinearAlgebra

cd(joinpath(@__DIR__, ".."))
include(joinpath(@__DIR__, "..", "phonon", "phonon_harmonic.jl"))

const POT = FMD.loadpotential(joinpath(@__DIR__, "..", "data", "ACEP.jld2"))
const TMP = mktempdir()

# q = (h,k,l) (2π/a 単位) の振動数 (THz, 昇順)
function freqs(fc, img, h; qdir = nothing, mode = "false")
    Linvp = inv(fc.Lsup ./ round(Int, cbrt(fc.ncell)))
    qc = 2π .* (Linvp * Float64.(h))
    qd = qdir === nothing ? nothing : 2π .* (Linvp * Float64.(qdir))
    dynmat(fc, img, qc, norm(h) < 1e-12 ? qd : qc; mode = mode)
end

opts(n) = (; parse_cli(["--n", string(n), "--out", TMP])..., delta = 0.01)

function make_fc(latp, frac, n, tag)
    dir = joinpath(TMP, "$(tag)_n$n"); mkpath(dir)
    fc = force_constants(latp, frac, opts(n), POT, dir)
    (; fc, img = images(fc), gz = gonze_split(fc, n))
end

const HCOM2 = [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0.5, 0.5]]  # n = 2 で整合する q

@testset "phonon_harmonic.jl" begin
    @testset "CLI の検証" begin
        @test_throws ErrorException parse_cli(["--nac", "gonz"])
        @test_throws ErrorException parse_cli(["--phases", "cubic,tetragonal"])
        @test_throws ErrorException parse_cli(["--n", "1"])
        @test_throws ErrorException parse_cli(["--delta", "0"])
        @test_throws ErrorException parse_cli(["--xrb", "1.5"])
        @test_throws ErrorException parse_cli(["--foo", "1"])
        o = parse_cli(["--phases", "cubic,rhombo", "--nac", "wang", "--n", "4"])
        @test o.phases == ["cubic", "rhombo"] && o.nac == "wang" && o.n == 4
    end

    @testset "symmetrize は相の対称性を課し，すでに対称な構造は動かさない" begin
        L = [3.97 0.01 0; 0.0 3.96 0; 0 0 4.06]
        f = BASIS_FRAC .+ 0.004 .* [0.3 -0.2 1.0; 0.1 0.2 2.0; -0.4 0.5 -1.0; 0.2 -0.1 -1.3; 0.3 0.3 -0.7]
        Ls, fs = symmetrize("tetra", L, f)
        @test Ls[1, 1] == Ls[2, 2] && Ls[1, 2] == 0
        d = (fs .- BASIS_FRAC) * Ls
        @test all(d[:, 1:2] .== 0) && d[4, 3] ≈ d[5, 3]
        @test all(symmetrize("tetra", Ls, fs) .≈ (Ls, fs))
        Lo, fo = symmetrize("ortho", L, f)
        @test all(symmetrize("ortho", Lo, fo) .≈ (Lo, fo))
        @test symmetrize("rhombo", L, f) == (L, f)
    end

    # ---- 立方晶: 緩和 (n = 2) → 力の定数 (n = 2, 3)
    o2 = (; opts(2)..., phases = ["cubic"], reuse = [""])
    dcub = joinpath(TMP, "relax_cubic"); mkpath(dcub)
    latc, fracc = relax_phase("cubic", o2, POT, dcub)
    @testset "立方晶の 0 K 緩和" begin
        # 理想立方晶は単位胞 1 個で周期的なので，格子定数は n に依らない (n = 6 で 3.9841 Å)
        @test latc ≈ 3.9841 * I(3) atol = 2e-4
        @test fracc ≈ BASIS_FRAC atol = 1e-12
    end
    c2 = make_fc(latc, fracc, 2, "cubic")
    c3 = make_fc(latc, fracc, 3, "cubic")

    @testset "立方晶 Γ: 音響総和則，3 重縮退，n に依らない，n = 6 の過去の結果と一致" begin
        g2 = freqs(c2.fc, c2.img, [0, 0, 0])
        g3 = freqs(c3.fc, c3.img, [0, 0, 0])
        ac = sort(g2, by = abs)[1:3]
        # 並進 3 モードは 0．有限変位の Φ は厳密には対称でなく，dynmat の (D+D')/2 で総和則がわずかに崩れるので
        # ~0.002 THz (< 0.01 meV) 残る
        @test maximum(abs, ac) < 5e-3
        @test g2 ≈ g3 atol = 2e-3                           # Γ はどの n でも厳密 (差は有限変位の誤差だけ)
        for b in 1:3:15; @test maximum(g2[b:b+2]) - minimum(g2[b:b+2]) < 1e-6; end   # O_h: すべて 3 重縮退
        # 過去の n = 6, NAC なしの結果 (output_result/structures_0K_Rb0.00/nonac_n6): −5.78, 0, 5.61, 7.34, 14.50 THz
        @test g2[[1, 7, 10, 13]] ≈ [-5.78, 5.61, 7.34, 14.50] atol = 0.006
    end

    @testset "Gonze 法: 整合する q では素の力の定数と厳密に一致 (n = 2)" begin
        for h in HCOM2
            @test freqs(c2.gz, c2.img, h; mode = "gonze") ≈ freqs(c2.fc, c2.img, h) atol = 1e-6
        end
        # n = 3 で整合する q
        for h in ([1/3, 0, 0], [1/3, 1/3, 0], [1/3, 1/3, 1/3], [0, 0, 0])
            @test freqs(c3.gz, c3.img, h; mode = "gonze") ≈ freqs(c3.fc, c3.img, h) atol = 1e-6
        end
    end

    # (wang は q の向きで非解析項を足すので q → q+G で不変でない．それは方法の性質なので対象外)
    @testset "逆格子ベクトル分ずらした q で同じ振動数" begin
        for h in ([0.17, 0.31, -0.08], [0.5, 0.21, 0.4]), G in ([1, 0, 0], [0, -1, 1], [1, 1, 1]), mode in ("false", "gonze")
            fc = mode == "gonze" ? c2.gz : c2.fc
            @test freqs(fc, c2.img, h; mode) ≈ freqs(fc, c2.img, h .+ G; mode) atol = 1e-6
        end
    end

    @testset "立方晶の対称性: 等価な q で同じ振動数 (Gonze)" begin
        for h in ([0.3, 0, 0], [0.2, 0.2, 0], [0.13, 0.27, 0.41])
            f0 = freqs(c2.gz, c2.img, h; mode = "gonze")
            for p in ([2, 3, 1], [3, 1, 2], [2, 1, 3]), s in ([1, 1, 1], [-1, 1, 1], [1, -1, -1])
                @test freqs(c2.gz, c2.img, s .* h[p]; mode = "gonze") ≈ f0 atol = 1e-6
            end
        end
    end

    @testset "非解析項: Γ の値は q → 0 の極限と一致し，LO–TO 分裂を与える" begin
        for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1])
            gΓ = freqs(c2.gz, c2.img, [0, 0, 0]; qdir = d, mode = "gonze")
            gs = freqs(c2.gz, c2.img, 1e-4 .* normalize(Float64.(d)); mode = "gonze")
            op = abs.(gΓ) .> 0.05                            # 光学モード: 極限と厳密に一致
            @test gΓ[op] ≈ gs[op] atol = 1e-5
            @test maximum(abs, gs[.!op]) < 5e-3              # 音響: q = 1e-4 での線形分散分だけ 0 からずれる
            @test freqs(c2.fc, c2.img, [0, 0, 0]; qdir = d, mode = "wang") ≈ gΓ atol = 1e-6   # Γ では Wang と Gonze は同じ項
        end
        g0 = freqs(c2.gz, c2.img, [0, 0, 0]; mode = "gonze")
        gx = freqs(c2.gz, c2.img, [0, 0, 0]; qdir = [1, 0, 0], mode = "gonze")
        @test count(abs.(g0 .- gx) .> 0.1) >= 3             # LO が TO から分かれる (極性モード 4 組の LO)
        @test all(gx .>= g0 .- 1e-6)                         # 非解析項は半正定値 → 振動数は下がらない
        # 立方晶の Z* は対角・等方，総和則 0
        @test sum(c2.fc.Z, dims = 1) ≈ zeros(1, 3, 3) atol = 1e-10
        for κ in 1:2; @test c2.fc.Z[κ, :, :] ≈ c2.fc.Z[κ, 1, 1] * I(3) atol = 1e-6; end      # K, Nb: 等方
        for κ in 3:5; @test c2.fc.Z[κ, :, :] ≈ Diagonal(c2.fc.Z[κ, :, :]) atol = 1e-6; end   # O: 対角 (Z∥ ≠ Z⊥)
        @test c2.fc.einf ≈ c2.fc.einf[1, 1] * I(3) atol = 1e-6
    end

    # ---- 正方晶に歪めた構造 (未緩和; 力の定数の性質は平衡でなくても成り立つ)
    @testset "正方晶に歪めた構造 (n = 2)" begin
        L = [3.9695 0 0; 0 3.9695 0; 0 0 4.0612]
        f = copy(BASIS_FRAC); f[2, 3] += 0.012; f[3:5, 3] .-= 0.006
        L, f = symmetrize("tetra", L, f)
        t = make_fc(L, f, 2, "tetra")
        @test maximum(abs, sort(freqs(t.fc, t.img, [0, 0, 0]), by = abs)[1:3]) < 5e-3
        for h in HCOM2
            @test freqs(t.gz, t.img, h; mode = "gonze") ≈ freqs(t.fc, t.img, h) atol = 1e-6
        end
        @test t.fc.einf[1, 1] ≈ t.fc.einf[2, 2] atol = 1e-6
        @test abs(t.fc.einf[3, 3] - t.fc.einf[1, 1]) > 1e-3       # 異方的
        @test sum(t.fc.Z, dims = 1) ≈ zeros(1, 3, 3) atol = 1e-10
        for h in ([0.3, 0.1, 0.2], [0.2, 0, 0.4])
            @test freqs(t.gz, t.img, h; mode = "gonze") ≈ freqs(t.gz, t.img, [h[2], h[1], h[3]]; mode = "gonze") atol = 1e-6
            @test freqs(t.gz, t.img, h; mode = "gonze") ≈ freqs(t.gz, t.img, [-h[1], h[2], h[3]]; mode = "gonze") atol = 1e-6
        end
        # Γ の非解析項: z 方向と x 方向で LO が異なる (異方的)
        @test !isapprox(freqs(t.gz, t.img, [0, 0, 0]; qdir = [0, 0, 1], mode = "gonze"),
                        freqs(t.gz, t.img, [0, 0, 0]; qdir = [1, 0, 0], mode = "gonze"); atol = 1e-2)
    end

    # ---- 対称性の低い構造 (未緩和): Z* が非対称・τ が ½ 格子点からずれる → cdd の位相の符号・Z* の添字・4π/Ω を検出できる
    @testset "対称性の低い構造 (n = 2): Gonze の q+G 周期性と Lyddane–Sachs–Teller" begin
        L = [3.97 0 0; 0 4.0 0.03; 0 0.03 4.0]
        f = BASIS_FRAC .+ 0.003 .* [0 0 0; 1.0 2.3 1.4; -0.7 0.4 -1.1; 0.5 -1.2 -0.6; -0.9 -0.3 0.8]
        t = make_fc(L, f, 2, "lowsym")
        Z = t.fc.Z
        @test maximum(maximum(abs, Z[κ, :, :] - Z[κ, :, :]') for κ in 1:5) > 1e-2   # 非対称 (テストが転置を見分けられる)
        for h in ([0.17, 0.31, -0.08], [0.05, 0.02, 0.0]), G in ([1, 0, 0], [0, -1, 1], [1, 1, 1])
            @test freqs(t.gz, t.img, h; mode = "gonze") ≈ freqs(t.gz, t.img, h .+ G; mode = "gonze") atol = 1e-6
        end
        # LST: Π_opt ω_LO²(q̂) / Π_opt ω_TO² = q̂·ε₀·q̂ / q̂·ε∞·q̂．ε₀ は Γ の TO 固有ベクトル・Z*・質量から独立に組む
        m = t.fc.masses[1:5]; N = size(t.fc.R, 1)
        D = zeros(15, 15)
        for κ in 1:5, j in 1:N, α in 1:3, β in 1:3
            κ2 = (j - 1) % 5 + 1
            D[3(κ-1)+α, 3(κ2-1)+β] += t.fc.Φ[κ, α, j, β] / sqrt(m[κ] * m[κ2])
        end
        λ, U = eigen(Symmetric((D + D') / 2))
        opt = sortperm(abs.(λ))[4:end]                       # 音響 3 本を除く
        Ω = abs(det(t.fc.Lsup)) / t.fc.ncell
        S = [sum(Z[κ, α, β] * U[3(κ-1)+β, mm] / sqrt(m[κ]) for κ in 1:5, β in 1:3) for α in 1:3, mm in opt]   # P_α = Z_αβ u_β
        ε0 = t.fc.einf + 4π / Ω * sum(S[:, i] * S[:, i]' / λ[opt[i]] for i in eachindex(opt))
        λf(fv) = sign.(fv) .* (fv ./ THZ) .^ 2
        for d in ([1.0, 0, 0], [0, 1.0, 1.0], [1.0, -0.4, 0.7])
            q = normalize(d)
            fLO = freqs(t.gz, t.img, [0, 0, 0]; qdir = inv(t.fc.Lsup ./ 2) \ q, mode = "gonze")   # h ∝ Lp·q̂ → qc ∥ q̂
            fTO = freqs(t.gz, t.img, [0, 0, 0]; mode = "gonze")
            lo = λf(fLO); to = λf(fTO)
            r = prod(lo[sortperm(abs.(lo))[4:end]]) / prod(to[sortperm(abs.(to))[4:end]])
            @test r ≈ dot(q, ε0 * q) / dot(q, t.fc.einf * q) rtol = 1e-6
        end
    end

    @testset "main: 立方晶 n = 2 を最後まで (tsv, html, plot_dispersion.py)" begin
        out = joinpath(TMP, "main")
        main(["--phases", "cubic", "--n", "2", "--out", out])
        for p in ("path", "aniso", "cubic"); @test isfile(joinpath(out, "harmonic_$p.tsv")); end
        @test occursin("\"cubic\"", read(joinpath(out, "harmonic.html"), String))
        @test !occursin("__DATA__", read(joinpath(out, "harmonic.html"), String))
        rows = [split(l, "\t") for l in readlines(joinpath(out, "harmonic_path.tsv")) if startswith(l, "cubic\t")]
        @test length(rows) == length(pathpoints("G-X-Mxy-G-R-X")[1])
        # 1 行目は Γ (Γ→X 方向の非解析項つき)．テスト内で作った力の定数と一致
        fΓ = parse.(Float64, rows[1][6:end])
        @test fΓ ≈ freqs(c2.gz, c2.img, [0, 0, 0]; qdir = [1, 0, 0], mode = "gonze") atol = 2e-4
        png = joinpath(out, "cubic.png")
        run(`python3 phonon/plot_dispersion.py --phase cubic --path cubic --unit meV $out:test -o $png`)
        @test filesize(png) > 0
        # 未知の相は書き出さずにエラー
        @test_throws ErrorException main(["--phases", "cubic,foo", "--n", "2", "--out", joinpath(TMP, "bad")])
    end
end
