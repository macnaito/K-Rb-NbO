# 純 KNbO₃ (5 原子) の分散を，Rb の規則配列の基本セルへ折り返した分枝 (q と q + G，G = その配列の逆格子ベクトル) として書く．
# phonon_supercell.jl --order rocksalt の prim_<path>.tsv (30 本) と同じ数え方で比べるため．
#
#   (Mac では --project=env_mac．env_mac は ../FMD.jl を使い，MPI を同梱の MPICH_jll にした Mac 用環境)
#   julia -t 8 --project=<FMD の入った環境> phonon/pure_folded.jl --ref output_result/harmonic_0K_Rb0.00_n10 [--n 10] [--phases cubic]
#         [--order rocksalt]
# 出力: <ref>/folded_<order>_<path>.tsv (phase x h k l f1..f30)．q + G の 15 本と q の 15 本をまとめて昇順に並べたもの
include(joinpath(@__DIR__, "phonon_harmonic.jl"))

function main_folded(args)
    o = Dict("ref" => "", "n" => "10", "phases" => "cubic", "order" => "rocksalt", "delta" => "0.01",
             "pot" => joinpath(@__DIR__, "..", "data", "ACEP.jld2"))
    for i in 1:2:length(args); k = replace(args[i], "--" => ""); haskey(o, k) || error("unknown option $(args[i])"); o[k] = args[i+1]; end
    isempty(o["ref"]) && error("--ref is required")
    o["order"] == "rocksalt" || error("--order must be rocksalt")
    Gs = [[0.0, 0, 0], [0.5, 0.5, 0.5]]          # rocksalt の逆格子を擬立方晶の逆格子で割った剰余類の代表
    n = parse(Int, o["n"]); oo = (; n, delta = parse(Float64, o["delta"]))
    pot = FMD.loadpotential(o["pot"])
    res = Dict{Any,Any}()
    for ph in split(o["phases"], ",")
        latp, frac = read_cell(joinpath(o["ref"], ph, "cell.txt"))
        dir = mktempdir()
        fc = force_constants(latp, frac, oo, pot, dir)
        img = images(fc); fcd = gonze_split(fc, n)
        Linvp = inv(fc.Lsup ./ n)
        for path in PATHS
            pts, _ = pathpoints(path)
            F = zeros(length(pts), 15length(Gs))
            Threads.@threads for i in eachindex(pts)
                x, h, dirh, _ = pts[i]
                fs = Float64[]
                for G in Gs
                    hq = h .+ G
                    isG = norm(hq .- round.(hq)) < 1e-9        # 擬立方晶の逆格子点 (Γ と同等): 非解析項は区間の向き
                    isG && (hq = zeros(3))                      # 振動数は q → q + (擬立方晶の逆格子) で不変．cdd は q = 0 でだけ K+G=0 の項を足す
                    qc = 2π .* (Linvp * hq)
                    append!(fs, dynmat(fcd, img, qc, isG ? 2π .* (Linvp * dirh) : qc; mode = "gonze"))
                end
                F[i, :] .= sort(fs)
            end
            res[(ph, path)] = (pts, F)
        end
        println("[$ph] done")
    end
    for path in PATHS
        open(joinpath(o["ref"], "folded_$(o["order"])_$(PATHFILE[path]).tsv"), "w") do io
            println(io, "# pure KNbO3 folded onto the $(o["order"]) primitive cell: bands at q and q+(1/2,1/2,1/2), $(15length(Gs)) branches ascending; q in 2π/a (pseudocubic), f in THz; n = $n")
            println(io, "phase\tx\th\tk\tl\t", join(("f$i" for i in 1:15length(Gs)), "\t"))
            for ph in split(o["phases"], ",")
                pts, F = res[(ph, path)]
                for (i, p) in enumerate(pts)
                    println(io, ph, "\t", @sprintf("%.6f\t%.4f\t%.4f\t%.4f", p[1], p[2]...), "\t", join((@sprintf("%.4f", v) for v in F[i, :]), "\t"))
                end
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_folded(ARGS)
