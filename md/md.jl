# (K,Rb)NbO₃ の NPT-MD (殻模型 + ACE)．熱浴 Nosé–Hoover，圧力浴 MTTK (Parrinello–Rahman 型の可変セル)．
#   julia --project=<FMD の入った環境> md/md.jl   (どこから実行してもよい．出力 out/ は実行したフォルダにできる)
#   Mac:  julia --project=env_mac md/md.jl   (env_mac は MPI を同梱の MPICH_jll にした Mac 用環境)
# input.xyz: 理想立方の 8×8×8 セル (2,560 原子)，A サイトの 51/512 (x ≈ 0.10) を乱択で Rb にしたもの
using FMD
using FMD: UNITS

pot = FMD.loadpotential(joinpath(@__DIR__, "..", "data", "ACEP.jld2"))

dt = 1.0/UNITS[:fs]   # 1 fs

params = (;
     pot...,
     output_dir = "out",
     input = joinpath(@__DIR__, "input0.xyz"),   # md/input.xyz
     backend = Sys.isapple() ? :cpu : :cuda,   # Mac には CUDA GPU が無いので :cpu
     pme_meshsize = 1.0,
     efield = [0.0, 0.0, 0.0],
     cgtol = 1e-6,
     cgmaxiter = 200,
     shell_extrap_order = 2,      # shell CG 初期値の外挿次数 k ∈ 0:4 (直近 k+1 点; 2 = 従来の3点外挿)
     skin = 0.2,
     timestep = dt,
     thermostat = :nh,
     tau_t = 100dt,
     barostat = :mttk,
     tau_p = 500dt,
     output_interval = 1000,
     nsteps = 10_000,
     target_stress = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
     target_temperature = 500.0,
     initial_temperature = 500.0,
)

params = (; FMD.default_params(Val(:NPTMD), params)..., params...)

FMD.app[:NPTMD](params)
