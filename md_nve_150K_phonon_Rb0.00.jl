# フォノン分散 (SED) 用の NVE-MD．KNbO₃ (Rb 0%) 8×8×8 (2,560 原子)，150 K．Rb 0.10 版 md_nve_150K_phonon.jl と同じ設定．
# 入力 input_nve_150K_Rb0.00.xyz = 150 K・0 GPa の NPT (CSVR + MTTK, 20 ps; output_result/out_150K_0GPa_relax_Rb0.00) の
#   step_40000.xyz の位置・速度・シェル変位 + 後半 10 ps (step 20001–40000) の平均セル
#   (python3 make_nve_input.py output_result/out_150K_0GPa_relax_Rb0.00 --avg-from 20000 -o input_nve_150K_Rb0.00.xyz)
#   Mac:  julia -t 4 --project=env_mac md_nve_150K_phonon_Rb0.00.jl
#
# サンプリング: 5 fs ごと (ナイキスト 100 THz ≫ 最高フォノン振動数 ~25 THz)，10 ps (周波数分解能 0.1 THz)．
# step_<n>.xyz 1 枚 ≈ 0.85 MB × 2,000 枚 ≈ 1.7 GB．
using FMD
using FMD: UNITS

pot = FMD.loadpotential("./ACEP.jld2")

fs = 1.0/UNITS[:fs]

params = (;
     pot...,
     output_dir = "output_result/out_nve_150K_phonon_Rb0.00",
     input = "input_nve_150K_Rb0.00.xyz",
     backend = Sys.isapple() ? :cpu : :cuda,   # Mac には CUDA GPU が無いので :cpu
     pme_meshsize = 1.0,
     efield = [0.0, 0.0, 0.0],
     cgtol = 4e-7,                # NVE スキャン (2026-11) の推奨値
     cgmaxiter = 200,
     shell_extrap_order = 3,      # NVE ではエネルギー drift ≈ 0 (k=2 は昇温する; 2026-11 の外挿次数スキャン)
     skin = 0.2,
     timestep = 0.5fs,
     thermostat = :none,          # NVE: 熱浴なし
     barostat = :none,            # NVE: セル固定 (入力の平均セル)
     output_interval = 10,        # 5 fs ごとに step_<n>.xyz (位置・速度)
     nsteps = 20_000,             # 10 ps
     initial_temperature = 0.0,   # 0 = 入力の速度をそのまま使う (> 0 だと乱数で上書きされる)
     target_temperature = 150.0,  # NVE では使われない (必須キーなので残す)
)

params = (; FMD.default_params(Val(:NPTMD), params)..., params...)

FMD.app[:NPTMD](params)
