#!/usr/bin/env bash
# 从项目根目录运行。各方法独立训练，最终按 HRRL 末次课程统一评估。
set -euo pipefail
export HRRL_CONFIG=config_1p5_45_60.yaml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runs=runs/v1_1p5_45_60
for mode in hrrl rfl rpl; do
    dir="$runs/$mode/both/seed_0001"
    if [[ -f "$dir/checkpoints/final.pt" ]]; then
        echo "$mode 已完成，跳过训练"
        continue
    fi
    python -u train.py --mode "$mode" --scenario both --seed 1 --steps 1000000 \
        --device cuda --out "$dir"
done
python -u -m tools.compare_curriculum --runs "$runs" --out results/v1_1p5_45_60 --episodes 1800
