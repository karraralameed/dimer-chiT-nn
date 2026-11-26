#!/usr/bin/env bash
# Trains every ensemble member (4 spin models x 3 seeds), two at a time, skipping members
# that already exist. About 1 h on a 2-core CPU.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs models
run() { f="models/${1/\//-}_seed$2.npz"; [ -e "$f" ] || python scripts/train.py --model "$1" --seed "$2" > "logs/train_${1/\//-}_seed$2.log" 2>&1; }
for seed in 0 1 2; do
  run S1 $seed & run S1/2 $seed & wait
  run S3/2 $seed & run S5/2 $seed & wait
done
echo ALL_DONE > logs/train_all.done
