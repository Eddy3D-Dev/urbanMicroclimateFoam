#!/bin/bash
#SBATCH -J umf-denselu
#SBATCH -N 1 -c 8 --mem=48G
#SBATCH -t 01:00:00
#SBATCH -p ice-gpu --gres=gpu:l40s:1
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/denselu-%j.log
# Builds _LIB/gpuLU + libsolarLoad + Test-denseLU and runs the test on a GPU, with a CPU control.
set -uo pipefail
R=$HOME/scratch/gsf
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
cd $R/umf-src/_LIB
gpuLU/Allwmake; echo "gpuLU rc=$?"
wmake libso solarLoadModel 2>&1 | tail -12; echo "solarLoad rc=${PIPESTATUS[0]}"
wmake gpuLU/test 2>&1 | tail -6; echo "test build rc=${PIPESTATUS[0]}"
run() { echo; echo "=== $*"; "$@"; echo "rc=$?"; }
run Test-denseLU 3154 gpu
run env UMF_GPU_LU=0 Test-denseLU 3154          # control: same answers on the CPU path
run env UMF_GPU_LU=0 Test-denseLU 3154 gpu      # negative control: must FAIL (GPU required, GPU off)
run Test-denseLU 8000 gpu
echo "DONE umf-denselu"
