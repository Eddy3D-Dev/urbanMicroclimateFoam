#!/bin/bash
#SBATCH -J umf-profile
#SBATCH -N 1 -n 8 --mem=64G
#SBATCH -t 03:00:00
#SBATCH -p ice-cpu
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/profile-%j.log
# Wall clock of every solve-phase step of a UMF case as Eddy3D runs it (8 ranks, CPU), and of the
# phases inside urbanMicroclimateFoam: what is worth moving to a GPU next.
set -uo pipefail
R=$HOME/scratch/gsf; C=${CASE:-umf-block}
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
cd $R/umf-src && ./Allwmake > $R/umf-allwmake.log 2>&1; echo "UMF Allwmake rc=$?"
W=$(mktemp -d /tmp/umfp.XXXXXX); cp -r $R/$C $W/case; cd $W/case
for r in air buildings terrain vegetation; do grep -m1 note constant/$r/polyMesh/owner 2>/dev/null | sed "s/^/$r /"; done
M="mpirun -np 8"
# Eddy3D runs radiation in the vegetation region when the case has one, else in air
RR=air; [ -d constant/vegetation ] && RR=vegetation
step() { n=$1; shift; s=$(date +%s.%N); bash -c "$*" > $n.txt 2>&1; rc=$?; e=$(date +%s.%N); printf "STEP %-28s rc=%d wall %8.1f s\n" $n $rc $(echo "$e - $s" | bc); }
step 18_decomposePar "decomposePar -allRegions -force"
for p in processor*; do for f in constant/*/*; do [ -f "$f" ] || continue; case "$f" in *polyMesh*|*triSurface*) continue;; esac; mkdir -p "$p/$(dirname "$f")"; cp -f "$f" "$p/$f"; done; done
step 19_faceAgglomerate "$M faceAgglomerate -region $RR -parallel"
[ -d constant/vegetation ] && step 20_calcLAI "$M calcLAI -region air -parallel"
step 21_viewFactorsGen "$M viewFactorsGen -region $RR -parallel"
step 22_solarRayTracingGen "$M solarRayTracingGen -region $RR -parallel"
for f in $(find . -path "*polyMesh/boundary"); do sed -e '/transformType/d' -e '/matchTolerance/d' -e '/method[[:space:]]*nearest;/d' -e '/sampleMode[[:space:]]*nearestPatchFace;/d' "$f" | sed '/type[[:space:]].*mapped.*;/a\        transformType   none;' | sed '/type[[:space:]].*mapped.*;/a\        matchTolerance  0.1;' > "$f.e3d" && cat "$f.e3d" > "$f"; rm -f "$f.e3d"; done
step 23_urbanMicroclimateFoam "$M urbanMicroclimateFoam -parallel"
echo "--- inside the solver"
grep -E "Total number of coarse faces|Total number of clusters|nCoarseFaces|rays" 21_viewFactorsGen.txt 22_solarRayTracingGen.txt | head -8 | cut -c1-160
grep -E "air region solution ended|Phase clock|^ExecutionTime|denseLU|FATAL" -A1 23_urbanMicroclimateFoam.txt | grep -v "^--" | head -40 | cut -c1-200
grep -c "Solving for Ts" 23_urbanMicroclimateFoam.txt
for n in 19_faceAgglomerate 20_calcLAI 21_viewFactorsGen 22_solarRayTracingGen; do [ -f $n.txt ] && echo "== $n: $(tail -4 $n.txt | tr '\n' ' ' | cut -c1-220)"; done
mkdir -p $R/profile-out && cp *.txt $R/profile-out/
rm -rf $W
echo "DONE umf-profile"
