#!/bin/bash
#SBATCH -J umf-rays
#SBATCH -N 1 -c 8 --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p ice-gpu --gres=gpu:1 -C nvidia-gpu
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/rays-%j.log
# Serial case (what a GPU run is): the ray-casting steps with the octree against the GPU, their
# output files compared, then one solver time step with one air iteration for the solid phase clock.
set -uo pipefail
R=$HOME/scratch/gsf; C=${CASE:-umf-block}
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
X=${SUF:-3}; U=$R/user$X; mkdir -p $U/bin $U/lib; export FOAM_USER_APPBIN=$U/bin FOAM_USER_LIBBIN=$U/lib
export PATH=$U/bin:$PATH LD_LIBRARY_PATH=$U/lib:$LD_LIBRARY_PATH
rsync -a --delete --exclude "platforms" --exclude "lnInclude" $R/umf-stage3/ $R/umf-src$X/
cd $R/umf-src$X && ./Allwmake > $R/umf-allwmake$X.log 2>&1; echo "UMF Allwmake rc=$?"; grep -E " error |Error |Built " $R/umf-allwmake$X.log | head
ls $U/lib | tr '\n' ' '; echo
W=$(mktemp -d /tmp/umfr.XXXXXX)
RR=air; [ -d $R/$C/constant/vegetation ] && RR=vegetation
step() { n=$1; shift; s=$(date +%s.%N); bash -c "$*" > $n.txt 2>&1; rc=$?; e=$(date +%s.%N); printf "STEP %-28s rc=%d wall %8.1f s\n" $n $rc $(echo "$e - $s" | bc); }
prep() { # name UMF_GPU_RAYS
    echo "=== $1 (UMF_GPU_RAYS=$2)"; cp -r $R/$C $W/$1; cd $W/$1; rm -rf processor* 3600; export UMF_GPU_RAYS=$2
    step 19_faceAgglomerate "faceAgglomerate -region $RR"
    [ -d constant/vegetation ] && step 20_calcLAI "calcLAI -region air"
    step 21_viewFactorsGen "${3:-viewFactorsGen} -region $RR"
    step 22_solarRayTracingGen "solarRayTracingGen -region $RR"
    grep -h "gpuRays" 20_calcLAI.txt 22_solarRayTracingGen.txt 2>/dev/null | awk '{k=$1" "$2; if ($2=="check:") {d+=$3; n+=$5} else if ($0 ~ /on the GPU/) {r+=$2; t+=$(NF-1); c++}} END {printf "gpuRays: %d calls, %d rays, %.2f s on the GPU; check: %d of %d differ\n", c, r, t, d, n}'
    grep -h "gpuRays: unavailable" *.txt | sort | uniq -c | head -3
}
prep cpu 0 $FOAM_APPBIN/viewFactorsGen   # control: OpenFOAM's own binary, octree
prep gpu 1; prep chk check
echo "--- output files, octree vs GPU"
cd $W; for f in $(cd cpu && find constant -newer system/controlDict -type f | grep -v polyMesh/boundary | sort); do
    if cmp -s cpu/$f gpu/$f; then echo "same    $f"; else echo "DIFFER  $f  ($(diff cpu/$f gpu/$f | grep -c '^<') lines)"; fi; done | sort | uniq -c -w6 | head -40
cd $W; for f in $(cd cpu && find constant -newer system/controlDict -type f | sort); do cmp -s cpu/$f gpu/$f || echo "DIFFER $f $(diff cpu/$f gpu/$f | grep -c '^<') lines"; done | head -20
echo "--- solver, one time step, one air iteration (serial, air on the CPU): solid equations CPU vs GPU"
cd $W/gpu
for f in $(find . -path "*polyMesh/boundary"); do sed -e '/transformType/d' -e '/matchTolerance/d' -e '/method[[:space:]]*nearest;/d' -e '/sampleMode[[:space:]]*nearestPatchFace;/d' "$f" | sed '/type[[:space:]].*mapped.*;/a\        transformType   none;' | sed '/type[[:space:]].*mapped.*;/a\        matchTolerance  0.1;' > "$f.e3d" && cat "$f.e3d" > "$f"; rm -f "$f.e3d"; done
sed -i -E "s/(maxFluidIteration +)[0-9]+/\11/" system/controlDict
for g in 0 1; do
    cp -r $W/gpu $W/s$g; cd $W/s$g
    step 23_umf_solid$g "UMF_GPU_AIR=0 UMF_GPU_SOLID=$g urbanMicroclimateFoam"
    grep -E "Phase clock: solid|gpuSolid|FATAL" -A1 23_umf_solid$g.txt | grep -v "^--" | head -12 | cut -c1-220
    grep -E "Solving for (pc|Ts)" 23_umf_solid$g.txt | sed "s/.*No Iterations //" | sort -n | uniq -c | sort -k2 -n | tail -4 | tr '\n' ';'; echo
    grep -c "Decreasing time step" 23_umf_solid$g.txt
done
for r in terrain buildings; do echo "-- $r"; python3 $R/umf-src$X/ice/compare_fields.py $W/s0 $W/s1 3600 $r Ts pc ws; done
for g in 0 1; do mkdir -p $R/rays-out/s$g; cp $W/s$g/*.txt $R/rays-out/s$g/; done
mkdir -p $R/rays-out; for d in cpu gpu chk; do mkdir -p $R/rays-out/$d; cp $W/$d/*.txt $R/rays-out/$d/; done
rm -rf $W
echo "DONE umf-rays"
