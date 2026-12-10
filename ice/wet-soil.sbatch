#!/bin/bash
#SBATCH -J umf-wet
#SBATCH -N 1 -c 8 --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p ice-gpu --gres=gpu:1 -C nvidia-gpu
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/wet-%j.log
# The moisture equation on the GPU against the CPU: the block case with the terrain turned into wet
# soil (Soil model, pc -1e4 Pa inside, -1e6 Pa at the bottom: drainage plus gravity), one time step,
# both forms of the equation.  Uses the binaries rays-solids.sbatch built (SUF).
set -uo pipefail
R=$HOME/scratch/gsf; C=${CASE:-umf-block}; X=${SUF:-5}
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
U=$R/user$X; export FOAM_USER_APPBIN=$U/bin FOAM_USER_LIBBIN=$U/lib
export PATH=$U/bin:$PATH LD_LIBRARY_PATH=$U/lib:$LD_LIBRARY_PATH
rsync -a --delete --exclude "platforms" --exclude "lnInclude" $R/umf-stage3/ $R/umf-src$X/
cd $R/umf-src$X && ./Allwmake > $R/umf-allwmake$X.log 2>&1; echo "UMF Allwmake rc=$?"; grep -E " error |Error " $R/umf-allwmake$X.log | head
W=$(mktemp -d /tmp/umfw.XXXXXX); cp -r $R/$C $W/prep; cd $W/prep; rm -rf processor* 3600
sed -i 's/buildingMaterialModel    Impermeable;/buildingMaterialModel    Soil;/' constant/terrain/transportProperties
sed -i -e 's/uniform -1e7;/uniform -1e4;/' -e 's/uniform -7e+07;/uniform -1e6;/' 0/terrain/pc
# SURF=evap: the terrain surface exchanges vapour with the air; SURF=rain: plus 5 mm/h of rain on it
if [ "${SURF:-none}" != none ]; then
    sed -i 's/CFDHAMsolidMoistureCoupledImpermeable/CFDHAMsolidMoistureCoupledMixed/' 0/terrain/pc
    python3 - "$SURF" <<'PY'
import re, sys
def block(path, patch, f):
    s = open(path).read(); m = re.search(r'\n\s*' + patch + r'\s*\{[^}]*\}', s)
    open(path, 'w').write(s[:m.start()] + f(m.group(0)) + s[m.end():])
block('0/air/w', 'terrain', lambda b: b.replace('CFDHAMfluidMoistureCoupledImpermeable', 'CFDHAMfluidMoistureCoupledMixed'))
if sys.argv[1] == 'rain': block('0/air/gcr', 'terrain', lambda b: b.replace('uniform 0', 'uniform 5'))
PY
    grep -A3 "^  terrain" 0/air/w 0/air/gcr | grep -E "type|value" | tr -s ' ' | tr '\n' ';'; echo
fi
grep -E "Model|uniform" constant/terrain/transportProperties 0/terrain/pc | tr -s ' ' | tr '\n' ';'; echo
RR=air; [ -d constant/vegetation ] && RR=vegetation
( faceAgglomerate -region $RR && { [ ! -d constant/vegetation ] || calcLAI -region air; } && viewFactorsGen -region $RR && solarRayTracingGen -region $RR ) > prep.txt 2>&1; echo "prep rc=$?"
for f in $(find . -path "*polyMesh/boundary"); do sed -e '/transformType/d' -e '/matchTolerance/d' -e '/method[[:space:]]*nearest;/d' -e '/sampleMode[[:space:]]*nearestPatchFace;/d' "$f" | sed '/type[[:space:]].*mapped.*;/a\        transformType   none;' | sed '/type[[:space:]].*mapped.*;/a\        matchTolerance  0.1;' > "$f.e3d" && cat "$f.e3d" > "$f"; rm -f "$f.e3d"; done
sed -i -E "s/(maxFluidIteration +)[0-9]+/\11/" system/controlDict
for form in ${FORMS:-pc-based mixed}; do
    for g in 0 1; do
        d=$W/$form-$g; cp -r $W/prep $d; cd $d
        sed -i -E "s/(pcEqnForm +)[a-zA-Z-]+/\1$form/" system/controlDict
        s=$(date +%s.%N); UMF_GPU_AIR=0 UMF_GPU_SOLID=$g urbanMicroclimateFoam > log.txt 2>&1; rc=$?
        printf "RUN %-9s gpu=%d rc=%d wall %6.1f s\n" $form $g $rc $(echo "$(date +%s.%N) - $s" | bc)
        grep -E "Phase clock: solid region terrain|Material clock|FATAL" -A1 log.txt | head -5 | cut -c1-220
        grep -E "valueFraction|Min/max pc|rain" log.txt | tail -2 | cut -c1-160
        echo "  sub-steps $(grep -c solidInternalTime log.txt), time-step decreases $(grep -c 'Decreasing time step' log.txt), Picard not converged $(grep -c "didn't converge" log.txt)"
        echo "  pc iterations: $(grep 'Solving for pc' log.txt | sed 's/.*No Iterations //' | sort -n | uniq -c | sort -k2 -n | tail -3 | tr '\n' ';')"
        grep "Time step continuity errors" log.txt | tail -1 | cut -c1-160
    done
    echo "-- $form: GPU vs CPU, terrain"; python3 $R/umf-src$X/ice/compare_fields.py $W/$form-0 $W/$form-1 3600 terrain Ts pc ws
done
echo "-- control, the two forms on the CPU against each other (shows what a real difference looks like)"
[ -d $W/mixed-0 ] && [ -d $W/pc-based-0 ] && python3 $R/umf-src$X/ice/compare_fields.py $W/pc-based-0 $W/mixed-0 3600 terrain Ts pc ws
echo "-- negative control: a laplacian scheme the GPU kernels do not implement must stay on the CPU"
d=$W/refuse; cp -r $W/prep $d; cd $d; sed -i 's/Gauss linear corrected/Gauss linear uncorrected/' system/terrain/fvSchemes
UMF_GPU_AIR=0 UMF_GPU_SOLID=1 urbanMicroclimateFoam > log.txt 2>&1; echo "rc=$?"; grep "gpuSolid: region" log.txt | sort | uniq -c | cut -c1-220
echo "-- and the unchanged case:"; grep -h "gpuSolid: region" $W/*-1/log.txt | sort | uniq -c | cut -c1-220
mkdir -p $R/wet-out; for d in $W/*-[01]; do cp $d/log.txt $R/wet-out/$(basename $d).log; done
rm -rf $W
echo "DONE umf-wet"
