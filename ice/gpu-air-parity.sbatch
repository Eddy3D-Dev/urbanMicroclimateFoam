#!/bin/bash
#SBATCH -J umf-gpuair
#SBATCH -N 1 -c 8 --mem=32G
#SBATCH -t 01:30:00
#SBATCH -p ice-gpu --gres=gpu:1 -C "L40S|A40|A100-40GB|A100-80GB"
#SBATCH -q coe-ice
#SBATCH -A coa
#SBATCH -o /home/hice1/%u/scratch/gsf/gpuair-%j.log
# UMF's air loop on the GPU against the same loop on the CPU: same serial case, same binary,
# UMF_GPU_AIR 0/1.  One iteration first (a term-by-term check), then N iterations.
set -uo pipefail
R=$HOME/scratch/gsf
module load gcc/12.3.0 openmpi/4.1.5 cuda/12.6.1
set +u; source $R/OpenFOAM-14/etc/bashrc WM_MPLIB=SYSTEMOPENMPI; set -u
export AMGX_DIR=$R/amgx-install
# Own source copy and own install dirs: another job may be running the shared build
U=$R/user2; mkdir -p $U/bin $U/lib; export FOAM_USER_APPBIN=$U/bin FOAM_USER_LIBBIN=$U/lib
export PATH=$U/bin:$PATH LD_LIBRARY_PATH=$U/lib:$LD_LIBRARY_PATH
rsync -a --delete --exclude "platforms" --exclude "lnInclude" $R/umf-stage/ $R/umf-src2/
(cd $R/gpuSimpleFoam-fork && GS_CUDA_ARCH="80 86 89" ./Allwmake 2>&1 | grep -v "ptxas warning" | tail -5)
cd $R/umf-src2 && ./Allwmake > $R/umf-allwmake.log 2>&1; echo "UMF Allwmake rc=$?"; grep -E " error |Error " $R/umf-allwmake.log | head
# CASE=<folder under $R>: another case than the 12k-cell one, as Eddy3D writes it
W=$(mktemp -d /tmp/umf.XXXXXX); cp -r $R/${CASE:-umf-case} $W/prep; cd $W/prep; rm -rf 3600 postProcessing processor*
# TIGHT=1: every linear solve to 1e-11 on both sides, so what is left after ONE iteration is assembly
[ "${TIGHT:-0}" = 1 ] && sed -i -E -e 's/(relTol +)[0-9.eE+-]+/\10/' -e 's/(tolerance +)[0-9.eE+-]+/\11e-11/' system/air/fvSolution && grep -cE "tolerance +1e-11" system/air/fvSolution
# Eddy3D runs radiation in the vegetation region when the case has one, else in air
RR=air; [ -d constant/vegetation ] && RR=vegetation
faceAgglomerate -region $RR > 19.txt 2>&1 && { [ $RR = air ] || calcLAI -region air > 20.txt 2>&1; } && viewFactorsGen -region $RR > 21.txt 2>&1 && solarRayTracingGen -region $RR > 22.txt 2>&1; echo "prep rc=$?"
# the boundary-file edit Eddy3D's run script makes before the solver (the 12k case already has it)
[ -n "${CASE:-}" ] && for f in $(find . -path "*polyMesh/boundary"); do sed -e '/transformType/d' -e '/matchTolerance/d' -e '/method[[:space:]]*nearest;/d' -e '/sampleMode[[:space:]]*nearestPatchFace;/d' "$f" | sed '/type[[:space:]].*mapped.*;/a\        transformType   none;' | sed '/type[[:space:]].*mapped.*;/a\        matchTolerance  0.1;' > "$f.e3d" && cat "$f.e3d" > "$f"; rm -f "$f.e3d"; done
# PERM=1: the terrain exchanges moisture with the air (Eddy3D writes it impermeable on both sides): the
# permeable pair of conditions, brick in both terrain layers and a moist start (pc -1e5 Pa). A dry start
# (the case's -1e7) or one permeable layer over an impermeable one stops the SOLID solve on the CPU run
# too ("This is going to crash (pc)!", boundary pc 1e12: no conductivity to carry the wall flux).
# The case as it was is kept as $W/prepimp and run on the CPU after the compared runs: its w is uniform,
# so the permeable wall is also the first case in which the w equation has a gradient to solve.
# Ahead of CONV, so a converged start is this case's own (with CONV=2 the air's w gradient included).
if [ "${PERM:-0}" = 1 ]; then
    cp -r $W/prep $W/prepimp
    sed -i -E 's/uniform -[17]e\+?0?7;/uniform -1e5;/' $W/prep/0/terrain/pc; echo "pc entries set moist: $(grep -c 'uniform -1e5;' $W/prep/0/terrain/pc)"
    foamDictionary $W/prep/0/air/w -entry boundaryField/terrain/type -set "compressible::CFDHAMfluidMoistureCoupledMixed" > /dev/null
    foamDictionary $W/prep/0/terrain/pc -entry boundaryField/terrain_to_air/type -set "compressible::CFDHAMsolidMoistureCoupledMixed" > /dev/null
    sed -i 's/buildingMaterialModel[[:space:]]*Impermeable;/buildingMaterialModel Hamstad5Brick;/' $W/prep/constant/terrain/transportProperties
    grep -hE "CFDHAM.*Moisture" $W/prep/0/air/w $W/prep/0/terrain/pc | tr -s ' '; grep -E "name|buildingMaterialModel" $W/prep/constant/terrain/transportProperties | tr -s ' ' | paste -sd' ' -
fi
# CONV=1: start both from the CPU's converged air solution, so one iteration shows each side's
# own imbalance at a quiet state instead of a start-up transient
# CONV=2: the air fields only, so the walls keep the temperature that air solution was converged against
if [ "${CONV:-0}" != 0 ]; then
    cp -r $W/prep $W/conv; cd $W/conv
    UMF_GPU_AIR=0 urbanMicroclimateFoam > log.txt 2>&1; echo "converged start rc=$? $(grep 'air region solution ended' log.txt)"
    for r in $(ls 3600); do [ -d 3600/$r ] && [ -d $W/prep/0/$r ] && { [ "$CONV" = 1 ] || [ $r = air ]; } && for f in 3600/$r/*; do [ -f $f ] && case $(basename $f) in *Mean) ;; *) cp $f $W/prep/0/$r/;; esac; done; done
fi
# G0=1: gravity off in the air for the compared runs (after the converged start), to tell the
# buoyancy and gh terms from the energy equation's own
[ "${G0:-0}" = 1 ] && sed -i -E 's/value +\(0 0 -9.81\)/value    (0 0 0)/' $W/prep/constant/air/g && grep value $W/prep/constant/air/g
# NOC=n: non-orthogonal pressure correctors of the compared runs (the case has 0)
[ -n "${NOC:-}" ] && sed -i -E "s/(nNonOrthogonalCorrectors +)[0-9]+/\\1$NOC/" $W/prep/system/air/fvSolution && grep nNonOrth $W/prep/system/air/fvSolution
# SRCINT=n: the GPU loop refreshes the grass and vegetation sources every n iterations (1 = as the CPU loop)
[ -n "${SRCINT:-}" ] && foamDictionary $W/prep/system/air/fvSolution -entry SIMPLE/gpuSourceInterval -set $SRCINT > /dev/null && grep gpuSourceInterval $W/prep/system/air/fvSolution
# PSET="key value": an entry of the pressure solver for the compared runs, e.g. "amgxSetupInterval 1"
# (the GPU loop then builds its multigrid hierarchy for every solve)
[ -n "${PSET:-}" ] && foamDictionary $W/prep/system/air/fvSolution -entry solvers/p_rgh/${PSET% *} -set ${PSET#* } > /dev/null && grep "${PSET% *}" $W/prep/system/air/fvSolution
# LAP=corrected|uncorrected: the diffusion scheme of the compared runs, in place of the case's limited 0.333
[ -n "${LAP:-}" ] && sed -i -E -e "s/(default +Gauss linear) limited 0.333;/\\1 $LAP;/" -e "s/(default +)limited 0.333;/\\1$LAP;/" $W/prep/system/air/fvSchemes && grep -E "default +(Gauss linear )?$LAP;" $W/prep/system/air/fvSchemes
run() { # name gpu iterations [start case, default prep]
    rm -rf $W/$1; cp -r ${4:-$W/prep} $W/$1; cd $W/$1
    sed -i -E "s/(maxFluidIteration +)[0-9]+/\1$3/" system/controlDict
    /usr/bin/time -f "$1 wall %e s" env UMF_AIR_DEBUG=1 UMF_GPU_AIR=$2 urbanMicroclimateFoam > log.txt 2>&1; echo "$1 rc=$?"
    grep -E "GPU air loop|air region solution ended|FATAL|Phase clock: air" -A2 log.txt | head -14
    grep "ExecutionTime" log.txt | tail -1
}
# SWITCH=1: the switch as Eddy3D writes and launches it, with nothing in the environment.
# $R/switch-gpu.fvSolution and switch-cpu.fvSolution are system/air/fvSolution of one build-campus config
# written twice, simulation.gpuAir true and false: they differ in "gpu yes;" / "gpu no;" alone.
# Eddy3D launches a GPU-marked case as "urbanMicroclimateFoam -gpuAir"; the runs without the GPU library
# show what a refusal looks like with the option (the run stops) and without it (the CPU loop runs).
if [ "${SWITCH:-0}" = 1 ]; then
    echo "=== switch"
    # Hidden means off EVERY folder of the library path: the first try swapped this job's folder alone, and the
    # solver loaded the copy in the default user folder (7700089: both "hidden" runs solved on the GPU).
    rsync -a --exclude libgpuSimple.so $U/lib/ $W/nolib/
    NOLIB=$W/nolib:$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | while read -r d; do [ -e "$d/libgpuSimple.so" ] || printf '%s\n' "$d"; done | paste -sd: -)
    sw() { # name gpu|cpu "solver options" [library path]
        rm -rf $W/$1; cp -r $W/prep $W/$1; cd $W/$1; cp $R/switch-$2.fvSolution system/air/fvSolution
        env -u UMF_GPU_AIR LD_LIBRARY_PATH="${4:-$LD_LIBRARY_PATH}" urbanMicroclimateFoam $3 > log.txt 2>&1; echo "$1 rc=$?"
        echo "$1: $(grep -c '^GPU:  Solving for p_rgh' log.txt) of $(grep -c 'Solving for p_rgh' log.txt) pressure solves on the GPU; $(grep -c 'air region solution ended' log.txt) air solutions ended"
        grep -hE "GPU air loop: [0-9]+ cells|GPU air loop not used|Running the air loop|Invalid option|FOAM FATAL|was given" log.txt | sort | uniq -c | cut -c1-200 | head -6
        [ -e 3600/air/T ] || echo "$1: no result written"
    }
    sw opt gpu -gpuAir; sw key gpu ""; sw off cpu ""
    sw key-nolib gpu "" "$NOLIB"; sw opt-nolib gpu -gpuAir "$NOLIB"
    echo "--- the key alone vs -gpuAir (one run, twice)"; python3 $R/umf-src2/ice/compare_fields.py $W/opt $W/key 3600 air U T p_rgh w k epsilon nut
    echo "--- GPU as Eddy3D launches it vs CPU"; python3 $R/umf-src2/ice/compare_fields.py $W/off $W/opt 3600 air U T p_rgh w k epsilon nut
    echo "--- CPU with the library hidden vs CPU with the key off"; python3 $R/umf-src2/ice/compare_fields.py $W/off $W/key-nolib 3600 air U T p_rgh w k epsilon nut
    mkdir -p $R/switch-out; for d in opt key off key-nolib opt-nolib; do cp $W/$d/log.txt $R/switch-out/$d.log; done
    rm -rf $W; echo "DONE umf-gpuair switch"; exit 0
fi
# SWEEP="10 1 ...": the GPU alone at these source-refresh intervals, to the last ITERS count, with no
# CPU run: which intervals survive, their iterations and air-loop time; each run's fields against the
# first run's. GS_DEBUG=1 adds the pressure solver's passes to the logs.
if [ -n "${SWEEP:-}" ]; then
    n=$(echo ${ITERS:-1 100} | awk '{print $NF}'); k=0; first=
    for i in $SWEEP; do
        k=$((k + 1)); d=sw${k}i$i; foamDictionary $W/prep/system/air/fvSolution -entry SIMPLE/gpuSourceInterval -set $i > /dev/null
        echo "--- sweep $k: gpuSourceInterval $i"; run $d 1 $n; echo "$d iterations run: $(grep -c 'Internal iteration number' $W/$d/log.txt)"
        if [ -d $W/$d/3600 ]; then
            [ -n "$first" ] && python3 $R/umf-src2/ice/compare_fields.py $first $W/$d 3600 air U T p_rgh w k epsilon nut
            [ -z "$first" ] && first=$W/$d
        fi
    done
    mkdir -p $R/gpuair-out && for d in $W/sw*; do cp $d/log.txt $R/gpuair-out/$(basename $d).log; done
    rm -rf $W; echo "DONE umf-gpuair"; exit 0
fi
for n in ${ITERS:-1 100}; do
    run cpu$n 0 $n; run gpu$n 1 $n
    echo "--- $n iteration(s): GPU vs CPU"; python3 $R/umf-src2/ice/compare_fields.py $W/cpu$n $W/gpu$n 3600 air U T p_rgh w k epsilon nut phi
    python3 $R/umf-src2/ice/bfdiff.py $W/cpu$n $W/gpu$n 3600 air nut T U k epsilon p_rgh
    grep -E "Solving for (Ux|Uy|Uz|e|p_rgh|w|k|epsilon)," $W/cpu$n/log.txt | head -8 | cut -c1-110
    grep -E "Solving for (Ux|Uy|Uz|e|p_rgh|w|k|epsilon)," $W/gpu$n/log.txt | head -8 | cut -c1-110
done
if [ "${PERM:-0}" = 1 ]; then
    n=$(echo ${ITERS:-1 100} | awk '{print $NF}'); run imp$n 0 $n $W/prepimp
    echo "--- $n iteration(s): terrain region, GPU vs CPU"; python3 $R/umf-src2/ice/compare_fields.py $W/cpu$n $W/gpu$n 3600 terrain Ts pc ws
    echo "--- $n iteration(s): CPU with the impermeable terrain vs CPU with the permeable one (has to differ)"
    python3 $R/umf-src2/ice/compare_fields.py $W/imp$n $W/cpu$n 3600 air w T U
fi
# CTL=1: the CPU against itself with symGaussSeidel in place of PBiCGStab, to the last ITERS count: the
# spread of the case at its own convergence criteria, which a GPU difference has to be read against
if [ "${CTL:-0}" = 1 ]; then
    n=$(echo ${ITERS:-1 100} | awk '{print $NF}'); cp -r $W/prep $W/prepc
    sed -i -E 's/solver( +)PBiCGStab;/solver\1smoothSolver; smoother symGaussSeidel;/' $W/prepc/system/air/fvSolution; grep -c symGaussSeidel $W/prepc/system/air/fvSolution
    run ctl$n 0 $n $W/prepc
    echo "--- $n iteration(s): CPU with symGaussSeidel vs CPU"; python3 $R/umf-src2/ice/compare_fields.py $W/cpu$n $W/ctl$n 3600 air U T p_rgh w k epsilon nut phi
fi
mkdir -p $R/gpuair-out && cp $W/*/log.txt $R/gpuair-out/ 2>/dev/null; for d in $W/cpu* $W/gpu*; do cp $d/log.txt $R/gpuair-out/$(basename $d).log; done
# KEEP=1: leave the compared cases (the first with cell centres) for a per-cell look at the differences
[ "${KEEP:-0}" = 1 ] && { (cd $W/cpu1 && postProcess -func writeCellCentres -region air -latestTime > /dev/null 2>&1); K=$R/${KEEPDIR:-gpuair-keep}; rm -rf $K; mkdir -p $K; cp -r $W/cpu[0-9]* $W/gpu[0-9]* $K/; }
rm -rf $W
echo "DONE umf-gpuair"
