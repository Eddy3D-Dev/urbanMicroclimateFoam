/*---------------------------------------------------------------------------*\
    LU factorisation of the dense radiosity matrices (viewFactorSky,
    directAndDiffuse). The factorisation is the only cubic step of the
    radiation solve, so it runs on a GPU where _LIB/gpuLU was built and a card
    is present, and with OpenFOAM's LUDecompose everywhere else. Either way the
    result is what LUBacksubstitute expects.
    UMF_GPU_LU=0 in the environment keeps it on the CPU.
\*---------------------------------------------------------------------------*/
#ifndef denseLU_H
#define denseLU_H

#include "scalarMatrices.H"

namespace Foam
{
    //- Returns true if the GPU did it
    bool denseLUDecompose(scalarSquareMatrix&, labelList& pivotIndices);
}

#endif
