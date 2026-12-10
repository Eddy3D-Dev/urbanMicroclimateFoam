#include "denseLU.H"
#include "OSspecific.H"
#include "clockTime.H"

bool Foam::denseLUDecompose(scalarSquareMatrix& A, labelList& pivotIndices)
{
    typedef int (*gpuLUFn)(double*, int, int*, char*, int);
    const label n = A.m();
    pivotIndices.setSize(n);
    clockTime timer;

    if (sizeof(scalar) == sizeof(double) && getEnv("UMF_GPU_LU") != "0")
    {
        static void* lib = dlOpen("libumfGpuLU.so", false);
        if (lib && dlSymFound(lib, "umfGpuLU"))
        {
            gpuLUFn gpuLU = reinterpret_cast<gpuLUFn>(dlSym(lib, "umfGpuLU"));
            List<int> piv(n);
            char err[256] = "";
            if (gpuLU(reinterpret_cast<double*>(A.v()), int(n), piv.begin(), err, sizeof(err)) == 0)
            {
                forAll(piv, i)
                {
                    pivotIndices[i] = piv[i];
                }
                Info<< "denseLU: " << n << " x " << n << " factorised on the GPU in "
                    << timer.elapsedTime() << " s" << endl;
                return true;
            }
            Info<< "denseLU: GPU factorisation unavailable (" << err
                << "), using the CPU" << endl;
        }
    }

    LUDecompose(A, pivotIndices);
    Info<< "denseLU: " << n << " x " << n << " factorised on the CPU in "
        << timer.elapsedTime() << " s" << endl;
    return false;
}
