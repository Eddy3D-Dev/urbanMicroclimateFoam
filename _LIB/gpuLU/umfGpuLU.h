/* LU factorisation of a dense matrix on one NVIDIA GPU (cuSOLVER getrf).
   Plain C, built only where CUDA is present, loaded at run time by
   _LIB/solarLoadModel/denseLU, so libsolarLoad itself never links CUDA. */
#ifndef umfGpuLU_H
#define umfGpuLU_H
#ifdef __cplusplus
extern "C" {
#endif
/* a: n*n, row-major, overwritten by L (unit diagonal) and U.
   piv: n row interchanges, 0-based, applied in order (row i <-> piv[i]),
   which is what OpenFOAM's LUBacksubstitute expects.
   Returns 0, or non-zero with the reason in err. */
int umfGpuLU(double* a, int n, int* piv, char* err, int errLen);
#ifdef __cplusplus
}
#endif
#endif
