#include "umfGpuLU.h"
#include <cuda_runtime_api.h>
#include <cusolverDn.h>
#include <stdio.h>

/* cuSOLVER is column-major, OpenFOAM's SquareMatrix row-major */
static void transpose(double* a, int n)
{
    for (int i = 0; i < n; i++)
    {
        for (int j = i + 1; j < n; j++)
        {
            const double t = a[(size_t)i*n + j];
            a[(size_t)i*n + j] = a[(size_t)j*n + i];
            a[(size_t)j*n + i] = t;
        }
    }
}

int umfGpuLU(double* a, int n, int* piv, char* err, int errLen)
{
    const size_t bytes = (size_t)n*n*sizeof(double);
    cusolverDnHandle_t h = NULL;
    double *dA = NULL, *dWork = NULL;
    int *dPiv = NULL, *dInfo = NULL;
    int lwork = 0, info = 0, rc = 1;
    const char* what = "cusolverDnCreate";

    /* shortcut: host transposes, 2-3 s at n = 20,000; move to the device if it shows in a profile */
    transpose(a, n);
    if (cusolverDnCreate(&h) != CUSOLVER_STATUS_SUCCESS) goto done;
    what = "cudaMalloc (matrix does not fit on the card?)";
    if (cudaMalloc((void**)&dA, bytes) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&dPiv, (size_t)n*sizeof(int)) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&dInfo, sizeof(int)) != cudaSuccess) goto done;
    what = "cudaMemcpy to device";
    if (cudaMemcpy(dA, a, bytes, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    what = "cusolverDnDgetrf_bufferSize";
    if (cusolverDnDgetrf_bufferSize(h, n, n, dA, n, &lwork) != CUSOLVER_STATUS_SUCCESS) goto done;
    what = "cudaMalloc (workspace)";
    if (cudaMalloc((void**)&dWork, (size_t)lwork*sizeof(double)) != cudaSuccess) goto done;
    what = "cusolverDnDgetrf";
    if (cusolverDnDgetrf(h, n, n, dA, n, dWork, dPiv, dInfo) != CUSOLVER_STATUS_SUCCESS) goto done;
    what = "cudaMemcpy to host";
    if (cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    what = "getrf: singular matrix";
    if (info != 0) goto done;
    what = "cudaMemcpy to host";
    if (cudaMemcpy(a, dA, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    if (cudaMemcpy(piv, dPiv, (size_t)n*sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    for (int i = 0; i < n; i++) piv[i] -= 1;   /* LAPACK pivots are 1-based */
    rc = 0;

done:
    if (rc) snprintf(err, errLen, "%s failed (info %d)", what, info);
    /* success: LU back to row-major; failure: the caller's matrix restored for its CPU fallback */
    transpose(a, n);
    cudaFree(dWork); cudaFree(dInfo); cudaFree(dPiv); cudaFree(dA);
    if (h) cusolverDnDestroy(h);
    return rc;
}
