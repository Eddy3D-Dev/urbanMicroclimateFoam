/* One implicit diffusion equation of UMF's solid (heat and moisture) solve, assembled and solved
   on one NVIDIA GPU.  Built only where CUDA is present, loaded at run time by solid/gpuSolid.H.

   The equation, per cell of volume V, as OpenFOAM's pcEqn.H / TsEqn.H write it:

     cd (x - xOld)/dt = laplacian(gam, x) + laplacian(expGam, y) - div(kg kg2 gv.Sf) + src

   with linear face interpolation and Gauss "linear corrected" laplacians (non-orthogonal correction
   from the Gauss linear gradient of the start value).  Boundary conditions arrive as what OpenFOAM's
   patch fields already computed, so no boundary condition is re-implemented here. */
#ifndef umfGpuSolid_H
#define umfGpuSolid_H
#ifdef __cplusplus
extern "C" {
#endif

typedef struct
{
    int nCells, nInt, nBnd;       /* cells, internal faces, boundary faces */
    const int* own;               /* nInt */
    const int* nei;               /* nInt */
    const int* bndCell;           /* nBnd */
    const double* w;              /* nInt: weight of the owner in the face value */
    const double* delta;          /* nInt: nonOrthDeltaCoeffs */
    const double* corr;           /* 3 nInt: nonOrthCorrectionVectors */
    const double* Sf;             /* 3 (nInt + nBnd) */
    const double* magSf;          /* nInt + nBnd */
    const double* V;              /* nCells */
} umfSolidMesh;

typedef struct
{
    /* cell arrays (nCells) */
    const double* x;              /* start value of the unknown */
    const double* xOld;           /* value the time derivative starts from */
    const double* cd;             /* time-derivative coefficient */
    const double* gam;            /* implicit diffusion coefficient */
    const double* expGam;         /* diffusion coefficient of the explicit laplacian */
    const double* y;              /* field of the explicit laplacian */
    const double* kg;             /* gravity flux coefficient */
    const double* kg2;            /* second factor, interpolated separately; NULL = 1 */
    const double* src;            /* explicit source per volume; NULL = 0 */
    /* boundary arrays (nBnd) */
    const double* xB;             /* boundary value of x */
    const double* gIC;            /* gradientInternalCoeffs of x */
    const double* gBC;            /* gradientBoundaryCoeffs of x */
    const double* gamB;
    const double* expGamB;
    const double* yB;             /* boundary value of y */
    const double* ySnGradB;       /* snGrad of y */
    const double* kgB;
    const double* kg2B;           /* NULL = 1 */
    double gv[3];                 /* gravity vector times the constant factors of the flux */
    double dt, tol;
    int maxIter;
} umfSolidEqn;

int   umfSolidSizes(void);        /* sizeof(umfSolidMesh)*1000 + sizeof(umfSolidEqn): ABI check */
void* umfSolidCreate(const umfSolidMesh* m, char* err, int errLen);
/* Solves into xOut (nCells).  res[0], res[1]: initial and final residual, normalised as OpenFOAM does. */
int   umfSolidSolve(void* h, const umfSolidEqn* e, double* xOut, int* iters, double* res, char* err, int errLen);
void  umfSolidDestroy(void* h);
/* The four per-cell updates of the Soil material model (Soil.C) for n cells.  in: pc then Ts (2n);
   out: ws, Crel, Krel, K_v, K_pt (5n). */
int   umfSolidSoil(int n, const double* in, double* out, char* err, int errLen);

#ifdef __cplusplus
}
#endif
#endif
