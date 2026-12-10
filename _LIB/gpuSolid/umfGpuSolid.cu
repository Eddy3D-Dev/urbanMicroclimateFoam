#include "umfGpuSolid.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <vector>

// Cell-based adjacency: every kernel loops over cells and gathers from that cell's faces, so no
// two threads write the same entry.  A slot is one face of one cell.
struct Dev
{
    int nCells, nInt, nBnd, nSlots;
    int *rowStart, *face, *other;      // other: neighbouring cell, or -1 (then face is a boundary index)
    double *sign;                      // +1 where the cell owns the face
    double *w, *delta, *corr, *Sf, *magSf, *V;
    // per solve
    double *cell[9], *bnd[9];
    double *gX, *gY;                   // gradients
    double *val, *diag, *b, *x, *r, *z, *p, *Ap, *tmp;
    cublasHandle_t blas;
};

enum { X, XOLD, CD, GAM, EGAM, Y, KG, KG2, SRC };            // cell[]
enum { XB, GIC, GBC, GAMB, EGAMB, YB, YSNB, KGB, KG2B };     // bnd[]

template<class T> static bool up(T*& d, const T* h, size_t n)
{
    if (!d && cudaMalloc((void**)&d, (n ? n : 1)*sizeof(T)) != cudaSuccess) return false;
    return !h || cudaMemcpy(d, h, n*sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
}

// Gauss linear gradient
__global__ void gradK(Dev d, const double* x, const double* xB, double* g)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= d.nCells) return;
    double s[3] = {0, 0, 0};
    for (int k = d.rowStart[c]; k < d.rowStart[c + 1]; k++)
    {
        const int f = d.face[k], o = d.other[k];
        double xf; const double* Sf; double sg = 1;
        if (o >= 0)
        {
            const double wc = d.sign[k] > 0 ? d.w[f] : 1 - d.w[f];
            xf = wc*x[c] + (1 - wc)*x[o]; Sf = d.Sf + 3*(size_t)f; sg = d.sign[k];
        }
        else { xf = xB[f]; Sf = d.Sf + 3*(size_t)(d.nInt + f); }
        for (int i = 0; i < 3; i++) s[i] += sg*Sf[i]*xf;
    }
    for (int i = 0; i < 3; i++) g[3*(size_t)c + i] = s[i]/d.V[c];
}

__global__ void assembleK(Dev d, double gx, double gy, double gz, double rDt, bool hasKg2, bool hasSrc)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= d.nCells) return;
    const double *x = d.cell[X], *gam = d.cell[GAM], *eg = d.cell[EGAM], *y = d.cell[Y],
                 *kg = d.cell[KG], *kg2 = d.cell[KG2];
    double diag = d.cell[CD][c]*d.V[c]*rDt;
    double b = diag*d.cell[XOLD][c] + (hasSrc ? d.cell[SRC][c]*d.V[c] : 0);
    for (int k = d.rowStart[c]; k < d.rowStart[c + 1]; k++)
    {
        const int f = d.face[k], o = d.other[k];
        if (o >= 0)
        {
            const double sg = d.sign[k], wc = sg > 0 ? d.w[f] : 1 - d.w[f], wo = 1 - wc;
            const double mS = d.magSf[f];
            const double* cv = d.corr + 3*(size_t)f; const double* Sf = d.Sf + 3*(size_t)f;
            double cX = 0, cY = 0;      // non-orthogonal correction: corr . (face gradient)
            for (int i = 0; i < 3; i++)
            {
                cX += cv[i]*(wc*d.gX[3*(size_t)c + i] + wo*d.gX[3*(size_t)o + i]);
                cY += cv[i]*(wc*d.gY[3*(size_t)c + i] + wo*d.gY[3*(size_t)o + i]);
            }
            const double G = (wc*gam[c] + wo*gam[o])*mS, coef = G*d.delta[f];
            d.val[k] = -coef; diag += coef;
            b += sg*G*cX;
            b += (wc*eg[c] + wo*eg[o])*mS*(d.delta[f]*(y[o] - y[c]) + sg*cY);
            b -= sg*(wc*kg[c] + wo*kg[o])*(hasKg2 ? wc*kg2[c] + wo*kg2[o] : 1)
                *(gx*Sf[0] + gy*Sf[1] + gz*Sf[2]);
        }
        else
        {
            const double mS = d.magSf[d.nInt + f]; const double* Sf = d.Sf + 3*(size_t)(d.nInt + f);
            const double G = d.bnd[GAMB][f]*mS;
            d.val[k] = 0;
            diag -= G*d.bnd[GIC][f];
            b += G*d.bnd[GBC][f];
            b += d.bnd[EGAMB][f]*mS*d.bnd[YSNB][f];
            b -= d.bnd[KGB][f]*(hasKg2 ? d.bnd[KG2B][f] : 1)*(gx*Sf[0] + gy*Sf[1] + gz*Sf[2]);
        }
    }
    d.diag[c] = diag; d.b[c] = b;
}

__global__ void spmvK(Dev d, const double* v, double* Av)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= d.nCells) return;
    double s = d.diag[c]*v[c];
    for (int k = d.rowStart[c]; k < d.rowStart[c + 1]; k++)
        if (d.other[k] >= 0) s += d.val[k]*v[d.other[k]];
    Av[c] = s;
}

// out = a + s*b (elementwise), or out = a/diag when jacobi
__global__ void vecK(int n, const double* a, const double* b, double s, double* out, const double* diag)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    out[c] = diag ? a[c]/diag[c] : a[c] + s*b[c];
}

// OpenFOAM's normalisation: |Ax - xRef A1| + |b - xRef A1|, written per cell into tmp
__global__ void normK(int n, const double* Ax, const double* A1, const double* b, double xRef, double* out)
{
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= n) return;
    out[c] = fabs(Ax[c] - xRef*A1[c]) + fabs(b[c] - xRef*A1[c]);
}

#define GRID(n) ((n) + 255)/256, 256

extern "C" int umfSolidSizes(void) { return (int)(sizeof(umfSolidMesh)*1000 + sizeof(umfSolidEqn)); }

extern "C" void umfSolidDestroy(void* h)
{
    Dev* d = (Dev*)h; if (!d) return;
    void* all[] = {d->rowStart, d->face, d->other, d->sign, d->w, d->delta, d->corr, d->Sf, d->magSf, d->V,
                   d->gX, d->gY, d->val, d->diag, d->b, d->x, d->r, d->z, d->p, d->Ap, d->tmp};
    for (void* q : all) cudaFree(q);
    for (int i = 0; i < 9; i++) { cudaFree(d->cell[i]); cudaFree(d->bnd[i]); }
    if (d->blas) cublasDestroy(d->blas);
    delete d;
}

extern "C" void* umfSolidCreate(const umfSolidMesh* m, char* err, int errLen)
{
    Dev* d = new Dev(); *d = Dev();
    const int n = m->nCells, nI = m->nInt, nB = m->nBnd;
    d->nCells = n; d->nInt = nI; d->nBnd = nB; d->nSlots = 2*nI + nB;
    std::vector<int> rowStart(n + 1, 0), face(d->nSlots), other(d->nSlots), fill(n, 0);
    std::vector<double> sign(d->nSlots);
    for (int f = 0; f < nI; f++) { rowStart[m->own[f] + 1]++; rowStart[m->nei[f] + 1]++; }
    for (int f = 0; f < nB; f++) rowStart[m->bndCell[f] + 1]++;
    for (int c = 0; c < n; c++) rowStart[c + 1] += rowStart[c];
    auto put = [&](int c, int f, int o, double s)
    { const int k = rowStart[c] + fill[c]++; face[k] = f; other[k] = o; sign[k] = s; };
    for (int f = 0; f < nI; f++) { put(m->own[f], f, m->nei[f], 1); put(m->nei[f], f, m->own[f], -1); }
    for (int f = 0; f < nB; f++) put(m->bndCell[f], f, -1, 1);

    bool ok = up(d->rowStart, rowStart.data(), n + 1) && up(d->face, face.data(), d->nSlots)
     && up(d->other, other.data(), d->nSlots) && up(d->sign, sign.data(), d->nSlots)
     && up(d->w, m->w, nI) && up(d->delta, m->delta, nI) && up(d->corr, m->corr, 3*(size_t)nI)
     && up(d->Sf, m->Sf, 3*(size_t)(nI + nB)) && up(d->magSf, m->magSf, nI + nB) && up(d->V, m->V, n)
     && up(d->gX, (double*)0, 3*(size_t)n) && up(d->gY, (double*)0, 3*(size_t)n)
     && up(d->val, (double*)0, d->nSlots);
    double** vecs[] = {&d->diag, &d->b, &d->x, &d->r, &d->z, &d->p, &d->Ap, &d->tmp};
    for (double** v : vecs) ok = ok && up(*v, (double*)0, n);
    for (int i = 0; i < 9; i++) ok = ok && up(d->cell[i], (double*)0, n) && up(d->bnd[i], (double*)0, nB);
    ok = ok && cublasCreate(&d->blas) == CUBLAS_STATUS_SUCCESS;
    if (!ok)
    {
        snprintf(err, errLen, "GPU set-up failed: %s", cudaGetErrorString(cudaGetLastError()));
        umfSolidDestroy(d);
        return NULL;
    }
    return d;
}

extern "C" int umfSolidSolve(void* h, const umfSolidEqn* e, double* xOut, int* iters, double* res, char* err, int errLen)
{
    Dev& d = *(Dev*)h;
    const int n = d.nCells, nB = d.nBnd;
    const double* cellH[9] = {e->x, e->xOld, e->cd, e->gam, e->expGam, e->y, e->kg, e->kg2, e->src};
    const double* bndH[9] = {e->xB, e->gIC, e->gBC, e->gamB, e->expGamB, e->yB, e->ySnGradB, e->kgB, e->kg2B};
    bool ok = true;
    for (int i = 0; i < 9; i++)
    {
        if (cellH[i]) ok = ok && up(d.cell[i], cellH[i], n);
        if (bndH[i]) ok = ok && up(d.bnd[i], bndH[i], nB);
    }
    if (!ok) { snprintf(err, errLen, "copy to the GPU failed"); return 1; }

    gradK<<<GRID(n)>>>(d, d.cell[X], d.bnd[XB], d.gX);
    gradK<<<GRID(n)>>>(d, d.cell[Y], d.bnd[YB], d.gY);
    assembleK<<<GRID(n)>>>(d, e->gv[0], e->gv[1], e->gv[2], 1.0/e->dt, e->kg2 != NULL, e->src != NULL);

    // Jacobi-preconditioned conjugate gradients
    double *x = d.x, *r = d.r, *z = d.z, *p = d.p, *Ap = d.Ap, *tmp = d.tmp;
    double s, norm, rz, rzOld = 0, pAp, xSum;
    cudaMemcpy(x, d.cell[X], n*sizeof(double), cudaMemcpyDeviceToDevice);
    spmvK<<<GRID(n)>>>(d, x, Ap);                                   // Ap = A x
    vecK<<<GRID(n)>>>(n, d.b, Ap, -1, r, NULL);                     // r = b - A x
    // xRef = average(x); z = A * 1
    vecK<<<GRID(n)>>>(n, d.diag, d.diag, 0, tmp, d.diag);           // tmp = 1
    cublasDdot(d.blas, n, x, 1, tmp, 1, &xSum);
    spmvK<<<GRID(n)>>>(d, tmp, z);
    normK<<<GRID(n)>>>(n, Ap, z, d.b, xSum/n, tmp);
    cublasDasum(d.blas, n, tmp, 1, &norm);
    norm += 1e-20;                                                  // OpenFOAM's small
    cublasDasum(d.blas, n, r, 1, &s);
    res[0] = res[1] = s/norm;
    int it = 0;
    for (; it < e->maxIter && (it < 1 || res[1] > e->tol); it++)
    {
        vecK<<<GRID(n)>>>(n, r, r, 0, z, d.diag);                   // z = r / diag
        cublasDdot(d.blas, n, r, 1, z, 1, &rz);
        if (it == 0) cudaMemcpy(p, z, n*sizeof(double), cudaMemcpyDeviceToDevice);
        else vecK<<<GRID(n)>>>(n, z, p, rz/rzOld, p, NULL);         // p = z + beta p
        spmvK<<<GRID(n)>>>(d, p, Ap);
        cublasDdot(d.blas, n, p, 1, Ap, 1, &pAp);
        if (!(fabs(pAp) > 0)) break;                                // exact solution reached, or NaN
        const double alpha = rz/pAp, mAlpha = -alpha;
        cublasDaxpy(d.blas, n, &alpha, p, 1, x, 1);
        cublasDaxpy(d.blas, n, &mAlpha, Ap, 1, r, 1);
        rzOld = rz;
        cublasDasum(d.blas, n, r, 1, &s);
        res[1] = s/norm;
    }
    *iters = it;
    if (cudaMemcpy(xOut, x, n*sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess || !std::isfinite(res[1]))
    {
        snprintf(err, errLen, "solve failed (residual %g): %s", res[1], cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------- Soil material model
// Soil.C's update_w_C_cell, update_Krel_cell, update_Kv_cell and update_Kpt_cell, one thread per cell
__global__ void soilK(const int n, const double* in, double* out)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double pc = in[i], T = in[n + i];
    const double a = -5/(9.81*1000), rn = 1.3e0, m = 0.23077e0;
    const double t = pow(a*pc, rn), t2 = pow(1 + t, m);
    const double w = (1.0/t2)*419;
    out[i] = w;
    out[n + i] = fabs((-1.0/t2*m*rn*t/((1 + t)*pc))*419);
    const double s = w/419;
    out[2*n + i] = pow(s, 0.5)*pow(1 - pow(1 - pow(s, 1/m), m), 2)*((0.35/3600)/9.81);
    const double rho_l = 1.0e3, R_v = 8.31451*1000/(18.01534), L_v = 2.5e6;
    const double p_vsat = exp(6.58094e1 - 7.06627e3/T - 5.976*log(T));
    const double relhum = exp(pc/(rho_l*R_v*T));
    const double q = 1 - s;
    const double delta = 2.61e-5*q/(R_v*T*50*(0.503*q*q + 0.497));
    out[3*n + i] = (delta*p_vsat*relhum)/(rho_l*R_v*T);
    out[4*n + i] = ((delta*p_vsat*relhum)/(rho_l*R_v*T*T))*(rho_l*L_v - pc);
}

extern "C" int umfSolidSoil(int n, const double* in, double* out, char* err, int errLen)
{
    static double *dIn = nullptr, *dOut = nullptr;
    static int cap = 0;
    if (n > cap)
    {
        cudaFree(dIn); cudaFree(dOut);
        dIn = dOut = nullptr; cap = 0;
        if (cudaMalloc((void**)&dIn, size_t(2)*n*sizeof(double)) != cudaSuccess
         || cudaMalloc((void**)&dOut, size_t(5)*n*sizeof(double)) != cudaSuccess)
        {
            snprintf(err, errLen, "Soil update: no device memory for %d cells", n);
            return 1;
        }
        cap = n;
    }
    if (n <= 0) return 0;
    cudaMemcpy(dIn, in, size_t(2)*n*sizeof(double), cudaMemcpyHostToDevice);
    soilK<<<(n + 255)/256, 256>>>(n, dIn, dOut);
    const cudaError_t e = cudaMemcpy(out, dOut, size_t(5)*n*sizeof(double), cudaMemcpyDeviceToHost);
    if (e != cudaSuccess)
    {
        snprintf(err, errLen, "Soil update: %s", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}
