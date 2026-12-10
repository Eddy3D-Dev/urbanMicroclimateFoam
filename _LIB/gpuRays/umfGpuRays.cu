#include "umfGpuRays.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

struct Node
{
    double lo[3], hi[3];
    int left, right;    // children (inner node)
    int first, count;   // triangles (leaf: count > 0)
};

// ---- host: median-split tree over triangle centroids

static void build
(
    std::vector<Node>& nodes, std::vector<int>& order, const double* tri,
    int nodeI, int first, int count
)
{
    Node n;
    double clo[3] = {1e300, 1e300, 1e300}, chi[3] = {-1e300, -1e300, -1e300};
    for (int k = 0; k < 3; k++) { n.lo[k] = 1e300; n.hi[k] = -1e300; }
    for (int i = first; i < first + count; i++)
    {
        const double* t = tri + 9*(size_t)order[i];
        for (int k = 0; k < 3; k++)
        {
            const double c = (t[k] + t[3 + k] + t[6 + k])/3;
            clo[k] = std::min(clo[k], c); chi[k] = std::max(chi[k], c);
            for (int v = 0; v < 3; v++)
            {
                n.lo[k] = std::min(n.lo[k], t[3*v + k]);
                n.hi[k] = std::max(n.hi[k], t[3*v + k]);
            }
        }
    }
    for (int k = 0; k < 3; k++)
    {
        // a hit exactly on a box face must not be lost to rounding
        const double pad = 1e-9*(1 + n.hi[k] - n.lo[k]);
        n.lo[k] -= pad; n.hi[k] += pad;
    }
    n.left = n.right = -1; n.first = first; n.count = count;
    if (count > 4)
    {
        int ax = 0;
        for (int k = 1; k < 3; k++) if (chi[k] - clo[k] > chi[ax] - clo[ax]) ax = k;
        const int half = count/2;
        std::nth_element
        (
            order.begin() + first, order.begin() + first + half, order.begin() + first + count,
            [&](int a, int b)
            {
                const double* ta = tri + 9*(size_t)a; const double* tb = tri + 9*(size_t)b;
                return ta[ax] + ta[3 + ax] + ta[6 + ax] < tb[ax] + tb[3 + ax] + tb[6 + ax];
            }
        );
        n.count = 0;
        n.left = (int)nodes.size(); nodes.push_back(Node());
        n.right = (int)nodes.size(); nodes.push_back(Node());
        nodes[nodeI] = n;
        build(nodes, order, tri, n.left, first, half);
        build(nodes, order, tri, n.right, first + half, count - half);
        return;
    }
    nodes[nodeI] = n;
}

// ---- device

__global__ void shoot
(
    const Node* nodes, const double* tri, const int* order, const double* seg, int nRay,
    int* hitTri, double* hitT
)
{
    const int r = blockIdx.x*blockDim.x + threadIdx.x;
    if (r >= nRay) return;
    double o[3], d[3], inv[3];
    for (int k = 0; k < 3; k++)
    {
        o[k] = seg[6*(size_t)r + k];
        d[k] = seg[6*(size_t)r + 3 + k] - o[k];
        inv[k] = 1.0/d[k];   // inf for an axis-parallel ray: fmin/fmax below drop the NaN it can give
    }
    double best = 1.0; int bestTri = -1;
    int stack[64]; int sp = 0; stack[sp++] = 0;
    while (sp)
    {
        const Node& n = nodes[stack[--sp]];
        double t0 = 0, t1 = best;
        for (int k = 0; k < 3; k++)
        {
            const double a = (n.lo[k] - o[k])*inv[k], b = (n.hi[k] - o[k])*inv[k];
            t0 = fmax(t0, fmin(a, b)); t1 = fmin(t1, fmax(a, b));
        }
        if (t0 > t1) continue;
        if (!n.count)
        {
            // the tree is split by triangle COUNT, so it is balanced: depth <= log2(nTri), and
            // the stack holds depth + 1 entries at most (32 for 2^31 triangles). The bound
            // cannot be reached; it only keeps a corrupt tree from writing past the array.
            if (sp < 62) { stack[sp++] = n.left; stack[sp++] = n.right; }
            continue;
        }
        for (int i = n.first; i < n.first + n.count; i++)
        {
            // Moeller-Trumbore
            const double* t = tri + 9*(size_t)order[i];
            double e1[3], e2[3], s[3];
            for (int k = 0; k < 3; k++) { e1[k] = t[3 + k] - t[k]; e2[k] = t[6 + k] - t[k]; s[k] = o[k] - t[k]; }
            const double p[3] = {d[1]*e2[2] - d[2]*e2[1], d[2]*e2[0] - d[0]*e2[2], d[0]*e2[1] - d[1]*e2[0]};
            const double det = e1[0]*p[0] + e1[1]*p[1] + e1[2]*p[2];
            if (fabs(det) < 1e-300) continue;
            const double u = (s[0]*p[0] + s[1]*p[1] + s[2]*p[2])/det;
            // the small margin keeps a ray through a shared edge from slipping between two triangles
            if (u < -1e-12 || u > 1 + 1e-12) continue;
            const double q[3] = {s[1]*e1[2] - s[2]*e1[1], s[2]*e1[0] - s[0]*e1[2], s[0]*e1[1] - s[1]*e1[0]};
            const double v = (d[0]*q[0] + d[1]*q[1] + d[2]*q[2])/det;
            if (v < -1e-12 || u + v > 1 + 1e-12) continue;
            const double tt = (e2[0]*q[0] + e2[1]*q[1] + e2[2]*q[2])/det;
            if (tt >= 0 && tt <= best) { best = tt; bestTri = order[i]; }
        }
    }
    hitTri[r] = bestTri; hitT[r] = best;
}

// ---- host entry

static std::vector<double> hTri;          // the triangles the device tree was built from
static Node* dNodes = NULL; static double* dTri = NULL; static int* dOrder = NULL;

int umfGpuRays(const double* tri, int nTri, const double* seg, int nRay,
               int* hitTri, double* hitT, char* err, int errLen)
{
    const char* what = "";
    double* dSeg = NULL; double* dT = NULL; int* dHit = NULL;
    int rc = 1;
    const size_t triBytes = 9*(size_t)nTri*sizeof(double);
    if (nRay == 0) return 0;
    if (nTri == 0) { for (int r = 0; r < nRay; r++) { hitTri[r] = -1; hitT[r] = 1; } return 0; }

    if (hTri.size() != 9*(size_t)nTri || memcmp(hTri.data(), tri, triBytes) != 0)
    {
        std::vector<int> order(nTri);
        for (int i = 0; i < nTri; i++) order[i] = i;
        std::vector<Node> nodes(1);
        nodes.reserve((size_t)nTri);
        build(nodes, order, tri, 0, 0, nTri);
        cudaFree(dNodes); cudaFree(dTri); cudaFree(dOrder); dNodes = NULL; dTri = NULL; dOrder = NULL;
        hTri.clear();
        what = "cudaMalloc (tree)";
        if (cudaMalloc((void**)&dNodes, nodes.size()*sizeof(Node)) != cudaSuccess) goto done;
        if (cudaMalloc((void**)&dTri, triBytes) != cudaSuccess) goto done;
        if (cudaMalloc((void**)&dOrder, (size_t)nTri*sizeof(int)) != cudaSuccess) goto done;
        what = "cudaMemcpy to device (tree)";
        if (cudaMemcpy(dNodes, nodes.data(), nodes.size()*sizeof(Node), cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dTri, tri, triBytes, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dOrder, order.data(), (size_t)nTri*sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        hTri.assign(tri, tri + 9*(size_t)nTri);
    }

    what = "cudaMalloc (rays)";
    if (cudaMalloc((void**)&dSeg, 6*(size_t)nRay*sizeof(double)) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&dT, (size_t)nRay*sizeof(double)) != cudaSuccess) goto done;
    if (cudaMalloc((void**)&dHit, (size_t)nRay*sizeof(int)) != cudaSuccess) goto done;
    what = "cudaMemcpy to device (rays)";
    if (cudaMemcpy(dSeg, seg, 6*(size_t)nRay*sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    shoot<<<(nRay + 255)/256, 256>>>(dNodes, dTri, dOrder, dSeg, nRay, dHit, dT);
    what = "ray kernel";
    if (cudaDeviceSynchronize() != cudaSuccess) goto done;
    what = "cudaMemcpy to host";
    if (cudaMemcpy(hitTri, dHit, (size_t)nRay*sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    if (cudaMemcpy(hitT, dT, (size_t)nRay*sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;

done:
    if (rc) snprintf(err, errLen, "%s failed: %s", what, cudaGetErrorString(cudaGetLastError()));
    cudaFree(dSeg); cudaFree(dT); cudaFree(dHit);
    return rc;
}
