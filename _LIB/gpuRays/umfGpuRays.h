/* First hit of line segments against a triangle soup on one NVIDIA GPU.
   Built only where CUDA is present, loaded at run time by
   distributedTriSurfaceMeshBugFix::findLine (serial runs), so no UMF library links CUDA. */
#ifndef umfGpuRays_H
#define umfGpuRays_H
#ifdef __cplusplus
extern "C" {
#endif
/* tri: 9 doubles per triangle (three corners). seg: 6 doubles per ray (start, end).
   hitTri[r]: the triangle hit first along ray r, or -1; hitT[r]: where, as a fraction of the segment.
   The tree over the triangles is kept between calls and rebuilt when the triangles change.
   Returns 0, or non-zero with the reason in err. */
int umfGpuRays(const double* tri, int nTri, const double* seg, int nRay,
               int* hitTri, double* hitT, char* err, int errLen);
#ifdef __cplusplus
}
#endif
#endif
