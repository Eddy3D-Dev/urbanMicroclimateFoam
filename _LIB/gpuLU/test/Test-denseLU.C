// Test-denseLU <n> [gpu]
// A radiosity-shaped matrix (as viewFactorSky builds it) factorised by
// OpenFOAM's LUDecompose and by denseLUDecompose, both back-substituted by
// OpenFOAM's LUBacksubstitute, each checked against C x = b. With "gpu" the
// run fails unless the GPU did the factorisation.
#include "denseLU.H"
#include "clockTime.H"
#include "IOstreams.H"
#include <cstdlib>
#include <cstring>

using namespace Foam;

static double rnd()
{
    static unsigned long long s = 88172645463325252ULL;
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return double(s >> 11)/9007199254740992.0;
}

static scalar residual(const scalarSquareMatrix& C, const scalarField& x, const scalarField& b)
{
    scalar r = 0;
    for (label i = 0; i < C.m(); i++)
    {
        scalar s = -b[i];
        for (label j = 0; j < C.m(); j++) s += C(i, j)*x[j];
        r = max(r, mag(s));
    }
    return r;
}

int main(int argc, char* argv[])
{
    const label n = argc > 1 ? std::atoi(argv[1]) : 2000;
    const bool requireGpu = argc > 2 && !std::strcmp(argv[2], "gpu");

    scalarSquareMatrix C(n, 0.0);
    scalarField b(n);
    for (label i = 0; i < n; i++)
    {
        scalar sumF = 0;
        for (label j = 0; j < n; j++) { C(i, j) = (i == j) ? 0 : rnd(); sumF += C(i, j); }
        b[i] = 400*rnd();
        for (label j = 0; j < n; j++)
        {
            const scalar F = C(i, j)/sumF, invE = 1.0/(0.7 + 0.25*rnd());
            C(i, j) = (i == j) ? invE - (invE - 1.0)*F : (1.0 - invE)*F;
        }
    }

    scalarSquareMatrix A1(C), A2(C);
    labelList p1(n), p2;
    scalarField x1(b), x2(b);

    clockTime t;
    LUDecompose(A1, p1);
    const scalar tCpu = t.timeIncrement();
    const bool gpu = denseLUDecompose(A2, p2);
    const scalar tNew = t.timeIncrement();
    LUBacksubstitute(A1, p1, x1);
    LUBacksubstitute(A2, p2, x2);

    const scalar r1 = residual(C, x1, b), r2 = residual(C, x2, b), dx = max(mag(x1 - x2));
    Info<< "n " << n << "  LUDecompose " << tCpu << " s  denseLUDecompose " << tNew
        << " s (" << (gpu ? "GPU" : "CPU") << ")" << nl
        << "max|Cx-b| OpenFOAM " << r1 << "  denseLU " << r2 << "  max|x1-x2| " << dx << endl;

    const bool ok = r1 < 1e-8 && r2 < 1e-8 && dx < 1e-8 && (gpu || !requireGpu);
    Info<< (ok ? "PASS" : "FAIL") << endl;
    return ok ? 0 : 1;
}
