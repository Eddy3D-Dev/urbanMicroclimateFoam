/*---------------------------------------------------------------------------*\
    gpuSolid: the two equations of a solid region (pcEqn.H, TsEqn.H) assembled and solved on a GPU
    by libumfGpuSolid.so.  Material updates, boundary conditions, the Picard loop and the time-step
    control stay as they are; boundary conditions reach the GPU as the coefficients OpenFOAM's patch
    fields computed.

    Switch: UMF_GPU_SOLID=1.  Serial runs only.  The constructor throws a std::string with the
    reason when the region cannot run here; the caller then keeps the CPU equations.
\*---------------------------------------------------------------------------*/
#ifndef gpuSolid_H
#define gpuSolid_H

#include "../_LIB/gpuSolid/umfGpuSolid.h"
#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "OSspecific.H"
#include <string>

namespace Foam
{

class gpuSolid
{
    const fvMesh& mesh_;
    void* h_;
    void* (*create_)(const umfSolidMesh*, char*, int);
    int (*solve_)(void*, const umfSolidEqn*, double*, int*, double*, char*, int);
    int (*soil_)(int, const double*, double*, char*, int);

    //- Boundary values in boundary-face order
    template<class PatchFields>
    List<double> flat(const PatchFields& bf) const
    {
        List<double> v(mesh_.nFaces() - mesh_.nInternalFaces(), 0.0);
        forAll(bf, patchi)
        {
            const label start = mesh_.poly().boundary()[patchi].start() - mesh_.nInternalFaces();
            const scalarField pf(bf[patchi]);
            forAll(pf, i)
            {
                v[start + i] = pf[i];
            }
        }
        return v;
    }

public:

    static bool wanted(const fvMesh&)
    {
        return getEnv("UMF_GPU_SOLID") == "1";
    }

    gpuSolid(const fvMesh& mesh)
    :
        mesh_(mesh),
        h_(nullptr)
    {
        if (Pstream::parRun()) throw std::string("parallel run");
        if (sizeof(scalar) != sizeof(double) || sizeof(label) != sizeof(int))
        {
            throw std::string("needs double precision and 32-bit labels");
        }
        forAll(mesh.boundary(), patchi)
        {
            if (mesh.boundary()[patchi].coupled()) throw std::string("coupled patch");
        }
        // the kernels are these schemes and no others: anything else stays on the CPU
        auto scheme = [&](const word& group, const word& key)
        {
            const dictionary& d = mesh.schemes().subDict(group);
            const word k = d.found(key) ? key : word("default");
            std::string s;
            if (!d.found(k)) return s;
            ITstream& is = d.lookup(k);
            forAll(is, i)
            {
                OStringStream os;
                os << is[i];
                s += (i ? " " : "") + os.str();
            }
            return s;
        };
        const char* need[4][3] =
        {
            {"ddtSchemes", "ddt(Ts)", "Euler"},
            {"laplacianSchemes", "laplacian(Krel,pc)", "Gauss linear corrected"},
            {"interpolationSchemes", "interpolate(Krel)", "linear"},
            {"gradSchemes", "grad(pc)", "Gauss linear"}
        };
        for (const auto& n : need)
        {
            const std::string has(scheme(n[0], n[1]));
            if (has != n[2]) throw std::string(n[0]) + " " + n[1] + " is '" + has + "', not '" + n[2] + "'";
        }
        void* lib = dlOpen("libumfGpuSolid.so", false);
        if (!lib || !dlSymFound(lib, "umfSolidSolve")) throw std::string("libumfGpuSolid.so not found");
        typedef int (*sizesFn)();
        if (reinterpret_cast<sizesFn>(dlSym(lib, "umfSolidSizes"))()
         != int(sizeof(umfSolidMesh)*1000 + sizeof(umfSolidEqn)))
        {
            throw std::string("libumfGpuSolid.so was built from another header");
        }
        create_ = reinterpret_cast<decltype(create_)>(dlSym(lib, "umfSolidCreate"));
        solve_ = reinterpret_cast<decltype(solve_)>(dlSym(lib, "umfSolidSolve"));
        soil_ = dlSymFound(lib, "umfSolidSoil")
          ? reinterpret_cast<decltype(soil_)>(dlSym(lib, "umfSolidSoil")) : nullptr;

        const label nInt = mesh.nInternalFaces(), nBnd = mesh.nFaces() - nInt;
        labelList bndCell(nBnd, 0);
        List<double> Sf(3*mesh.nFaces()), magSf(mesh.nFaces()), corr(3*nInt);
        const vectorField& Sfi = mesh.Sf();
        const vectorField& cv = mesh.nonOrthCorrectionVectors();
        forAll(Sfi, f)
        {
            for (int k = 0; k < 3; k++) { Sf[3*f + k] = Sfi[f][k]; corr[3*f + k] = cv[f][k]; }
            magSf[f] = mesh.magSf()[f];
        }
        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& pp = mesh.boundary()[patchi];
            forAll(pp, i)
            {
                const label f = pp.start() + i;
                bndCell[f - nInt] = pp.faceCells()[i];
                for (int k = 0; k < 3; k++) { Sf[3*f + k] = pp.Sf()[i][k]; }
                magSf[f] = pp.magSf()[i];
            }
        }
        umfSolidMesh m;
        m.nCells = mesh.nCells(); m.nInt = nInt; m.nBnd = nBnd;
        m.own = mesh.owner().begin(); m.nei = mesh.neighbour().begin(); m.bndCell = bndCell.begin();
        m.w = mesh.weights().primitiveField().begin();
        m.delta = mesh.nonOrthDeltaCoeffs().primitiveField().begin();
        m.corr = corr.begin(); m.Sf = Sf.begin(); m.magSf = magSf.begin(); m.V = mesh.V().begin();
        char err[256] = "";
        h_ = create_(&m, err, sizeof(err));
        if (!h_) throw std::string(err);
        Info<< "gpuSolid: region " << mesh.name() << ", " << mesh.nCells() << " cells on the GPU" << endl;
    }

    //- The Soil model's per-cell updates of a cell zone on the GPU; false = do them on the CPU
    bool soil
    (
        const labelList& cells, const volScalarField& pc, const volScalarField& Ts,
        volScalarField& ws, volScalarField& Crel, volScalarField& Krel,
        volScalarField& K_v, volScalarField& K_pt
    )
    {
        if (!soil_) return false;
        const label n = cells.size();
        List<double> in(2*n), out(5*n);
        forAll(cells, j) { in[j] = pc[cells[j]]; in[n + j] = Ts[cells[j]]; }
        char err[256] = "";
        if (soil_(n, in.begin(), out.begin(), err, sizeof(err)))
        {
            FatalErrorInFunction << "gpuSolid: " << err << exit(FatalError);
        }
        forAll(cells, j)
        {
            const label c = cells[j];
            ws[c] = out[j]; Crel[c] = out[n + j]; Krel[c] = out[2*n + j];
            K_v[c] = out[3*n + j]; K_pt[c] = out[4*n + j];
        }
        return true;
    }

    //- cd ddt(x) == laplacian(gam, x) + laplacian(expGam, y) - div(interp(kg) interp(kg2) gv.Sf) + src
    //  with ddt starting from xOld.  Fields are passed dimensionless-agnostic: only values are used.
    void solve
    (
        volScalarField& x, const scalarField& xOld, const volScalarField& cd,
        const volScalarField& gam, const volScalarField& expGam, const volScalarField& y,
        const volScalarField& kg, const volScalarField* kg2, const vector& gv,
        const scalarField* src, const scalar dt
    )
    {
        // what the fvMatrix constructor does: bring the coupled conditions up to date
        x.boundaryFieldRef().updateCoeffs();

        const label nBnd = mesh_.nFaces() - mesh_.nInternalFaces();
        List<double> gIC(nBnd, 0.0), gBC(nBnd, 0.0), ySn(nBnd, 0.0);
        forAll(x.boundaryField(), patchi)
        {
            const label start = mesh_.poly().boundary()[patchi].start() - mesh_.nInternalFaces();
            const scalarField a(x.boundaryField()[patchi].gradientInternalCoeffs());
            const scalarField b(x.boundaryField()[patchi].gradientBoundaryCoeffs());
            const scalarField s(y.boundaryField()[patchi].snGrad());
            forAll(a, i) { gIC[start + i] = a[i]; gBC[start + i] = b[i]; ySn[start + i] = s[i]; }
        }
        const List<double> xB(flat(x.boundaryField())), gamB(flat(gam.boundaryField())),
            eB(flat(expGam.boundaryField())), yB(flat(y.boundaryField())), kgB(flat(kg.boundaryField()));
        List<double> kg2B;
        if (kg2) kg2B = flat(kg2->boundaryField());

        const dictionary& ctl = mesh_.solution().solverDict(x.name());
        umfSolidEqn e;
        e.x = x.primitiveField().begin(); e.xOld = xOld.begin(); e.cd = cd.primitiveField().begin();
        e.gam = gam.primitiveField().begin(); e.expGam = expGam.primitiveField().begin();
        e.y = y.primitiveField().begin(); e.kg = kg.primitiveField().begin();
        e.kg2 = kg2 ? kg2->primitiveField().begin() : nullptr;
        e.src = src ? src->begin() : nullptr;
        e.xB = xB.begin(); e.gIC = gIC.begin(); e.gBC = gBC.begin(); e.gamB = gamB.begin();
        e.expGamB = eB.begin(); e.yB = yB.begin(); e.ySnGradB = ySn.begin(); e.kgB = kgB.begin();
        e.kg2B = kg2 ? kg2B.begin() : nullptr;
        for (int k = 0; k < 3; k++) e.gv[k] = gv[k];
        e.dt = dt;
        e.tol = ctl.lookupOrDefault<scalar>("tolerance", 1e-10);
        e.maxIter = ctl.lookupOrDefault<label>("maxIter", 1000);

        scalarField out(mesh_.nCells());
        int iters = 0; double res[2] = {0, 0}; char err[256] = "";
        if (solve_(h_, &e, out.begin(), &iters, res, err, sizeof(err)) != 0)
        {
            FatalErrorInFunction << "gpuSolid: " << err << exit(FatalError);
        }
        x.primitiveFieldRef() = out;
        x.correctBoundaryConditions();
        Info<< "gpuPCG:  Solving for " << x.name() << ", Initial residual = " << res[0]
            << ", Final residual = " << res[1] << ", No Iterations " << iters << endl;
    }
};

}

#endif
