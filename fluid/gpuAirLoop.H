/*---------------------------------------------------------------------------*\
  gpuAirLoop - the air region's steady SIMPLE loop of urbanMicroclimateFoam
  on one NVIDIA GPU.

  The loop itself (UEqn, EEqn, pEqn, wEqn, realizableKE; solveFluid.H) runs in
  libgpuSimple.so, the CUDA library of gpuSimpleFoam (dhanninacs, GPL-3.0;
  its buoyant mode is in the Eddy3D-Dev fork).  This class only packs the
  mesh and the fields for it and unpacks the result.  The library is loaded
  at run time, so urbanMicroclimateFoam builds and runs without CUDA.

  It takes the case only when everything in it is something the library
  mirrors term by term (the list is the constructor); anything else throws a
  std::string naming the reason, and the caller runs the loop on the CPU.

  Switch: SIMPLE { gpu yes; } in the region's fvSolution, or the environment
  variable UMF_GPU_AIR=1 (0 overrides the dictionary).  The option -gpuAir
  of urbanMicroclimateFoam asks for it as well and makes a refusal fatal.
\*---------------------------------------------------------------------------*/

#ifndef gpuAirLoop_H
#define gpuAirLoop_H

#include "gpuSimple.h"
#include "nutWallFunctionFvPatchScalarField.H"
#include "atmosphericBoundaryLayer.H"
#include "OStringStream.H"
#include "IStringStream.H"
#include "Switch.H"

#include <cstring>
#include <string>
#include <vector>

namespace Foam
{

class gpuAirLoop
{
    const fvMesh& mesh_;
    label nC_, nF_, nB_;
    void* lib_;
    gsSolver gs_;
    gsControls ctl_;

    decltype(&gsCreate) create_;
    decltype(&gsSetFields) setFields_;
    decltype(&gsIterate) iterate_;
    decltype(&gsGetFields) getFields_;
    decltype(&gsSetTurbulence) setTurbulence_;
    decltype(&gsGetTurbulence) getTurbulence_;
    decltype(&gsGetNutBoundary) getNutBoundary_;
    decltype(&gsSetBuoyant) setBuoyant_;
    decltype(&gsGetBuoyant) getBuoyant_;
    decltype(&gsDestroy) destroy_;
    decltype(&gsLastError) lastError_;

    //- per boundary face: 1 where T (w) is an inletOutlet-like condition
    //  whose inlet value changes with time
    std::vector<int> bEType_, bWType_;
    std::vector<double> bPrt_;
    scalar resU_, resP_, resE_, resW_, resK_, resEps_;

    static void refuse(const std::string& what)
    {
        throw std::string(what);
    }

    //- An entry's tokens joined by single spaces ("default" when absent)
    static std::string text(const dictionary& d, const word& key)
    {
        const word k = d.found(key) ? key : word("default");
        if (!d.found(k)) return std::string();
        ITstream& is = d.lookup(k);
        OStringStream os;
        forAll(is, i)
        {
            if (i) os << ' ';
            os << is[i];
        }
        return os.str();
    }

    template<class F>
    void sym(F& f, const char* name)
    {
        if (!dlSymFound(lib_, name))
        {
            refuse(std::string("libgpuSimple.so has no ") + name + " (built without the buoyant mode?)");
        }
        f = reinterpret_cast<F>(dlSym(lib_, name));
    }

    void check(const int rc) const
    {
        if (rc)
        {
            FatalErrorInFunction << "GPU air loop: " << lastError_() << exit(FatalError);
        }
    }

    //- Boundary faces in the library's order (all patches, by start face)
    template<class Type, class Op>
    void forBoundary(const VolField<Type>& f, const Op& op) const
    {
        forAll(mesh_.boundary(), patchi)
        {
            const label b0 = mesh_.boundary()[patchi].start() - nF_;
            const fvPatchField<Type>& pf = f.boundaryField()[patchi];
            forAll(pf, i) op(b0 + i, pf[i]);
        }
    }

    std::vector<double> boundary(const volScalarField& f) const
    {
        std::vector<double> v(nB_);
        forBoundary(f, [&](const label b, const scalar x) { v[b] = x; });
        return v;
    }

    static void setBoundary(volScalarField& f, const std::vector<double>& v, const label nF)
    {
        forAll(f.boundaryField(), patchi)
        {
            fvPatchScalarField& pf = f.boundaryFieldRef()[patchi];
            const label b0 = pf.patch().start() - nF;
            scalarField x(pf.size());
            forAll(x, i) x[i] = v[b0 + i];
            pf == x;
        }
    }

    //- gsBc of a scalar (T, w, k, epsilon) condition
    static int scalarCode(const fvPatchScalarField& pf, const word& field)
    {
        const word t = pf.type();
        if
        (
            t == "zeroGradient" || t == "slip" || t == "symmetry"
         || t == "symmetryPlane" || t == "kqRWallFunction"
         || t == "compressible::CFDHAMfluidMoistureCoupledImpermeable"
        )
        {
            return t == "kqRWallFunction" ? GS_WALL_FUNCTION : GS_ZERO_GRADIENT;
        }
        if (t == "epsilonWallFunction") return GS_WALL_FUNCTION;
        // The two coupled wall conditions are fixed values on the air side: the solid's surface
        // temperature, and the humidity ratio over a permeable wall, 0.62198 pv(Ts, pc)/p.  The solid
        // fields stand still during the air loop; p moves by pascals in 1e5, and the value is taken
        // again at every solve() (every gpuSourceInterval iterations)
        if
        (
            t == "fixedValue" || t == "uniformFixedValue"
         || t == "compressible::CFDHAMfluidTemperatureCoupledMixed"
         || t == "compressible::CFDHAMfluidMoistureCoupledMixed"
        )
        {
            return GS_FIXED_VALUE;
        }
        if
        (
            t == "inletOutlet" || t == "uniformInletOutlet"
         || t == "atmosphericBoundaryLayerTurbulentKineticEnergy"
         || t == "atmosphericBoundaryLayerTurbulentEpsilon"
        )
        {
            return GS_INLET_OUTLET;
        }
        refuse("the boundary condition " + t + " on " + field + " at patch " + pf.patch().name());
        return -1;
    }

    //- The inlet value of an inletOutlet-like face, else the face value
    static scalarField refValue(const fvPatchScalarField& pf, const int code)
    {
        if (code == GS_INLET_OUTLET)
        {
            return refCast<const mixedFvPatchScalarField>(pf).refValue();
        }
        return pf;
    }


public:

    static bool wanted(const fvMesh& mesh)
    {
        const std::string env(getEnv("UMF_GPU_AIR"));
        if (!env.empty()) return env != "0";
        return mesh.solution().subDict("SIMPLE").lookupOrDefault<Switch>("gpu", false);
    }

    gpuAirLoop
    (
        const fvMesh& mesh,
        const volVectorField& U,
        const volScalarField& p_rgh,
        const volScalarField& w,
        const fluidThermo& thermo,
        const compressible::momentumTransportModel& turb,
        const dimensionedVector& g,
        const volScalarField& gh,
        const surfaceScalarField& ghf
    )
    :
        mesh_(mesh),
        nC_(mesh.nCells()),
        nF_(mesh.nInternalFaces()),
        nB_(mesh.nFaces() - mesh.nInternalFaces()),
        lib_(nullptr),
        gs_(nullptr)
    {
        if (Pstream::parRun())
        {
            refuse("a parallel run (the GPU loop is serial: one GPU, no decomposition)");
        }

        std::memset(&ctl_, 0, sizeof(ctl_));
        ctl_.buoyant = 1;
        ctl_.turbulence = 1;
        ctl_.realizable = 1;

        // ------------------------------------------------------- schemes
        const fvSchemes& sch = mesh.schemes();
        if (text(sch.subDict("ddtSchemes"), "default") != "steadyState")
        {
            refuse("a ddt scheme other than steadyState in the air region");
        }
        {
            const dictionary& d = sch.subDict("gradSchemes");
            if (text(d, "default") != "Gauss linear") refuse("gradSchemes default " + text(d, "default"));
            const std::string gU = text(d, "grad(U)");
            if (gU != "Gauss linear")
            {
                IStringStream is(gU);
                const word a(is), b(is), c(is);
                if (a != "cellLimited" || b != "Gauss" || c != "linear") refuse("grad(U) " + gU);
                is >> ctl_.gradULimit;
            }
        }
        {
            const dictionary& d = sch.subDict("divSchemes");
            const std::string dU = text(d, "div(phi,U)");
            if (dU == "bounded Gauss linearUpwind grad(U)") ctl_.convection = GS_LINEAR_UPWIND;
            else if (dU == "bounded Gauss upwind") ctl_.convection = GS_UPWIND;
            else refuse("div(phi,U) " + dU);
            ctl_.bounded = 1;
            for (const char* f : {"div(phi,e)", "div(phi,Ekp)", "div(phi,k)", "div(phi,epsilon)", "div(phi,w)"})
            {
                if (text(d, f) != "bounded Gauss upwind") refuse(std::string(f) + " " + text(d, f));
            }
            ctl_.turbConvection = 1;
            if (text(d, "div(((rho*nuEff)*dev2(T(grad(U)))))") != "Gauss linear")
            {
                refuse("div(((rho*nuEff)*dev2(T(grad(U))))) " + text(d, "div(((rho*nuEff)*dev2(T(grad(U)))))"));
            }
        }
        {
            const std::string lap = text(sch.subDict("laplacianSchemes"), "default");
            const std::string sn = text(sch.subDict("snGradSchemes"), "default");
            if (lap != "Gauss linear " + sn) refuse("laplacian '" + lap + "' with snGrad '" + sn + "'");
            if (sn == "corrected") ctl_.laplacianCorrected = 1;
            else if (sn == "uncorrected") ctl_.laplacianCorrected = 0;
            else
            {
                IStringStream is(sn);
                const word limited(is);
                if (limited != "limited") refuse("snGrad scheme " + sn);
                token tk(is);
                if (tk.isWord() && tk.wordToken() == "corrected") is >> ctl_.laplacianLimit;
                else if (tk.isNumber()) ctl_.laplacianLimit = tk.number();
                else refuse("snGrad scheme " + sn);
                ctl_.laplacianCorrected = 2;
            }
            if (text(sch.subDict("interpolationSchemes"), "default") != "linear")
            {
                refuse("an interpolation scheme other than linear");
            }
        }

        // ------------------------------------------------------- physics
        const volScalarField& he = thermo.he();
        const volScalarField& T = thermo.T();
        if (he.name() != "e") refuse("an energy variable other than e");
        {
            // Measured rather than read: the equation of state and the
            // T(e) relation have to be the affine ones the library applies
            const dictionary& mix = thermo.properties().subDict("mixture");
            const dictionary& eos = mix.subDict("equationOfState");
            if (!eos.found("beta") || !eos.found("rho0") || !eos.found("T0"))
            {
                refuse("an equation of state other than Boussinesq");
            }
            ctl_.rho0 = eos.lookup<scalar>("rho0");
            ctl_.beta = eos.lookup<scalar>("beta");
            ctl_.T0 = eos.lookup<scalar>("T0");
            const volScalarField Cv(thermo.Cv());
            const volScalarField mu(thermo.mu());
            const volScalarField alphaLam(thermo.kappa()/thermo.Cv());
            const volScalarField rho(thermo.rho());
            ctl_.Cv = Cv[0];
            ctl_.mu = mu[0];
            ctl_.alphaLam = alphaLam[0];
            ctl_.eT0 = T[0] - he[0]/ctl_.Cv;
            scalar dT = 0, dRho = 0, dC = 0;
            forAll(T, c)
            {
                dT = max(dT, mag(T[c] - (ctl_.eT0 + he[c]/ctl_.Cv)));
                dRho = max(dRho, mag(rho[c] - ctl_.rho0*(1 - ctl_.beta*(T[c] - ctl_.T0))));
                dC = max(dC, mag(Cv[c] - ctl_.Cv) + mag(mu[c] - ctl_.mu)/ctl_.mu + mag(alphaLam[c] - ctl_.alphaLam)/ctl_.alphaLam);
            }
            if (dT > 1e-8 || dRho > 1e-10 || dC > 1e-10)
            {
                refuse("a thermophysical model other than Boussinesq with constant Cv, mu and kappa");
            }
            ctl_.nu = ctl_.mu/ctl_.rho0;
        }
        for (direction j = 0; j < 3; j++) ctl_.g[j] = g.value()[j];
        // wEqn.H's constants
        ctl_.Dm = 2.5e-5;
        ctl_.Sct = 0.7;
        {
            const IOdictionary mt
            (
                IOobject("momentumTransport", mesh.time().constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false)
            );
            if (word(mt.lookup("simulationType")) != "RAS") refuse("a simulationType other than RAS");
            const dictionary& ras = mt.subDict("RAS");
            if (word(ras.lookup("model")) != "realizableKE") refuse("the RAS model " + word(ras.lookup("model")));
            const dictionary& kc = ras.optionalSubDict("realizableKECoeffs");
            ctl_.A0 = kc.lookupOrDefault<scalar>("A0", 4.0);
            ctl_.C2 = kc.lookupOrDefault<scalar>("C2", 1.9);
            ctl_.sigmak = kc.lookupOrDefault<scalar>("sigmak", 1.0);
            ctl_.sigmaEps = kc.lookupOrDefault<scalar>("sigmaEps", 1.2);
            ctl_.Cmu = 0.09;
            ctl_.boundCmu = 0.09;
            ctl_.kMin = ras.lookupOrDefault<scalar>("kMin", small);
            ctl_.nutMaxCoeff = ras.lookupOrDefault<scalar>("nutMaxCoeff", 1e5);
        }
        {
            // alphat = rho nut/Prt (unityLewisEddyDiffusivity): Prt from the
            // field the model itself produced
            const volScalarField& alphat = mesh.lookupObject<volScalarField>("alphat");
            const volScalarField& nut = mesh.lookupObject<volScalarField>("nut");
            const volScalarField rho(thermo.rho());
            label cm = 0;
            forAll(nut, c) if (nut[c] > nut[cm]) cm = c;
            if (alphat[cm] <= 0) refuse("alphat is not set (no eddy-diffusivity heat flux model?)");
            ctl_.Prt = rho[cm]*nut[cm]/alphat[cm];
            forAll(nut, c)
            {
                if (mag(alphat[c] - rho[c]*nut[c]/ctl_.Prt) > 1e-8*alphat[cm])
                {
                    refuse("a turbulent heat flux model other than rho nut/Prt");
                }
            }
        }

        // ------------------------------------------- models and constraints
        if (Foam::fvModels::New(const_cast<fvMesh&>(mesh)).PtrListDictionary<fvModel>::size())
        {
            refuse("fvModels in the air region");
        }
        if (MRFZones::New(mesh).size()) refuse("MRF zones");
        if (mesh.time().controlDict().lookupOrDefault<bool>("blending", false)) refuse("blending");
        {
            const IOdictionary fc
            (
                IOobject("fvConstraints", mesh.time().system(), mesh, IOobject::READ_IF_PRESENT, IOobject::NO_WRITE, false)
            );
            forAllConstIter(dictionary, fc, iter)
            {
                if (!iter().isDict()) continue;
                const dictionary& d = iter().dict();
                const word type(d.lookup("type"));
                if (type == "limitTemperature")
                {
                    ctl_.TMin = d.lookup<scalar>("min");
                    ctl_.TMax = d.lookup<scalar>("max");
                }
                else if (type != "limitPressure")
                {
                    // limitPressure constrains the field p_rgh, which
                    // pEqn.H never passes to fvConstraints: it has no effect
                    refuse("the fvConstraint " + type);
                }
            }
        }

        // ------------------------------------------------------- controls
        const fvSolution& sol = mesh.solution();
        const dictionary& simple = sol.subDict("SIMPLE");
        if (simple.lookupOrDefault<bool>("frozenFlow", false)) refuse("frozenFlow");
        ctl_.nNonOrthCorr = simple.lookupOrDefault<label>("nNonOrthogonalCorrectors", 0);
        auto eqn = [&](const word& f) { return sol.relaxEquation(f) ? sol.equationRelaxationFactor(f) : 0; };
        ctl_.alphaU = eqn("U");
        ctl_.alphaE = eqn("e");
        ctl_.alphaW = eqn("w");
        ctl_.alphaK = eqn("k");
        ctl_.alphaEps = eqn("epsilon");
        ctl_.alphaP = sol.relaxField("p_rgh") ? sol.fieldRelaxationFactor("p_rgh") : 0;
        if (sol.relaxField("rho") && sol.fieldRelaxationFactor("rho") != 1) refuse("relaxation of rho");
        if (sol.relaxField("p") && sol.fieldRelaxationFactor("p") != 1) refuse("relaxation of p");
        auto lin = [&](const word& f, double& tol, double& rel, int& maxIter)
        {
            const dictionary& d = sol.solverDict(f);
            tol = d.lookupOrDefault<scalar>("tolerance", 1e-6);
            rel = d.lookupOrDefault<scalar>("relTol", 0);
            maxIter = d.lookupOrDefault<label>("maxIter", 1000);
        };
        lin("U", ctl_.UTolerance, ctl_.URelTol, ctl_.UMaxIter);
        lin("p_rgh", ctl_.pTolerance, ctl_.pRelTol, ctl_.pMaxIter);
        lin("e", ctl_.eTolerance, ctl_.eRelTol, ctl_.eMaxIter);
        lin("w", ctl_.wTolerance, ctl_.wRelTol, ctl_.wMaxIter);
        lin("k", ctl_.kTolerance, ctl_.kRelTol, ctl_.kMaxIter);
        lin("epsilon", ctl_.epsTolerance, ctl_.epsRelTol, ctl_.epsMaxIter);
        {
            // optional entries of the pressure solver, named as in gpuSimpleFoam's wind driver
            const dictionary& pd = sol.solverDict("p_rgh");
            ctl_.pSetupInterval = pd.lookupOrDefault<label>("amgxSetupInterval", 20);
            ctl_.pAdaptive = pd.lookupOrDefault<Switch>("amgxAdaptiveSetup", true);
            ctl_.pAdaptFactor = pd.lookupOrDefault<scalar>("amgxAdaptFactor", 3);
        }
        ctl_.pRefCell = -1;
        if (p_rgh.needReference()) refuse("a p_rgh without a fixed-value patch");
        {
            const dictionary rc(simple.subOrEmptyDict("residualControl"));
            auto res = [&](const word& f)
            {
                forAllConstIter(dictionary, rc, iter)
                {
                    if (iter().keyword().match(f)) return readScalar(iter().stream());
                }
                return scalar(-1);
            };
            resU_ = res("U"); resP_ = res("p_rgh"); resE_ = res("e");
            resW_ = res("w"); resK_ = res("k"); resEps_ = res("epsilon");
        }

        // ---------------------------------------------------------- mesh
        std::vector<int> owner(nF_), neighbour(nF_);
        std::vector<double> Sf(3*nF_), corr(3*nF_), dO(3*nF_), dN(3*nF_);
        const vectorField& C = mesh.C();
        const vectorField& Cf = mesh.Cf();
        const surfaceVectorField& corrVec = mesh.nonOrthCorrectionVectors();
        for (label f = 0; f < nF_; f++)
        {
            owner[f] = mesh.owner()[f];
            neighbour[f] = mesh.neighbour()[f];
            for (direction j = 0; j < 3; j++)
            {
                Sf[3*f+j] = mesh.Sf()[f][j];
                corr[3*f+j] = corrVec[f][j];
                dO[3*f+j] = Cf[f][j] - C[owner[f]][j];
                dN[3*f+j] = Cf[f][j] - C[neighbour[f]][j];
            }
        }

        const volScalarField& k = mesh.lookupObject<volScalarField>("k");
        const volScalarField& eps = mesh.lookupObject<volScalarField>("epsilon");
        const volScalarField& nut = mesh.lookupObject<volScalarField>("nut");
        std::vector<int> bCell(nB_), bUType(nB_), bPType(nB_), bKType(nB_), bEpsType(nB_), bNutType(nB_), wallCell(nC_, 0);
        std::vector<double> bSf(3*nB_), bMagSf(nB_), bDelta(nB_), bD(3*nB_), bURef(3*nB_);
        std::vector<double> bKRef(nB_, 0), bEpsRef(nB_, 0), bY(nB_, 0), bZ0(nB_, 0), bCs(nB_, 0);
        std::vector<double> hgh(nC_), hghf(nF_ + nB_);
        bEType_.resize(nB_);
        bWType_.resize(nB_);
        forAll(gh, c) hgh[c] = gh[c];
        for (label f = 0; f < nF_; f++) hghf[f] = ghf[f];
        const atmosphericBoundaryLayer* abl = nullptr;

        forAll(mesh.boundary(), patchi)
        {
            const fvPatch& fvp = mesh.boundary()[patchi];
            const word& pn = fvp.name();
            if (fvp.coupled()) refuse("the coupled patch " + pn);
            const label b0 = fvp.start() - nF_;

            const word uT = U.boundaryField()[patchi].type();
            int uType = -1;
            vectorField URef(U.boundaryField()[patchi]);
            if (uT == "fixedValue" || uT == "noSlip") uType = GS_FIXED_VALUE;
            else if (uT == "zeroGradient") uType = GS_ZERO_GRADIENT;
            else if (uT == "slip") uType = GS_SLIP;
            else if (uT == "symmetry" || uT == "symmetryPlane") uType = GS_SYMMETRY;
            else if (uT == "inletOutlet" || uT == "atmosphericBoundaryLayerVelocity")
            {
                uType = GS_INLET_OUTLET;
                URef = refCast<const mixedFvPatchVectorField>(U.boundaryField()[patchi]).refValue();
            }
            else refuse("the boundary condition " + uT + " on U at patch " + pn);

            const word pT = p_rgh.boundaryField()[patchi].type();
            int pType = -1;
            if (pT == "fixedValue") pType = GS_FIXED_VALUE;
            else if (pT == "fixedFluxPressure") pType = GS_FIXED_FLUX;
            else if (pT == "zeroGradient" || pT == "slip" || pT == "symmetry" || pT == "symmetryPlane") pType = GS_ZERO_GRADIENT;
            else refuse("the boundary condition " + pT + " on p_rgh at patch " + pn);

            const int kt = scalarCode(k.boundaryField()[patchi], "k");
            const int et = scalarCode(eps.boundaryField()[patchi], "epsilon");
            const int eT = scalarCode(T.boundaryField()[patchi], "T");
            const int wT = scalarCode(w.boundaryField()[patchi], "w");
            if (eT == GS_WALL_FUNCTION || wT == GS_WALL_FUNCTION) refuse("a wall function on T or w");

            const word nT = nut.boundaryField()[patchi].type();
            int nt = -1;
            if (nT == "calculated") nt = GS_FIXED_VALUE;
            else if (nT == "zeroGradient" || nT == "slip" || nT == "symmetry" || nT == "symmetryPlane") nt = GS_ZERO_GRADIENT;
            else if (nT == "nutkWallFunction") nt = GS_WALL_FUNCTION;
            else if (nT == "nutAtmosphericBoundaryLayerWallFunction") nt = GS_ABL_WALL_FUNCTION;
            else refuse("the boundary condition " + nT + " on nut at patch " + pn);
            const bool nWall = nt == GS_WALL_FUNCTION || nt == GS_ABL_WALL_FUNCTION;
            if ((kt == GS_WALL_FUNCTION) != nWall || (et == GS_WALL_FUNCTION) != nWall)
            {
                refuse("patch " + pn + " without the matching k, epsilon and nut wall functions together");
            }
            if (nt == GS_WALL_FUNCTION)
            {
                const nutWallFunctionFvPatchScalarField& nw =
                    refCast<const nutWallFunctionFvPatchScalarField>(nut.boundaryField()[patchi]);
                if (ctl_.wfKappa > 0 && (nw.Cmu() != ctl_.wfCmu || nw.kappa() != ctl_.wfKappa || nw.E() != ctl_.wfE))
                {
                    refuse("different nutkWallFunction constants on different patches");
                }
                ctl_.wfCmu = nw.Cmu();
                ctl_.wfKappa = nw.kappa();
                ctl_.wfE = nw.E();
                ctl_.wfYPlusLam = nw.yPlusLam();
            }
            if (nt == GS_ABL_WALL_FUNCTION)
            {
                if (!abl) abl = &atmosphericBoundaryLayer::New(mesh);
                const vectorField cCf(fvp.Cf());
                const scalarField z0s(abl->z0(cCf));
                forAll(fvp, i) bZ0[b0 + i] = z0s[i];
                ctl_.ablCmu = abl->Cmu();
                ctl_.ablKappa = abl->kappa();
            }

            const scalarField kRef(refValue(k.boundaryField()[patchi], kt));
            const scalarField eRef(refValue(eps.boundaryField()[patchi], et));
            const scalarField deltas(fvp.deltaCoeffs());
            const vectorField pCf(fvp.Cf());
            forAll(fvp, i)
            {
                const label b = b0 + i;
                bCell[b] = fvp.faceCells()[i];
                bUType[b] = uType;
                bPType[b] = pType;
                bKType[b] = kt; bEpsType[b] = et; bNutType[b] = nt;
                bEType_[b] = eT; bWType_[b] = wT;
                bKRef[b] = kRef[i];
                bEpsRef[b] = eRef[i];
                if (nWall)
                {
                    bY[b] = turb.yb()[patchi][i];
                    wallCell[bCell[b]] = 1;
                }
                bMagSf[b] = fvp.magSf()[i];
                bDelta[b] = deltas[i];
                hghf[nF_ + b] = ghf.boundaryField()[patchi][i];
                for (direction j = 0; j < 3; j++)
                {
                    bSf[3*b+j] = fvp.Sf()[i][j];
                    bURef[3*b+j] = URef[i][j];
                    bD[3*b+j] = pCf[i][j] - C[bCell[b]][j];
                }
            }
        }

        gsMesh gm;
        std::memset(&gm, 0, sizeof(gm));
        gm.nCells = nC_;
        gm.nInternalFaces = nF_;
        gm.nBoundaryFaces = nB_;
        gm.owner = owner.data();
        gm.neighbour = neighbour.data();
        gm.weights = mesh.weights().primitiveField().cdata();
        gm.Sf = Sf.data();
        gm.magSf = mesh.magSf().primitiveField().cdata();
        gm.nonOrthDeltaCoeffs = mesh.nonOrthDeltaCoeffs().primitiveField().cdata();
        gm.nonOrthCorrectionVectors = corr.data();
        gm.dOwner = dO.data();
        gm.dNeighbour = dN.data();
        const scalarField& cellV = mesh.V();
        gm.V = cellV.cdata();
        gm.bCell = bCell.data();
        gm.bSf = bSf.data();
        gm.bMagSf = bMagSf.data();
        gm.bDeltaCoeffs = bDelta.data();
        gm.bUType = bUType.data();
        gm.bPType = bPType.data();
        gm.bD = bD.data();
        gm.bURef = bURef.data();
        gm.bKType = bKType.data();
        gm.bEpsType = bEpsType.data();
        gm.bNutType = bNutType.data();
        gm.bKRef = bKRef.data();
        gm.bEpsRef = bEpsRef.data();
        gm.bY = bY.data();
        gm.bZ0 = bZ0.data();
        gm.bCs = bCs.data();
        gm.wallCell = wallCell.data();
        gm.bEType = bEType_.data();
        gm.bWType = bWType_.data();
        // alphat on a wall-function patch is rho nut/Prt with the PATCH's Prt (0.85 in Eddy3D's
        // cases), not the model's: read it from the condition itself
        bPrt_.assign(nB_, ctl_.Prt);
        {
            const volScalarField& alphat = mesh.lookupObject<volScalarField>("alphat");
            forAll(alphat.boundaryField(), patchi)
            {
                const fvPatchScalarField& ap = alphat.boundaryField()[patchi];
                // every other condition (calculated, slip, ...) follows the model's Prt
                if (!ap.size() || ap.type() != "compressible::alphatWallFunction") continue;
                OStringStream os;
                ap.write(os);
                IStringStream is(os.str());
                const scalar Prt = dictionary(is).lookupOrDefault<scalar>("Prt", 0.85);
                const label b0 = mesh.boundary()[patchi].start() - nF_;
                forAll(ap, i) bPrt_[b0 + i] = Prt;
            }
        }
        gm.bPrt = bPrt_.data();
        gm.gh = hgh.data();
        gm.ghf = hghf.data();

        // ------------------------------------------------------- library
        lib_ = dlOpen("libgpuSimple.so", false);
        if (!lib_) refuse("libgpuSimple.so cannot be loaded (not built, or no CUDA/AmgX on this machine)");
        decltype(&gsSizes) sizes;
        sym(sizes, "gsSizes");
        int sm, sc, sr;
        sizes(&sm, &sc, &sr);
        if (sm != int(sizeof(gsMesh)) || sc != int(sizeof(gsControls)) || sr != int(sizeof(gsReport)))
        {
            refuse("libgpuSimple.so was built from a different gpuSimple.h than urbanMicroclimateFoam");
        }
        sym(create_, "gsCreate"); sym(setFields_, "gsSetFields"); sym(iterate_, "gsIterate");
        sym(getFields_, "gsGetFields"); sym(setTurbulence_, "gsSetTurbulence");
        sym(getTurbulence_, "gsGetTurbulence"); sym(getNutBoundary_, "gsGetNutBoundary");
        sym(setBuoyant_, "gsSetBuoyant"); sym(getBuoyant_, "gsGetBuoyant");
        sym(destroy_, "gsDestroy"); sym(lastError_, "gsLastError");

        gs_ = create_(&gm, &ctl_);
        if (!gs_) refuse(std::string("GPU set-up failed: ") + lastError_());

        Info<< "GPU air loop: " << nC_ << " cells on the GPU (U, e, p_rgh, w, k, epsilon by "
            << "libgpuSimple; U/e/w/k/epsilon with Jacobi sweeps and p_rgh with AmgX, to the "
            << "case's tolerances)" << endl;
    }

    ~gpuAirLoop()
    {
        if (gs_) destroy_(gs_);
    }

    //- Up to maxIter iterations of the air loop of solveFluid.H, from the
    //  fields as they stand to the fields it leaves, with the sources held;
    //  done counts the iterations of earlier calls in this time step.
    //  Returns the iterations run
    label solve
    (
        volVectorField& U,
        volScalarField& p_rgh,
        surfaceScalarField& phi,
        volScalarField& w,
        volVectorField& netForce,
        volScalarField& rho,
        fluidThermo& thermo,
        const volScalarField& Cf,
        const fvScalarMatrix& eSource,
        const fvScalarMatrix& wSource,
        const label done,
        const label minIter,
        const label maxIter,
        bool& converged
    )
    {
        volScalarField& he = thermo.he();
        const volScalarField& T = thermo.T();
        volScalarField& k = mesh_.lookupObjectRef<volScalarField>("k");
        volScalarField& eps = mesh_.lookupObjectRef<volScalarField>("epsilon");
        volScalarField& nut = mesh_.lookupObjectRef<volScalarField>("nut");
        if (eSource.hasUpper() || wSource.hasUpper())
        {
            FatalErrorInFunction << "GPU air loop: a source with off-diagonal coefficients" << exit(FatalError);
        }

        // ---------------------------------------------------------- pack
        std::vector<double> hU(3*nC_), hphi(nF_ + nB_), Ub(3*nB_), nf(3*nC_);
        forAll(U, c)
        {
            for (direction j = 0; j < 3; j++)
            {
                hU[3*c+j] = U[c][j];
                nf[3*c+j] = netForce[c][j];
            }
        }
        forBoundary(U, [&](const label b, const vector& x) { for (direction j = 0; j < 3; j++) Ub[3*b+j] = x[j]; });
        for (label f = 0; f < nF_; f++) hphi[f] = phi[f];
        forAll(mesh_.boundary(), patchi)
        {
            const label b0 = mesh_.boundary()[patchi].start() - nF_;
            forAll(phi.boundaryField()[patchi], i) hphi[nF_ + b0 + i] = phi.boundaryField()[patchi][i];
        }
        check(setFields_(gs_, hU.data(), p_rgh.primitiveField().cdata(), hphi.data(), Ub.data(), boundary(p_rgh).data()));
        check(setTurbulence_
        (
            gs_, k.primitiveField().cdata(), eps.primitiveField().cdata(), nut.primitiveField().cdata(),
            boundary(k).data(), boundary(eps).data(), boundary(nut).data()
        ));

        // The coupled wall conditions take this time step's solid surface values when they are
        // evaluated; the CPU loop does that while it assembles its first equation
        const_cast<volScalarField&>(T).correctBoundaryConditions();
        w.correctBoundaryConditions();
        // e = Cv (T - eT0) on every face; the inlet value of the
        // inletOutlet faces is this time step's
        auto eOf = [&](const scalar Tx) { return ctl_.Cv*(Tx - ctl_.eT0); };
        std::vector<double> eB(nB_), eRef(nB_), wRef(nB_), hdrag(nC_), eSu(nC_), eSp(nC_), wSu(nC_), wSp(nC_);
        forAll(mesh_.boundary(), patchi)
        {
            const label b0 = mesh_.boundary()[patchi].start() - nF_;
            const fvPatchScalarField& Tp = T.boundaryField()[patchi];
            const fvPatchScalarField& wp = w.boundaryField()[patchi];
            if (!Tp.size()) continue;
            const scalarField Tr(refValue(Tp, bEType_[b0]));
            const scalarField wr(refValue(wp, bWType_[b0]));
            // The energy's face values as the CPU loop's first matrix finds them: fixedEnergy
            // takes this time step's temperature when the matrix is built, every other condition
            // still holds what the last thermo.correct() left (the non-orthogonal correction's
            // gradient reads them; the GPU evaluates them after it, as OpenFOAM does)
            const bool fixedT = isA<fixedValueFvPatchScalarField>(Tp);
            const fvPatchScalarField& hep = he.boundaryField()[patchi];
            forAll(Tp, i)
            {
                eB[b0 + i] = fixedT ? eOf(Tp[i]) : hep[i];
                eRef[b0 + i] = eOf(Tr[i]);
                wRef[b0 + i] = wr[i];
            }
        }
        forAll(Cf, c)
        {
            hdrag[c] = Cf[c];
            // EEqn == S is EEqn - S: S's diagonal and source change sign
            // (a matrix built from explicit sources only has no diagonal)
            eSp[c] = eSource.hasDiag() ? -eSource.diag()[c] : 0;
            eSu[c] = -eSource.source()[c];
            wSp[c] = wSource.hasDiag() ? -wSource.diag()[c] : 0;
            wSu[c] = -wSource.source()[c];
        }
        check(setBuoyant_
        (
            gs_, he.primitiveField().cdata(), eB.data(), eRef.data(),
            w.primitiveField().cdata(), boundary(w).data(), wRef.data(),
            rho.primitiveField().cdata(), boundary(rho).data(),
            nf.data(), hdrag.data(), eSu.data(), eSp.data(), wSu.data(), wSp.data()
        ));

        // ---------------------------------------------------------- loop
        gsReport rep;
        label iter = 0;
        converged = false;
        const char* cmpt[3] = {"Ux", "Uy", "Uz"};
        while ((!converged || done + iter < minIter) && iter < maxIter)
        {
            check(iterate_(gs_, &rep));
            iter++;
            Info<< "Internal iteration number: " << done + iter << nl;
            for (int j = 0; j < 3; j++)
            {
                Info<< "GPU:  Solving for " << cmpt[j] << ", Initial residual = " << rep.UInitial[j]
                    << ", Final residual = " << rep.UFinal[j] << ", No Iterations " << rep.UIters[j] << nl;
            }
            auto line = [&](const char* f, const double r0, const double r1, const int n)
            {
                Info<< "GPU:  Solving for " << f << ", Initial residual = " << r0
                    << ", Final residual = " << r1 << ", No Iterations " << n << nl;
            };
            line("e", rep.eInitial, rep.eFinal, rep.eIters);
            line("p_rgh", rep.pInitial, rep.pFinal, rep.pIters);
            line("w", rep.wInitial, rep.wFinal, rep.wIters);
            line("epsilon", rep.epsInitial, rep.epsFinal, rep.epsIters);
            line("k", rep.kInitial, rep.kFinal, rep.kIters);
            Info<< endl;
            auto ok = [](const double r, const scalar bar) { return bar < 0 || r < bar; };
            converged =
                ok(max(rep.UInitial[0], max(rep.UInitial[1], rep.UInitial[2])), resU_)
             && ok(rep.pInitial, resP_) && ok(rep.eInitial, resE_) && ok(rep.wInitial, resW_)
             && ok(rep.kInitial, resK_) && ok(rep.epsInitial, resEps_)
             && (resU_ >= 0 || resP_ >= 0 || resE_ >= 0 || resW_ >= 0 || resK_ >= 0 || resEps_ >= 0);
        }

        // -------------------------------------------------------- unpack
        std::vector<double> hp(nC_), he_(nC_), hw(nC_), hrho(nC_), hk(nC_), heps(nC_), hnut(nC_);
        std::vector<double> pB(nB_), wB(nB_), rhoB(nB_), nutB(nB_);
        check(getFields_(gs_, hU.data(), hp.data(), hphi.data()));
        check(getTurbulence_(gs_, hk.data(), heps.data(), hnut.data()));
        check(getNutBoundary_(gs_, nutB.data()));
        check(getBuoyant_(gs_, he_.data(), hw.data(), hrho.data(), nf.data(), pB.data(), eB.data(), wB.data(), rhoB.data()));
        forAll(U, c)
        {
            U[c] = vector(hU[3*c], hU[3*c+1], hU[3*c+2]);
            netForce[c] = vector(nf[3*c], nf[3*c+1], nf[3*c+2]);
            p_rgh[c] = hp[c];
            he[c] = he_[c];
            w[c] = hw[c];
            k[c] = hk[c];
            eps[c] = heps[c];
            nut[c] = hnut[c];
        }
        for (label f = 0; f < nF_; f++) phi[f] = hphi[f];
        forAll(mesh_.boundary(), patchi)
        {
            const label b0 = mesh_.boundary()[patchi].start() - nF_;
            forAll(phi.boundaryFieldRef()[patchi], i) phi.boundaryFieldRef()[patchi][i] = hphi[nF_ + b0 + i];
        }
        U.correctBoundaryConditions();
        netForce.correctBoundaryConditions();
        setBoundary(p_rgh, pB, nF_);
        // The faces' energy as the loop left it, and its temperature: thermo.correct() then
        // leaves what the CPU loop's last iteration does (a mixed temperature condition's
        // face one energy solve behind its cell)
        setBoundary(he, eB, nF_);
        for (double& x : eB) x = ctl_.eT0 + x/ctl_.Cv;
        setBoundary(const_cast<volScalarField&>(T), eB, nF_);
        thermo.correct();
        rho = thermo.rho();
        w.correctBoundaryConditions();
        k.correctBoundaryConditions();
        setBoundary(nut, nutB, nF_);
        // epsilonWallFunction's own update needs the model's G, which exists
        // only inside the model's correct(); it leaves the cell value
        forAll(eps.boundaryField(), patchi)
        {
            fvPatchScalarField& pf = eps.boundaryFieldRef()[patchi];
            if (pf.type() == "epsilonWallFunction") pf == pf.patchInternalField();
            else pf.evaluate();
        }
        return iter;
    }
};

} // End namespace Foam

#endif
