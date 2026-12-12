simpleControlFluid simpleControlFluid(fluidRegions[i]);

runTime.setTime(runTime.value(),1);
TimeState pts(runTime); //store time state

// The whole loop on the GPU when the case asks for it and the library takes
// it; a refusal is printed once and the loop below runs instead, unless
// -gpuAir was given: then a refusal stops the run
bool gpuAirDone = false;
const bool gpuAirRequired = args.optionFound("gpuAir");
if ((gpuAirLoop::wanted(mesh) || gpuAirRequired) && !gpuAirRefused[i])
{
    thermo.T().correctBoundaryConditions();
    turb.predict();
    fluidThermophys.predict();
    try
    {
        if (!gpuAir.set(i))
        {
            gpuAir.set(i, new gpuAirLoop(mesh, U, p_rgh, w, thermo, turb, g, gh, ghf));
        }
    }
    catch (const std::string& why)
    {
        if (gpuAirRequired)
        {
            FatalErrorInFunction
                << "GPU air loop not used for region " << mesh.name() << ": " << why.c_str() << nl
                << "    -gpuAir was given, so the air loop does not fall back to the CPU."
                << exit(FatalError);
        }
        gpuAirRefused[i] = true;
        Info<< "GPU air loop not used for region " << mesh.name() << ": "
            << why.c_str() << nl << "Running the air loop on the CPU." << endl;
    }
    if (gpuAir.set(i))
    {
        // The grass and vegetation models follow the air every gpuSourceInterval iterations
        // (the CPU loop: every iteration); 1 reproduces the CPU loop's order exactly
        const label interval = max(simple.lookupOrDefault<label>("gpuSourceInterval", 10), label(1));
        volScalarField& he = thermo.he();
if (getEnv("UMF_AIR_DEBUG") == "1") forAll(mesh.boundary(), dbgP) { if (isA<wallFvPatch>(mesh.boundary()[dbgP])) Info<< "AIRDBG gpu-before " << mesh.boundary()[dbgP].name() << " mean T_w " << average(thermo.T().boundaryField()[dbgP]) << " mean rho_w " << average(rho.boundaryField()[dbgP]) << " mean thermo rho_w " << average(thermo.rho()().boundaryField()[dbgP]) << " mean he_w " << average(thermo.he().boundaryField()[dbgP]) << " mean alphat_w " << average(mesh.lookupObject<volScalarField>("alphat").boundaryField()[dbgP]) << " mean nut_w " << average(mesh.lookupObject<volScalarField>("nut").boundaryField()[dbgP]) << endl; }
        label done = 0;
        bool conv = false;
        while ((!conv || done < minFluidIteration) && done < maxFluidIteration)
        {
            fvScalarMatrix eSource(he, dimEnergy/dimTime);
            eSource += rad.Sh(thermo, he);
            eSource += sol.Sh(thermo, he);
            eSource += gra.Sh();
            eSource += veg.Sh();
            fvScalarMatrix wSource(w, dimMass/dimTime);
            wSource += gra.Sw();
            wSource += veg.Sq();
            const volScalarField Cf("Cf", gra.Cf() + veg.Cf());
            done += gpuAir[i].solve
            (
                U, p_rgh, phi, w, netForce, rho, thermo, Cf, eSource, wSource,
                done, label(minFluidIteration), min(interval, label(maxFluidIteration) - done), conv
            );
            p = p_rgh + rho*gh;
            gra.correct(thermo.T(), w, U);
            veg.correct(U, thermo.T(), w);
            fluidThermophys.predict();
        }
        Info<< "GPU air loop: " << done << " iterations" << endl;
if (getEnv("UMF_AIR_DEBUG") == "1") forAll(mesh.boundary(), dbgP) { if (isA<wallFvPatch>(mesh.boundary()[dbgP])) Info<< "AIRDBG gpu-after " << mesh.boundary()[dbgP].name() << " mean T_w " << average(thermo.T().boundaryField()[dbgP]) << " mean rho_w " << average(rho.boundaryField()[dbgP]) << " mean thermo rho_w " << average(thermo.rho()().boundaryField()[dbgP]) << " mean he_w " << average(thermo.he().boundaryField()[dbgP]) << " mean alphat_w " << average(mesh.lookupObject<volScalarField>("alphat").boundaryField()[dbgP]) << " mean nut_w " << average(mesh.lookupObject<volScalarField>("nut").boundaryField()[dbgP]) << endl; }
        gpuAirDone = true;
    }
}

while (!gpuAirDone && (simpleControlFluid.run(runTime) || runTime.timeIndex() <= minFluidIteration) && runTime.timeIndex() <= maxFluidIteration)
{
//  Pressure-velocity SIMPLE corrector
    Info << "Internal iteration number: " << runTime.timeIndex() << endl;

    if(!simple.lookupOrDefault<bool>("frozenFlow", 0))
    {
        p_rgh.storePrevIter();
        rho.storePrevIter();

        //v12
        thermo.T().correctBoundaryConditions();

        //v12: predict before equations (updates alphat = rho*nut/Prt)
        turb.predict();
        fluidThermophys.predict();

        {
if (getEnv("UMF_AIR_DEBUG") == "1") forAll(mesh.boundary(), dbgP) { if (isA<wallFvPatch>(mesh.boundary()[dbgP])) Info<< "AIRDBG cpu-before " << mesh.boundary()[dbgP].name() << " mean T_w " << average(thermo.T().boundaryField()[dbgP]) << " mean rho_w " << average(rho.boundaryField()[dbgP]) << " mean thermo rho_w " << average(thermo.rho()().boundaryField()[dbgP]) << " mean he_w " << average(thermo.he().boundaryField()[dbgP]) << " mean alphat_w " << average(mesh.lookupObject<volScalarField>("alphat").boundaryField()[dbgP]) << " mean nut_w " << average(mesh.lookupObject<volScalarField>("nut").boundaryField()[dbgP]) << endl; }
            #include "UEqn.H"
            #include "EEqn.H"
if (getEnv("UMF_AIR_DEBUG") == "1") forAll(mesh.boundary(), dbgP) { if (isA<wallFvPatch>(mesh.boundary()[dbgP])) Info<< "AIRDBG cpu-afterE " << mesh.boundary()[dbgP].name() << " mean T_w " << average(thermo.T().boundaryField()[dbgP]) << " mean rho_w " << average(rho.boundaryField()[dbgP]) << " mean thermo rho_w " << average(thermo.rho()().boundaryField()[dbgP]) << " mean he_w " << average(thermo.he().boundaryField()[dbgP]) << " mean alphat_w " << average(mesh.lookupObject<volScalarField>("alphat").boundaryField()[dbgP]) << " mean nut_w " << average(mesh.lookupObject<volScalarField>("nut").boundaryField()[dbgP]) << endl; }
            #include "pEqn.H"
if (getEnv("UMF_AIR_DEBUG") == "1") forAll(mesh.boundary(), dbgP) { if (isA<wallFvPatch>(mesh.boundary()[dbgP])) Info<< "AIRDBG cpu-afterP " << mesh.boundary()[dbgP].name() << " mean T_w " << average(thermo.T().boundaryField()[dbgP]) << " mean rho_w " << average(rho.boundaryField()[dbgP]) << " mean thermo rho_w " << average(thermo.rho()().boundaryField()[dbgP]) << " mean he_w " << average(thermo.he().boundaryField()[dbgP]) << " mean alphat_w " << average(mesh.lookupObject<volScalarField>("alphat").boundaryField()[dbgP]) << " mean nut_w " << average(mesh.lookupObject<volScalarField>("nut").boundaryField()[dbgP]) << endl; }

            #include "wEqn.H"
        }

        gra.correct(thermo.T(), w, U);

        // Solve vegetation energy balance
        veg.correct(U, thermo.T(), w);

        turb.correct();
        fluidThermophys.correct();
    }

    Info << nl;
}

Info<< nl << fluidRegions[i].name() << " region solution ended in "
    << runTime.timeIndex()-1 << " iterations" << nl << endl;

runTime.TimeState::operator=(pts); //restore time state

//v12
{
    thermo.T().correctBoundaryConditions();
}
Info << "Updating long-wave radiation heat transfer for region: " << fluidRegions[i].name() << endl;
const scalar tAirLoop = runTime.elapsedClockTime();
rad.correct();
const scalar tRad = runTime.elapsedClockTime();
Info << "Updating short-wave radiation heat transfer for region: " << fluidRegions[i].name() << endl;
sol.correct();
// Where a time step goes (wall clock, whole seconds from the run's start)
Info<< "Phase clock: air loop done at " << tAirLoop << " s, longwave radiation "
    << tRad - tAirLoop << " s, solar load " << runTime.elapsedClockTime() - tRad << " s" << endl;

gcr.correctBoundaryConditions();
