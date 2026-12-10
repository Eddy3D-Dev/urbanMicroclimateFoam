{
    if (!gpuSol.set(i) && !gpuSolRefused[i] && gpuSolid::wanted(mesh))
    {
        try
        {
            gpuSol.set(i, new gpuSolid(mesh));
        }
        catch (const std::string& why)
        {
            gpuSolRefused[i] = true;
            Info<< "gpuSolid: region " << mesh.name() << " stays on the CPU (" << why << ")" << endl;
        }
    }

    TimeState pts(runTime); //store time state

    runTime.setTime(pts.value()-pts.deltaTValue(),pts.timeIndex()-1);
    runTime.setDeltaT(pts.deltaTValue() * initialSolidTimestepFactor);

    scalar solidInternalTime = 0;
    scalar timeToOutput = pts.deltaTValue();
    bool timeStepDecrease = false;

    scalar timeAfterLastRadUpdate = 0;

    // where a solid region spends its time: what a GPU port would have to cover
    clockTime solidClock;
    scalar tMaterials = 0, tPc = 0, tTs = 0;
    // inside the material update: building the models from their dictionaries, the cell loops,
    // and the boundary updates after them
    scalar tMatBuild = 0, tMatCells = 0, tMatTail = 0;
    label nMatUpdates = 0;

    //store old T//////////
    PtrList<volScalarField> T_old(fluidRegions.size());
    forAll(fluidRegions, i)
    {
        fluidThermo& thermo = thermoFluid[i];
        T_old.set
        (
            i,
            new volScalarField(thermo.T())
        );
    }
    ///////////////////////

    while ( solidInternalTime < pts.deltaTValue() )
    {
        Info << nl << "Time = " << runTime.name() << ", deltaT = " << runTime.deltaT().value() << endl;
        Info << "solidInternalTime: " << solidInternalTime << endl;
        //pc.storePrevIter();
        //Ts.storePrevIter();

        solidClock.timeIncrement();
        #include "updatebuildingMaterials.H"
        tMaterials += solidClock.timeIncrement();

        //store values from previous timestep (for mixed form moisture equation)
        volScalarField ws_old("ws_old", ws);
        volScalarField pc_old("pc_old", pc);
        volScalarField Ts_old("Ts_old", Ts);

        //store values from previous Picard iteration
        volScalarField ws_n("ws_n", ws);
        volScalarField pc_n("pc_n", pc);
        volScalarField Ts_n("Ts_n", Ts);

        for (int nInternalIter=1; nInternalIter<=nInternalIterMax; nInternalIter++) //starting Picard iteration
        {

            //Moisture transfer////////////
            solidClock.timeIncrement();
            #include "pcEqn.H"
            tPc += solidClock.timeIncrement();

            //Firstly, test if all pc values are valid
            if (gMax(pc) >= 0 || gMax(pc.boundaryField()) >= 0)
            {
                Info << "This is going to crash (pc)! Decreasing timestep and reverting fields..." << endl;
                Info << "Error: gMax(pc): " << gMax(pc) << ", gMax(pc.boundaryField()): " << gMax(pc.boundaryField()) << endl;
                timeStepDecrease = true;
                #include "setSolidRegionDeltaT.H"
                #include "revertValues.H"
                break;
            }
            pc.correctBoundaryConditions();
            ///////////////////////////////

            //Heat transfer////////////////
            solidClock.timeIncrement();
            #include "TsEqn.H"
            tTs += solidClock.timeIncrement();
            //Firstly, test if all Ts values are valid
            if (gMin(Ts) <= 0 || gMin(Ts.boundaryField()) <= 0
                || gMax(Ts) >= 423.15 || gMax(Ts.boundaryField()) >= 423.15)
            {
                Info << "This is going to crash (Ts)! Decreasing timestep and reverting fields..." << endl;
                timeStepDecrease = true;
                #include "setSolidRegionDeltaT.H"
                #include "revertValues.H"
                break;
            }
            Ts.correctBoundaryConditions();
            ///////////////////////////////


            //Convergence test/////////////

            //update values for convergence test
            solidClock.timeIncrement();
            #include "updatebuildingMaterials.H"
            tMaterials += solidClock.timeIncrement();

            //convergence test
            #include "checkConvergence.H"
            ///////////////////////////////
        }

        if (timeStepDecrease == false)
        {
            #include "solidContinuityErrs.H"

            solidInternalTime += runTime.deltaT().value();
            timeToOutput = pts.deltaTValue() - solidInternalTime;
            timeAfterLastRadUpdate += runTime.deltaT().value();
            if (timeToOutput >= 0.0)
            {
                runTime.setTime(runTime.value()+runTime.deltaT().value(),runTime.timeIndex()+1);
                //runTime++;  //using this creates problems when writeInterval != 1
            }
            //v12: only adjust deltaT if there's more sub-stepping to do,
            //     otherwise timeToOutput=0 causes deltaT=0 -> FPE on write
            if (timeToOutput > SMALL)
            {
                #include "setSolidRegionDeltaT.H"
            }
        }

        if (timeToOutput > 0.0 && timeAfterLastRadUpdate >= 600.0)
        {
            //update thermal radiation fluxes
            forAll(fluidRegions, i)
            {
                Info << "Updating T boundary fields..." << endl;
                fluidThermo& thermo = thermoFluid[i];
                thermo.T().correctBoundaryConditions();
            }
            if (vegRegions.size() > 0)
            {
                forAll(vegRegions, i)
                {
                    Info << "Updating T boundary fields..." << endl;
                    volScalarField& vegT = TVeg[i];
                    vegT.correctBoundaryConditions();
                    Info << "Updating long-wave radiation heat transfer for region: " << vegRegions[i].name() << endl;
                    radiationModel& rad = radiation2[i];
                    rad.correct();
                }
            }
            else
            {
                forAll(fluidRegions, i)
                {
                    Info << "Updating long-wave radiation heat transfer for region: " << fluidRegions[i].name() << endl;
                    radiationModel& rad = radiation[i];
                    rad.correct();
                }
            }
            timeAfterLastRadUpdate = 0;
        }

        Info << "timeToOutput: " << timeToOutput << endl;
    }

    //restore old T////////
    forAll(fluidRegions, i)
    {
        fluidThermo& thermo = thermoFluid[i];

        volScalarField::Boundary& TBf = thermo.T().boundaryFieldRef();
        const volScalarField::Boundary& refTBf = T_old[i].boundaryField();

        forAll(TBf, patchi)
        {
            //restore patch value fields
            forAll(TBf[patchi], facei)
            {
                TBf[patchi][facei] = refTBf[patchi][facei];
            }

            //restore patch refValue fields
            if
            (
                isA<mixedFvPatchScalarField>(TBf[patchi])
             && isA<mixedFvPatchScalarField>(refTBf[patchi])
            )
            {
                refCast<mixedFvPatchScalarField>
                (TBf[patchi]).refValue() =
                refCast<const mixedFvPatchScalarField>
                (refTBf[patchi]).refValue();
            }
        }
    }
    forAll(vegRegions, i)
    {
        volScalarField& vegT = TVeg[i];
        vegT.correctBoundaryConditions();
    }
    ///////////////////////

    Info<< "Phase clock: solid region " << solidRegions[i].name() << " " << mesh.nCells()
        << " cells, total " << solidClock.elapsedTime() << " s, materials " << tMaterials
        << " s, pc equation " << tPc << " s, Ts equation " << tTs << " s" << nl
        << "Material clock: " << nMatUpdates << " updates, building the models " << tMatBuild
        << " s, cell loops " << tMatCells << " s, boundary updates " << tMatTail << " s" << endl;

    runTime.TimeState::operator=(pts); //restore time state
}


