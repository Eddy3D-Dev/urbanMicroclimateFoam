//Construct gravity flux
dimensionedScalar rhol
(
   "rhol",
   dimMass/dimVolume,
   scalar(1000)
);

surfaceScalarField phiG =  (fvc::interpolate(Krel,"Krel")*rhol*g) & mesh.Sf();


if (gpuSol.set(i))
{
    // same equation as below, assembled and solved on the GPU (solid/gpuSolid.H)
    const bool mixed = (pcEqnForm == "mixed");
    const volScalarField gamPc("gamPc", Krel + K_v);
    const scalarField pc_ss((ws_old.primitiveField() - ws_n.primitiveField())/runTime.deltaTValue());
    gpuSol[i].solve
    (
        pc, mixed ? pc_n.primitiveField() : pc.oldTime().primitiveField(), Crel,
        gamPc, K_pt, Ts, Krel, nullptr, rhol.value()*g.value(),
        mixed ? &pc_ss : nullptr, runTime.deltaTValue()
    );
}
else if(pcEqnForm == "mixed")
{
    //using mixed form for moisture equation - see suGWFoam
    dimensionedScalar rDeltaT = 1.0/runTime.deltaT();
    volScalarField pc_ss = rDeltaT*(ws_old - ws_n); //additional source term appearing due to dw/dt

    pc.oldTimeRef() = pc_n; //Tricking OpenFOAM to use pc value from previous Picard iteration

    fvScalarMatrix pcEqn
    (
        Crel*fvm::ddt(pc)
        ==
        fvm::laplacian(Krel+K_v,pc,"laplacian(Krel,pc)")
        +fvc::laplacian(K_pt,Ts,"laplacian(Krel,pc)")
        -fvc::div(phiG)
        +pc_ss
    );
    pcEqn.solve();

    pc.oldTimeRef() = pc_old; //restoring pc.oldTime()
}
else
{
    fvScalarMatrix pcEqn
    (
        Crel*fvm::ddt(pc)
        ==
        fvm::laplacian(Krel+K_v,pc,"laplacian(Krel,pc)")
        +fvc::laplacian(K_pt,Ts,"laplacian(Krel,pc)")
        -fvc::div(phiG)
    );
    pcEqn.solve();
}
