/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2013-2024 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Description
    Restores OpenFOAM 12's cell-product explicit viscous-stress correction in
    Foam::linearViscousStress::DivDevTau:
        fvc::dotInterpolate(Sf, -(alpha*rho*nuEff)*dev2(T(grad(U))))
    OpenFOAM 13/14 (commit 6592798c, OpenFOAM/OpenFOAM-13#2) split this into
    separate face interpolations of (alpha*rho*nuEff) and dev2(T(grad(U))),
    which blows up realizableKE at sharp building-ground corners where nuEff
    jumps across a face.

\*---------------------------------------------------------------------------*/

#ifdef linearViscousStress_H
#error "linearViscousStress.H was included before linearViscousStressOf12.H; OF12 DivDevTau override would be skipped."
#endif
#define linearViscousStress_H

#include "fvcGrad.H"
#include "fvcDiv.H"
#include "fvmLaplacian.H"
#include "fvcSnGrad.H"

namespace Foam
{

template<class BasicMomentumTransportModel>
class linearViscousStress
:
    public BasicMomentumTransportModel
{
protected:

    template<class RhoFieldType>
    tmp<fvVectorMatrix> DivDevTau
    (
        const RhoFieldType& rho,
        volVectorField& U
    ) const
    {
        const surfaceScalarField alphaRhoNuEff
        (
            fvc::interpolate(this->alpha_*rho*this->nuEff())
        );

        const fvVectorMatrix divDevTauCorr
        (
            this->divDevTauCorr
            (
                fvc::dotInterpolate
                (
                    this->mesh().Sf(),
                    -(this->alpha_*rho*this->nuEff())*dev2(T(fvc::grad(U)))
                ),
                U
            )
        );

        return divDevTauCorr - fvm::laplacian(alphaRhoNuEff, U);
    }


public:

    typedef typename BasicMomentumTransportModel::alphaField alphaField;
    typedef typename BasicMomentumTransportModel::rhoField rhoField;

    linearViscousStress
    (
        const word& modelName,
        const alphaField& alpha,
        const rhoField& rho,
        const volVectorField& U,
        const surfaceScalarField& alphaRhoPhi,
        const surfaceScalarField& phi,
        const viscosity& viscosity
    )
    :
        BasicMomentumTransportModel
        (
            modelName,
            alpha,
            rho,
            U,
            alphaRhoPhi,
            phi,
            viscosity
        )
    {}

    virtual ~linearViscousStress()
    {}

    virtual bool read() = 0;

    virtual tmp<surfaceVectorField> devTau() const
    {
        const surfaceScalarField alphaRhoNuEff
        (
            fvc::interpolate(this->alpha_*this->rho_*this->nuEff())
        );

        return surfaceVectorField::New
        (
            this->groupName("devTau"),
           -alphaRhoNuEff
           *(
               fvc::dotInterpolate(this->mesh().nf(), dev2(T(fvc::grad(this->U_))))
             + fvc::snGrad(this->U_)
            )
        );
    }

    virtual tmp<fvVectorMatrix> divDevTau(volVectorField& U) const
    {
        return DivDevTau(this->rho_, U);
    }

    virtual tmp<fvVectorMatrix> divDevTau
    (
        const volScalarField& rho,
        volVectorField& U
    ) const
    {
        return DivDevTau(rho, U);
    }

    virtual void correct() = 0;
};

} // End namespace Foam
