/*---------------------------------------------------------------------------*\
License
    This file is part of urbanMicroclimateFoam, distributed under the GNU
    General Public License version 3 or later (see LICENSE).

Description
    Per-cell value of one simplifiedVegetation coefficient.

    Every cell gets the value of the coefficient dictionary, and the cells of
    a vegetation type the value of that type:

        simplifiedVegetationCoeffs
        {
            rsMin   [0 -1 1 0 0 0 0] 150;       // every tree
            ...
            types                               // optional
            {
                oak
                {
                    cellZone    vegetation_1;
                    rsMin       [0 -1 1 0 0 0 0] 220;
                }
            }
        }

    A type may set Cd, C, l, rsMin, nEvapSides and kc, and keeps the value
    above for what it leaves out. Where zones overlap the later type wins, as
    in setFields. The solver and calcLAI both read the types through here.

    A case with types should select vegetationModel simplifiedVegetationTypes.
    It is the same model, but a build that predates the types does not know the
    name and stops, where it would silently ignore the types sub-dictionary.

\*---------------------------------------------------------------------------*/

#ifndef vegetationCoeff_H
#define vegetationCoeff_H

#include "fvMesh.H"
#include "dimensionedScalar.H"
#include "wordList.H"

namespace Foam
{
namespace vegetation
{

inline scalarField vegetationCoeff
(
    const fvMesh& mesh,
    const dictionary& coeffs,
    const word& name,
    const dimensionedScalar& base
)
{
    scalarField values(mesh.nCells(), base.value());

    if (!coeffs.found("types"))
    {
        return values;
    }

    const wordList known
    ({
        "cellZone", "Cd", "C", "l", "rsMin", "nEvapSides", "kc"
    });

    const dictionary& types = coeffs.subDict("types");

    forAllConstIter(dictionary, types, iter)
    {
        const dictionary& type = types.subDict(iter().keyword());

        forAllConstIter(dictionary, type, entryIter)
        {
            if (findIndex(known, word(entryIter().keyword())) == -1)
            {
                FatalIOErrorInFunction(type)
                    << "Vegetation type " << iter().keyword()
                    << " cannot set " << entryIter().keyword()
                    << ". Valid entries: " << known
                    << exit(FatalIOError);
            }
        }

        const word zoneName(type.lookup("cellZone"));
        const label zonei = mesh.cellZones().findIndex(zoneName);

        if (zonei == -1)
        {
            FatalIOErrorInFunction(type)
                << "Vegetation type " << iter().keyword()
                << ": no cellZone " << zoneName << " in region "
                << mesh.name() << ". Valid zones: "
                << mesh.cellZones().toc()
                << exit(FatalIOError);
        }

        if (type.found(name))
        {
            const scalar value
            (
                dimensionedScalar(name, base.dimensions(), type).value()
            );

            const labelList& cells = mesh.cellZones()[zonei];

            forAll(cells, i)
            {
                values[cells[i]] = value;
            }
        }
    }

    return values;
}

} // End namespace vegetation
} // End namespace Foam

#endif

// ************************************************************************* //
