#ifndef _FLUID_SOLVER_H_
#define _FLUID_SOLVER_H_

#include "Subgrid.h"

class FluidSolver {
    public:
        float timeStep = 0.016f;
        float initialDensity = 0.0f;
        float diffusionRate = 0.01f; // old: 0.01f
        Vec2 initialVelocity = {0.0f, 10.0f};
        int gaussSeidelIterations = 3;
        float gridSpacing = 1.0f;
        float pressureOverRelaxation = 1.9f;

        FluidSolver() = default;

        void Step(Subgrid& subgrid);
        void Diffusion(Subgrid& subgrid);

    private:
        ValueField divergenceField;
        ValueField pressureField;

        void EnsureScratchFields(const Subgrid& subgrid);
        int ComputeAdvectionSubsteps(const Subgrid& subgrid, float dt) const;

        void Advection(Subgrid& subgrid);
        void ClearDivergence(Subgrid& subgrid);
};

#endif
