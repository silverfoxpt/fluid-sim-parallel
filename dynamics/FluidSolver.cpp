#include "FluidSolver.h"

#include <algorithm>
#include <cmath>

void FluidSolver::EnsureScratchFields(const Subgrid& subgrid) {
    const int totalRows = subgrid.GetLocalTotalRows();
    const int totalCols = subgrid.GetLocalTotalCols();

    if (divergenceField.rows != totalRows || divergenceField.cols != totalCols) {
        divergenceField = ValueField(totalRows, totalCols, 0.0f);
    }

    if (pressureField.rows != totalRows || pressureField.cols != totalCols) {
        pressureField = ValueField(totalRows, totalCols, 0.0f);
    }
}

int FluidSolver::ComputeAdvectionSubsteps(const Subgrid& subgrid, float dt) const {
    const VectorField& velocity = subgrid.VelocityCurrent();
    const int localRows = subgrid.GetLocalInteriorRows();
    const int localCols = subgrid.GetLocalInteriorCols();
    const int halo = subgrid.GetHaloWidth();

    float localMaxSpeed = 0.0f;
    for (int r = 0; r < localRows; ++r) {
        for (int c = 0; c < localCols; ++c) {
            const Vec2 v = velocity.GetVector(r + halo, c + halo);
            const float speed = std::sqrt(v.x * v.x + v.y * v.y);
            localMaxSpeed = std::max(localMaxSpeed, speed);
        }
    }

    float globalMaxSpeed = localMaxSpeed;
    MPI_Allreduce(
        &localMaxSpeed,
        &globalMaxSpeed,
        1,
        MPI_FLOAT,
        MPI_MAX,
        subgrid.GetCartesianComm()
    );

    const float maxDisplacement = (globalMaxSpeed * dt) / std::max(1.0f, gridSpacing);
    const float haloReach = static_cast<float>(std::max(1, halo));
    const int steps = static_cast<int>(std::ceil(maxDisplacement / haloReach));
    return std::max(1, steps);
}

void FluidSolver::Step(Subgrid& subgrid) {
    // Add any additionals test conditions here
    ValueField& currentDensity = subgrid.DensityCurrent();
    VectorField& currentVelocity = subgrid.VelocityCurrent();

    const int rows = subgrid.GetLocalInteriorRows();
    const int cols = subgrid.GetLocalInteriorCols();
    const int halo = subgrid.GetHaloWidth();

    const int offset = 10;
    const int rowStart = std::max(0, rows / 2 - offset);
    const int rowEnd = std::min(rows, rows / 2 + offset);
    const int colStart = std::max(0, cols / 2 - offset);
    const int colEnd = std::min(cols, cols / 2 + offset);

    for (int i = rowStart; i < rowEnd; ++i) {
        for (int j = colStart; j < colEnd; ++j) {
            currentDensity.SetValue(i + halo, j + halo, 1.0f);
        }
    }

    const int centerCol = cols / 2;
    const int maxRow = std::min(rows - 1, rows / 2 + offset - 1);
    if (centerCol >= 0 && centerCol < cols && maxRow >= 1) {
        for (int i = maxRow; i >= 1; --i) {
            currentVelocity.SetVector(i + halo, centerCol + halo, initialVelocity);
        }
    }

    Diffusion(subgrid);
    Advection(subgrid);
    ClearDivergence(subgrid);
}

void FluidSolver::Diffusion(Subgrid& subgrid) {
    ValueField& current = subgrid.DensityCurrent();
    ValueField& next = subgrid.DensityNext();

    const int localRows = subgrid.GetLocalInteriorRows();
    const int localCols = subgrid.GetLocalInteriorCols();
    const int halo = subgrid.GetHaloWidth();

    const float alpha = diffusionRate * timeStep;

    for (int iter = 0; iter < gaussSeidelIterations; ++iter) {
        subgrid.ExchangeHalos(current);
        subgrid.ApplyPhysicalBoundaryZero(current);

        for (int r = 0; r < localRows; ++r) {
            for (int c = 0; c < localCols; ++c) {
                const int sr = r + halo;
                const int sc = c + halo;

                const float center = current.GetValue(sr, sc);
                const float north = current.GetValue(sr - 1, sc);
                const float south = current.GetValue(sr + 1, sc);
                const float west = current.GetValue(sr, sc - 1);
                const float east = current.GetValue(sr, sc + 1);
                const float neighborAvg = 0.25f * (north + south + west + east);

                const float newVal = (center + alpha * neighborAvg) / (1.0f + alpha);
                next.SetValue(sr, sc, newVal);
            }
        }

        current.SwapWith(next);
    }
}

void FluidSolver::Advection(Subgrid& subgrid) {
    ValueField& densityCurrent = subgrid.DensityCurrent();
    ValueField& densityNext = subgrid.DensityNext();
    VectorField& velocityCurrent = subgrid.VelocityCurrent();
    VectorField& velocityNext = subgrid.VelocityNext();

    const int localRows = subgrid.GetLocalInteriorRows();
    const int localCols = subgrid.GetLocalInteriorCols();
    const int totalRows = subgrid.GetLocalTotalRows();
    const int totalCols = subgrid.GetLocalTotalCols();
    const int halo = subgrid.GetHaloWidth();

    const int substeps = ComputeAdvectionSubsteps(subgrid, timeStep);
    const float dtSub = timeStep / static_cast<float>(substeps);

    auto sampleDensity = [&](float row, float col) -> float {
        row = std::max(0.0f, std::min(row, static_cast<float>(totalRows - 1)));
        col = std::max(0.0f, std::min(col, static_cast<float>(totalCols - 1)));

        const int r0 = static_cast<int>(std::floor(row));
        const int c0 = static_cast<int>(std::floor(col));
        const int r1 = std::min(r0 + 1, totalRows - 1);
        const int c1 = std::min(c0 + 1, totalCols - 1);

        const float fr = row - static_cast<float>(r0);
        const float fc = col - static_cast<float>(c0);

        const float topLeft = densityCurrent.GetValue(r0, c0);
        const float topRight = densityCurrent.GetValue(r0, c1);
        const float bottomLeft = densityCurrent.GetValue(r1, c0);
        const float bottomRight = densityCurrent.GetValue(r1, c1);

        return (1.0f - fr) * ((1.0f - fc) * topLeft + fc * topRight)
             + fr * ((1.0f - fc) * bottomLeft + fc * bottomRight);
    };

    auto sampleVelocity = [&](float row, float col) -> Vec2 {
        row = std::max(0.0f, std::min(row, static_cast<float>(totalRows - 1)));
        col = std::max(0.0f, std::min(col, static_cast<float>(totalCols - 1)));

        const int r0 = static_cast<int>(std::floor(row));
        const int c0 = static_cast<int>(std::floor(col));
        const int r1 = std::min(r0 + 1, totalRows - 1);
        const int c1 = std::min(c0 + 1, totalCols - 1);

        const float fr = row - static_cast<float>(r0);
        const float fc = col - static_cast<float>(c0);

        const Vec2 topLeft = velocityCurrent.GetVector(r0, c0);
        const Vec2 topRight = velocityCurrent.GetVector(r0, c1);
        const Vec2 bottomLeft = velocityCurrent.GetVector(r1, c0);
        const Vec2 bottomRight = velocityCurrent.GetVector(r1, c1);

        const Vec2 top = {
            (1.0f - fc) * topLeft.x + fc * topRight.x,
            (1.0f - fc) * topLeft.y + fc * topRight.y
        };
        const Vec2 bottom = {
            (1.0f - fc) * bottomLeft.x + fc * bottomRight.x,
            (1.0f - fc) * bottomLeft.y + fc * bottomRight.y
        };

        return {
            (1.0f - fr) * top.x + fr * bottom.x,
            (1.0f - fr) * top.y + fr * bottom.y
        };
    };

    for (int step = 0; step < substeps; ++step) {
        subgrid.ExchangeHalos(densityCurrent);
        subgrid.ExchangeHalos(velocityCurrent);
        subgrid.ApplyPhysicalBoundaryZero(densityCurrent);
        subgrid.ApplyPhysicalBoundaryZero(velocityCurrent);

        for (int r = 0; r < localRows; ++r) {
            for (int c = 0; c < localCols; ++c) {
                const int sr = r + halo;
                const int sc = c + halo;

                const Vec2 v = velocityCurrent.GetVector(sr, sc);
                const float backtraceCol = static_cast<float>(sc) - v.x * dtSub / std::max(1.0f, gridSpacing);
                const float backtraceRow = static_cast<float>(sr) - v.y * dtSub / std::max(1.0f, gridSpacing);

                densityNext.SetValue(sr, sc, sampleDensity(backtraceRow, backtraceCol));
                velocityNext.SetVector(sr, sc, sampleVelocity(backtraceRow, backtraceCol));
            }
        }

        densityCurrent.SwapWith(densityNext);
        velocityCurrent.SwapWith(velocityNext);
    }
}

void FluidSolver::ClearDivergence(Subgrid& subgrid) {
    VectorField& velocity = subgrid.VelocityCurrent();

    const int localRows = subgrid.GetLocalInteriorRows();
    const int localCols = subgrid.GetLocalInteriorCols();
    const int halo = subgrid.GetHaloWidth();

    EnsureScratchFields(subgrid);

    subgrid.ExchangeHalos(velocity);
    subgrid.ApplyPhysicalBoundaryZero(velocity);

    for (int r = 0; r < localRows; ++r) {
        for (int c = 0; c < localCols; ++c) {
            const int sr = r + halo;
            const int sc = c + halo;

            const float vxRight = velocity.GetVector(sr, sc + 1).x;
            const float vxLeft = velocity.GetVector(sr, sc - 1).x;
            const float vyDown = velocity.GetVector(sr + 1, sc).y;
            const float vyUp = velocity.GetVector(sr - 1, sc).y;

            const float divergence = (vxRight - vxLeft + vyDown - vyUp) * 0.5f;
            divergenceField.SetValue(sr, sc, divergence);
            pressureField.SetValue(sr, sc, 0.0f);
        }
    }

    for (int iter = 0; iter < gaussSeidelIterations; ++iter) {
        subgrid.ExchangeHalos(pressureField);
        subgrid.ApplyPhysicalBoundaryZero(pressureField);

        for (int r = 0; r < localRows; ++r) {
            for (int c = 0; c < localCols; ++c) {
                const int sr = r + halo;
                const int sc = c + halo;

                const float pLeft = pressureField.GetValue(sr, sc - 1);
                const float pRight = pressureField.GetValue(sr, sc + 1);
                const float pUp = pressureField.GetValue(sr - 1, sc);
                const float pDown = pressureField.GetValue(sr + 1, sc);

                const float currentP = pressureField.GetValue(sr, sc);
                const float newP = (pLeft + pRight + pUp + pDown - divergenceField.GetValue(sr, sc)) * 0.25f;
                pressureField.SetValue(sr, sc, currentP + pressureOverRelaxation * (newP - currentP));
            }
        }
    }

    subgrid.ExchangeHalos(pressureField);
    subgrid.ApplyPhysicalBoundaryZero(pressureField);

    for (int r = 0; r < localRows; ++r) {
        for (int c = 0; c < localCols; ++c) {
            const int sr = r + halo;
            const int sc = c + halo;

            const float gradPx = (pressureField.GetValue(sr, sc + 1) - pressureField.GetValue(sr, sc - 1)) * 0.5f;
            const float gradPy = (pressureField.GetValue(sr + 1, sc) - pressureField.GetValue(sr - 1, sc)) * 0.5f;

            Vec2 curV = velocity.GetVector(sr, sc);
            curV.x -= gradPx;
            curV.y -= gradPy;
            velocity.SetVector(sr, sc, curV);
        }
    }

    subgrid.ExchangeHalos(velocity);
    subgrid.ApplyPhysicalBoundaryZero(velocity);
}
