#include <mpi.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "FullGridHistory.h"
#include "NetCDFHelper.h"
#include "Subgrid.h"
#include "FluidSolver.h"

namespace {
    int parsePositiveInt(const char* text, const std::string& name) {
        int value = 0;
        try {
            value = std::stoi(text);
        } catch (...) {
            throw std::invalid_argument("Invalid integer for " + name + ".");
        }

        if (value <= 0) {
            throw std::invalid_argument(name + " must be > 0.");
        }

        return value;
    }

    void FlattenLocalHistory(
        const GridHistory& history,
        int localRows,
        int localCols,
        int haloWidth,
        std::vector<float>& densityFlat,
        std::vector<Vec2>& velocityFlat
    ) {
        const int timestepCount = static_cast<int>(history.Size());
        const int tileCellCount = localRows * localCols;
        densityFlat.assign(timestepCount * tileCellCount, 0.0f);
        velocityFlat.assign(timestepCount * tileCellCount, Vec2{0.0f, 0.0f});

        for (int t = 0; t < timestepCount; ++t) {
            const ValueField& density = history.densityHistory[t];
            const VectorField& velocity = history.velocityHistory[t];
            const int stepOffset = t * tileCellCount;

            for (int r = 0; r < localRows; ++r) {
                for (int c = 0; c < localCols; ++c) {
                    const int srcRow = r + haloWidth;
                    const int srcCol = c + haloWidth;
                    const int localIndex = r * localCols + c;

                    densityFlat[stepOffset + localIndex] = density.GetValue(srcRow, srcCol);
                    velocityFlat[stepOffset + localIndex] = velocity.GetVector(srcRow, srcCol);
                }
            }
        }
    }

    std::vector<float> PackVec2AsFloat(const std::vector<Vec2>& vectors) {
        std::vector<float> packed;
        packed.resize(vectors.size() * 2);
        for (size_t i = 0; i < vectors.size(); ++i) {
            packed[2 * i] = vectors[i].x;
            packed[2 * i + 1] = vectors[i].y;
        }
        return packed;
    }

    std::vector<Vec2> UnpackFloatAsVec2(const std::vector<float>& packed) {
        std::vector<Vec2> out;
        out.resize(packed.size() / 2);
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = Vec2{packed[2 * i], packed[2 * i + 1]};
        }
        return out;
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int worldSize = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if (argc != 5) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0]
                      << " <globalRows> <globalCols> <localRows> <localCols>" << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    int globalRows = 0;
    int globalCols = 0;
    int localRows = 0;
    int localCols = 0;

    try {
        globalRows = parsePositiveInt(argv[1], "globalRows");
        globalCols = parsePositiveInt(argv[2], "globalCols");
        localRows = parsePositiveInt(argv[3], "localRows");
        localCols = parsePositiveInt(argv[4], "localCols");
    } catch (const std::exception& ex) {
        if (rank == 0) {
            std::cerr << "Input error: " << ex.what() << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    if ((globalRows % localRows) != 0 || (globalCols % localCols) != 0) {
        if (rank == 0) {
            std::cerr << "Error: global dimensions must be divisible by local dimensions." << std::endl;
            std::cerr << "globalRows % localRows = " << (globalRows % localRows)
                      << ", globalCols % localCols = " << (globalCols % localCols) << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    const int expectedSubgrids = (globalRows / localRows) * (globalCols / localCols);
    if (expectedSubgrids != worldSize) {
        if (rank == 0) {
            std::cerr << "Error: number of MPI ranks must match number of subgrids." << std::endl;
            std::cerr << "Expected ranks = " << expectedSubgrids
                      << ", actual ranks = " << worldSize << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    constexpr int haloWidth = 1;

    try {
        Subgrid subgrid(globalRows, globalCols, localRows, localCols, haloWidth, MPI_COMM_WORLD);
        FluidSolver fluidSolver;

        // Main processing loop
        for (int i = 0; i < 5000; i++) {
            fluidSolver.Step(subgrid);
            subgrid.AddCurrentDataToHistory();
        }
        
        // Concentrate all result into root rank
        const GridHistory& localHistory = subgrid.GetHistory();
        const int localStepCount = static_cast<int>(localHistory.Size());

        std::vector<float> localDensityFlat;
        std::vector<Vec2> localVelocityVec;
        FlattenLocalHistory(
            localHistory,
            localRows,
            localCols,
            subgrid.GetHaloWidth(),
            localDensityFlat,
            localVelocityVec
        );
        std::vector<float> localVelocityFlat = PackVec2AsFloat(localVelocityVec);

        const int isRootTile = (subgrid.GetCoordRow() == 0 && subgrid.GetCoordCol() == 0) ? 1 : 0;
        const int candidateRoot = isRootTile ? rank : worldSize + 1;
        int rootRank = worldSize + 1;
        MPI_Allreduce(&candidateRoot, &rootRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (rootRank > worldSize) {
            throw std::runtime_error("Failed to resolve root tile rank (0,0).");
        }

        const int tileCellCount = localRows * localCols;
        if (rank == rootRank) {
            FullGridHistory merged(globalRows, globalCols, localStepCount);
            merged.MergeTileHistory(
                subgrid.GetCoordRow(),
                subgrid.GetCoordCol(),
                localRows,
                localCols,
                localDensityFlat,
                localVelocityVec
            );

            for (int src = 0; src < worldSize; ++src) {
                if (src == rootRank) {
                    continue;
                }

                int header[3] = {0, 0, 0};
                MPI_Recv(header, 3, MPI_INT, src, 900, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                const int tileRow = header[0];
                const int tileCol = header[1];
                const int stepCount = header[2];

                if (stepCount != localStepCount) {
                    throw std::runtime_error("History size mismatch across ranks during merge.");
                }

                std::vector<float> densityFlat(static_cast<size_t>(stepCount) * static_cast<size_t>(tileCellCount));
                std::vector<float> velocityFlat(static_cast<size_t>(stepCount) * static_cast<size_t>(tileCellCount) * 2);

                MPI_Recv(
                    densityFlat.data(),
                    static_cast<int>(densityFlat.size()),
                    MPI_FLOAT,
                    src,
                    901,
                    MPI_COMM_WORLD,
                    MPI_STATUS_IGNORE
                );

                MPI_Recv(
                    velocityFlat.data(),
                    static_cast<int>(velocityFlat.size()),
                    MPI_FLOAT,
                    src,
                    902,
                    MPI_COMM_WORLD,
                    MPI_STATUS_IGNORE
                );

                std::vector<Vec2> velocityVec = UnpackFloatAsVec2(velocityFlat);
                merged.MergeTileHistory(tileRow, tileCol, localRows, localCols, densityFlat, velocityVec);
            }

            std::cout << "Root rank " << rootRank
                      << " merged full history with " << merged.TimestepCount()
                      << " snapshots." << std::endl;

            NetCDFHelper::WriteFullGridHistory(merged, "merged_history.nc");
            std::cout << "NetCDF file written: merged_history.nc" << std::endl;
        } else {
            int header[3] = {subgrid.GetCoordRow(), subgrid.GetCoordCol(), localStepCount};
            MPI_Send(header, 3, MPI_INT, rootRank, 900, MPI_COMM_WORLD);
            MPI_Send(
                localDensityFlat.data(),
                static_cast<int>(localDensityFlat.size()),
                MPI_FLOAT,
                rootRank,
                901,
                MPI_COMM_WORLD
            );
            MPI_Send(
                localVelocityFlat.data(),
                static_cast<int>(localVelocityFlat.size()),
                MPI_FLOAT,
                rootRank,
                902,
                MPI_COMM_WORLD
            );
        }

    } catch (const std::exception& ex) {
        std::cerr << "Rank " << rank << " failed: " << ex.what() << std::endl;
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}