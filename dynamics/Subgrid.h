#ifndef _SUBGRID_H_
#define _SUBGRID_H_

#include <mpi.h>

#include "GridHistory.h"
#include "ValueField.h"
#include "VectorField.h"

class Subgrid {
    public:
        struct NeighborRanks {
            int north = MPI_PROC_NULL;
            int south = MPI_PROC_NULL;
            int west = MPI_PROC_NULL;
            int east = MPI_PROC_NULL;
        };

        struct BoundaryFlags {
            bool north = false;
            bool south = false;
            bool west = false;
            bool east = false;
        };

        Subgrid(
            int globalRows,
            int globalCols,
            int localInteriorRows,
            int localInteriorCols,
            int haloWidth,
            MPI_Comm communicator
        );

        ~Subgrid();

        Subgrid(const Subgrid&) = delete;
        Subgrid& operator=(const Subgrid&) = delete;

        int GetLocalInteriorRows() const { return localInteriorRows; }
        int GetLocalInteriorCols() const { return localInteriorCols; }
        int GetLocalTotalRows() const { return localTotalRows; }
        int GetLocalTotalCols() const { return localTotalCols; }
        int GetHaloWidth() const { return haloWidth; }
        int GetCartesianRank() const { return rank; }
        int GetCoordRow() const { return coords[0]; }
        int GetCoordCol() const { return coords[1]; }
        MPI_Comm GetCartesianComm() const { return cartesianComm; }

        const BoundaryFlags& GetBoundaryFlags() const { return boundaryFlags; }
        const NeighborRanks& GetNeighbors() const { return neighbors; }

        ValueField& DensityCurrent() { return densityCurrent; }
        ValueField& DensityNext() { return densityNext; }
        VectorField& VelocityCurrent() { return velocityCurrent; }
        VectorField& VelocityNext() { return velocityNext; }

        const ValueField& DensityCurrent() const { return densityCurrent; }
        const ValueField& DensityNext() const { return densityNext; }
        const VectorField& VelocityCurrent() const { return velocityCurrent; }
        const VectorField& VelocityNext() const { return velocityNext; }

        float GetInteriorDensity(const ValueField& field, int interiorRow, int interiorCol) const;
        void SetInteriorDensity(ValueField& field, int interiorRow, int interiorCol, float value) const;

        Vec2 GetInteriorVelocity(const VectorField& field, int interiorRow, int interiorCol) const;
        void SetInteriorVelocity(VectorField& field, int interiorRow, int interiorCol, Vec2 value) const;

        void ExchangeHalos(ValueField& field) const;
        void ExchangeHalos(VectorField& field) const;

        void ApplyPhysicalBoundaryZero(ValueField& field) const;
        void ApplyPhysicalBoundaryZero(VectorField& field) const;

        void PrepareNextBuffers();
        void FinalizeStep();
        void AddCurrentDataToHistory();

        const GridHistory& GetHistory() const { return history; }

    private:
        int globalRows = 0;
        int globalCols = 0;

        int localInteriorRows = 0;
        int localInteriorCols = 0;

        int localTotalRows = 0;
        int localTotalCols = 0;

        int haloWidth = 1;

        MPI_Comm cartesianComm = MPI_COMM_NULL;
        int rank = -1;
        int worldSize = 0;
        int coords[2] = {0, 0};

        NeighborRanks neighbors;
        BoundaryFlags boundaryFlags;

        MPI_Datatype columnFloatType = MPI_DATATYPE_NULL;
        MPI_Datatype vec2Type = MPI_DATATYPE_NULL;
        MPI_Datatype columnVec2Type = MPI_DATATYPE_NULL;

        ValueField densityCurrent;
        ValueField densityNext;

        VectorField velocityCurrent;
        VectorField velocityNext;
        GridHistory history;

        int StorageRowFromInterior(int interiorRow) const;
        int StorageColFromInterior(int interiorCol) const;

        void BuildCartesianTopology(MPI_Comm communicator);
        void BuildColumnTypes();
        void DestroyColumnTypes();
};

#endif
