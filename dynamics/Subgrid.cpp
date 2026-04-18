#include "Subgrid.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace {
    void zeroRange(ValueField& field, int rowStart, int rowEnd, int colStart, int colEnd) {
        for (int r = rowStart; r < rowEnd; ++r) {
            for (int c = colStart; c < colEnd; ++c) {
                field.SetValue(r, c, 0.0f);
            }
        }
    }

    void zeroRange(VectorField& field, int rowStart, int rowEnd, int colStart, int colEnd) {
        for (int r = rowStart; r < rowEnd; ++r) {
            for (int c = colStart; c < colEnd; ++c) {
                field.SetVector(r, c, {0.0f, 0.0f});
            }
        }
    }
}

Subgrid::Subgrid(
    int globalRows,
    int globalCols,
    int localInteriorRows,
    int localInteriorCols,
    int haloWidth,
    MPI_Comm communicator
)
    : globalRows(globalRows),
      globalCols(globalCols),
      localInteriorRows(localInteriorRows),
      localInteriorCols(localInteriorCols),
      haloWidth(haloWidth),
      localTotalRows(localInteriorRows + 2 * haloWidth),
      localTotalCols(localInteriorCols + 2 * haloWidth),
      densityCurrent(localTotalRows, localTotalCols, 0.0f),
      densityNext(localTotalRows, localTotalCols, 0.0f),
      velocityCurrent(localTotalRows, localTotalCols, {0.0f, 0.0f}),
      velocityNext(localTotalRows, localTotalCols, {0.0f, 0.0f})
{
    if (globalRows <= 0 || globalCols <= 0) {
        throw std::invalid_argument("Global dimensions must be positive.");
    }
    if (localInteriorRows <= 0 || localInteriorCols <= 0) {
        throw std::invalid_argument("Local interior dimensions must be positive.");
    }
    if (haloWidth <= 0) {
        throw std::invalid_argument("Halo width must be positive.");
    }

    BuildCartesianTopology(communicator);
    BuildColumnTypes();
}

Subgrid::~Subgrid() {
    DestroyColumnTypes();

    if (cartesianComm != MPI_COMM_NULL) {
        MPI_Comm_free(&cartesianComm);
    }
}

float Subgrid::GetInteriorDensity(const ValueField& field, int interiorRow, int interiorCol) const {
    return field.GetValue(StorageRowFromInterior(interiorRow), StorageColFromInterior(interiorCol));
}

void Subgrid::SetInteriorDensity(ValueField& field, int interiorRow, int interiorCol, float value) const {
    field.SetValue(StorageRowFromInterior(interiorRow), StorageColFromInterior(interiorCol), value);
}

Vec2 Subgrid::GetInteriorVelocity(const VectorField& field, int interiorRow, int interiorCol) const {
    return field.GetVector(StorageRowFromInterior(interiorRow), StorageColFromInterior(interiorCol));
}

void Subgrid::SetInteriorVelocity(VectorField& field, int interiorRow, int interiorCol, Vec2 value) const {
    field.SetVector(StorageRowFromInterior(interiorRow), StorageColFromInterior(interiorCol), value);
}

void Subgrid::ExchangeHalos(ValueField& field) const {
    const int topInteriorRow = haloWidth;
    const int bottomInteriorRow = haloWidth + localInteriorRows - haloWidth;

    const int northHaloRow = 0;
    const int southHaloRow = haloWidth + localInteriorRows;

    const int contiguousRowCount = haloWidth * localTotalCols;

    MPI_Sendrecv(
        field.valueField.data() + topInteriorRow * localTotalCols,
        contiguousRowCount,
        MPI_FLOAT,
        neighbors.north,
        100,
        field.valueField.data() + southHaloRow * localTotalCols,
        contiguousRowCount,
        MPI_FLOAT,
        neighbors.south,
        100,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    MPI_Sendrecv(
        field.valueField.data() + bottomInteriorRow * localTotalCols,
        contiguousRowCount,
        MPI_FLOAT,
        neighbors.south,
        101,
        field.valueField.data() + northHaloRow * localTotalCols,
        contiguousRowCount,
        MPI_FLOAT,
        neighbors.north,
        101,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    const int westSendCol = haloWidth;
    const int eastSendCol = haloWidth + localInteriorCols - haloWidth;

    const int westRecvCol = 0;
    const int eastRecvCol = haloWidth + localInteriorCols;

    MPI_Sendrecv(
        field.valueField.data() + haloWidth * localTotalCols + westSendCol,
        1,
        columnFloatType,
        neighbors.west,
        200,
        field.valueField.data() + haloWidth * localTotalCols + eastRecvCol,
        1,
        columnFloatType,
        neighbors.east,
        200,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    MPI_Sendrecv(
        field.valueField.data() + haloWidth * localTotalCols + eastSendCol,
        1,
        columnFloatType,
        neighbors.east,
        201,
        field.valueField.data() + haloWidth * localTotalCols + westRecvCol,
        1,
        columnFloatType,
        neighbors.west,
        201,
        cartesianComm,
        MPI_STATUS_IGNORE
    );
}

void Subgrid::ExchangeHalos(VectorField& field) const {
    const int topInteriorRow = haloWidth;
    const int bottomInteriorRow = haloWidth + localInteriorRows - haloWidth;

    const int northHaloRow = 0;
    const int southHaloRow = haloWidth + localInteriorRows;

    const int contiguousRowCount = haloWidth * localTotalCols;

    MPI_Sendrecv(
        field.vectorField.data() + topInteriorRow * localTotalCols,
        contiguousRowCount,
        vec2Type,
        neighbors.north,
        300,
        field.vectorField.data() + southHaloRow * localTotalCols,
        contiguousRowCount,
        vec2Type,
        neighbors.south,
        300,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    MPI_Sendrecv(
        field.vectorField.data() + bottomInteriorRow * localTotalCols,
        contiguousRowCount,
        vec2Type,
        neighbors.south,
        301,
        field.vectorField.data() + northHaloRow * localTotalCols,
        contiguousRowCount,
        vec2Type,
        neighbors.north,
        301,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    const int westSendCol = haloWidth;
    const int eastSendCol = haloWidth + localInteriorCols - haloWidth;

    const int westRecvCol = 0;
    const int eastRecvCol = haloWidth + localInteriorCols;

    MPI_Sendrecv(
        field.vectorField.data() + haloWidth * localTotalCols + westSendCol,
        1,
        columnVec2Type,
        neighbors.west,
        400,
        field.vectorField.data() + haloWidth * localTotalCols + eastRecvCol,
        1,
        columnVec2Type,
        neighbors.east,
        400,
        cartesianComm,
        MPI_STATUS_IGNORE
    );

    MPI_Sendrecv(
        field.vectorField.data() + haloWidth * localTotalCols + eastSendCol,
        1,
        columnVec2Type,
        neighbors.east,
        401,
        field.vectorField.data() + haloWidth * localTotalCols + westRecvCol,
        1,
        columnVec2Type,
        neighbors.west,
        401,
        cartesianComm,
        MPI_STATUS_IGNORE
    );
}

void Subgrid::ApplyPhysicalBoundaryZero(ValueField& field) const {
    if (boundaryFlags.north) {
        zeroRange(field, 0, haloWidth, 0, localTotalCols);
    }
    if (boundaryFlags.south) {
        zeroRange(field, haloWidth + localInteriorRows, localTotalRows, 0, localTotalCols);
    }
    if (boundaryFlags.west) {
        zeroRange(field, 0, localTotalRows, 0, haloWidth);
    }
    if (boundaryFlags.east) {
        zeroRange(field, 0, localTotalRows, haloWidth + localInteriorCols, localTotalCols);
    }
}

void Subgrid::ApplyPhysicalBoundaryZero(VectorField& field) const {
    if (boundaryFlags.north) {
        zeroRange(field, 0, haloWidth, 0, localTotalCols);
    }
    if (boundaryFlags.south) {
        zeroRange(field, haloWidth + localInteriorRows, localTotalRows, 0, localTotalCols);
    }
    if (boundaryFlags.west) {
        zeroRange(field, 0, localTotalRows, 0, haloWidth);
    }
    if (boundaryFlags.east) {
        zeroRange(field, 0, localTotalRows, haloWidth + localInteriorCols, localTotalCols);
    }
}

void Subgrid::PrepareNextBuffers() {
    densityNext.CopyFrom(densityCurrent);
    velocityNext.CopyFrom(velocityCurrent);
}

void Subgrid::FinalizeStep() {
    densityCurrent.SwapWith(densityNext);
    velocityCurrent.SwapWith(velocityNext);
}

void Subgrid::AddCurrentDataToHistory() {
    history.AddSnapshot(densityCurrent, velocityCurrent);
}

int Subgrid::StorageRowFromInterior(int interiorRow) const {
    return interiorRow + haloWidth;
}

int Subgrid::StorageColFromInterior(int interiorCol) const {
    return interiorCol + haloWidth;
}

void Subgrid::BuildCartesianTopology(MPI_Comm communicator) {
    MPI_Comm_size(communicator, &worldSize);

    int dims[2] = {0, 0};
    MPI_Dims_create(worldSize, 2, dims);

    int periods[2] = {0, 0};
    MPI_Cart_create(communicator, 2, dims, periods, 1, &cartesianComm);

    if (cartesianComm == MPI_COMM_NULL) {
        throw std::runtime_error("Failed to create Cartesian communicator.");
    }

    MPI_Comm_rank(cartesianComm, &rank);
    MPI_Cart_coords(cartesianComm, rank, 2, coords);

    MPI_Cart_shift(cartesianComm, 0, 1, &neighbors.north, &neighbors.south);
    MPI_Cart_shift(cartesianComm, 1, 1, &neighbors.west, &neighbors.east);

    boundaryFlags.north = neighbors.north == MPI_PROC_NULL;
    boundaryFlags.south = neighbors.south == MPI_PROC_NULL;
    boundaryFlags.west = neighbors.west == MPI_PROC_NULL;
    boundaryFlags.east = neighbors.east == MPI_PROC_NULL;
}

void Subgrid::BuildColumnTypes() {
    MPI_Type_vector(localInteriorRows, haloWidth, localTotalCols, MPI_FLOAT, &columnFloatType);
    MPI_Type_commit(&columnFloatType);

    const int blockLengths[2] = {1, 1};
    MPI_Aint offsets[2];
    offsets[0] = offsetof(Vec2, x);
    offsets[1] = offsetof(Vec2, y);
    MPI_Datatype types[2] = {MPI_FLOAT, MPI_FLOAT};

    MPI_Type_create_struct(2, blockLengths, offsets, types, &vec2Type);
    MPI_Type_commit(&vec2Type);

    MPI_Type_vector(localInteriorRows, haloWidth, localTotalCols, vec2Type, &columnVec2Type);
    MPI_Type_commit(&columnVec2Type);
}

void Subgrid::DestroyColumnTypes() {
    if (columnFloatType != MPI_DATATYPE_NULL) {
        MPI_Type_free(&columnFloatType);
        columnFloatType = MPI_DATATYPE_NULL;
    }

    if (vec2Type != MPI_DATATYPE_NULL) {
        MPI_Type_free(&vec2Type);
        vec2Type = MPI_DATATYPE_NULL;
    }

    if (columnVec2Type != MPI_DATATYPE_NULL) {
        MPI_Type_free(&columnVec2Type);
        columnVec2Type = MPI_DATATYPE_NULL;
    }
}
