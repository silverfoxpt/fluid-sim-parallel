#include "FullGridHistory.h"

#include <stdexcept>

FullGridHistory::FullGridHistory(int globalRows, int globalCols, int timestepCount)
    : globalRows(globalRows), globalCols(globalCols), timestepCount(timestepCount)
{
    if (globalRows <= 0 || globalCols <= 0) {
        throw std::invalid_argument("FullGridHistory requires positive global dimensions.");
    }
    if (timestepCount < 0) {
        throw std::invalid_argument("FullGridHistory requires non-negative timestep count.");
    }

    densitySnapshots.reserve(timestepCount);
    velocitySnapshots.reserve(timestepCount);
    for (int i = 0; i < timestepCount; ++i) {
        densitySnapshots.emplace_back(globalRows, globalCols, 0.0f);
        velocitySnapshots.emplace_back(globalRows, globalCols, Vec2{0.0f, 0.0f});
    }
}

void FullGridHistory::MergeTileHistory(
    int tileRow,
    int tileCol,
    int localRows,
    int localCols,
    const std::vector<float>& densityFlat,
    const std::vector<Vec2>& velocityFlat
) {
    if (localRows <= 0 || localCols <= 0) {
        throw std::invalid_argument("MergeTileHistory requires positive local tile dimensions.");
    }

    const int tileCellCount = localRows * localCols;
    const size_t expectedDensitySize = static_cast<size_t>(timestepCount) * static_cast<size_t>(tileCellCount);
    if (densityFlat.size() != expectedDensitySize || velocityFlat.size() != expectedDensitySize) {
        throw std::invalid_argument("MergeTileHistory input sizes do not match timestepCount and tile dimensions.");
    }

    const int globalRowStart = tileRow * localRows;
    const int globalColStart = tileCol * localCols;

    if (globalRowStart < 0 || globalColStart < 0 ||
        globalRowStart + localRows > globalRows ||
        globalColStart + localCols > globalCols) {
        throw std::invalid_argument("Tile position is outside global domain.");
    }

    for (int t = 0; t < timestepCount; ++t) {
        const int stepOffset = t * tileCellCount;
        for (int r = 0; r < localRows; ++r) {
            for (int c = 0; c < localCols; ++c) {
                const int localIndex = r * localCols + c;
                const int globalR = globalRowStart + r;
                const int globalC = globalColStart + c;

                densitySnapshots[t].SetValue(globalR, globalC, densityFlat[stepOffset + localIndex]);
                velocitySnapshots[t].SetVector(globalR, globalC, velocityFlat[stepOffset + localIndex]);
            }
        }
    }
}
