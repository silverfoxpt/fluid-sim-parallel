#ifndef _FULL_GRID_HISTORY_H_
#define _FULL_GRID_HISTORY_H_

#include <vector>

#include "ValueField.h"
#include "VectorField.h"

class FullGridHistory {
    public:
        FullGridHistory(int globalRows, int globalCols, int timestepCount);

        void MergeTileHistory(
            int tileRow,
            int tileCol,
            int localRows,
            int localCols,
            const std::vector<float>& densityFlat,
            const std::vector<Vec2>& velocityFlat
        );

        const std::vector<ValueField>& DensitySnapshots() const { return densitySnapshots; }
        const std::vector<VectorField>& VelocitySnapshots() const { return velocitySnapshots; }
        int TimestepCount() const { return timestepCount; }
        int GlobalRows() const { return globalRows; }
        int GlobalCols() const { return globalCols; }

    private:
        int globalRows = 0;
        int globalCols = 0;
        int timestepCount = 0;

        std::vector<ValueField> densitySnapshots;
        std::vector<VectorField> velocitySnapshots;
};

#endif
