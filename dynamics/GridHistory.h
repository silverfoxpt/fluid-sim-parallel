#ifndef _GRID_HISTORY_H_
#define _GRID_HISTORY_H_

#include <vector>

#include "ValueField.h"
#include "VectorField.h"

class GridHistory {
    public:
        std::vector<ValueField> densityHistory;
        std::vector<VectorField> velocityHistory;

        void AddSnapshot(const ValueField& density, const VectorField& velocity);

        size_t Size() const {
            return densityHistory.size();
        }
};

#endif
