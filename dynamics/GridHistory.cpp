#include "GridHistory.h"

void GridHistory::AddSnapshot(const ValueField& density, const VectorField& velocity) {
    densityHistory.push_back(density);
    velocityHistory.push_back(velocity);
}
