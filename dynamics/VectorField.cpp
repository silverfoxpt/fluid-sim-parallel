#include "VectorField.h"

static float lengthVec2(const Vec2& v) {
    return std::sqrt(v.x * v.x + v.y * v.y);
}

static Vec2 normalizeVec2(const Vec2& v) {
    float len = lengthVec2(v);
    if (len == 0.0f) return {0.0f, 0.0f};
    return { v.x / len, v.y / len };
}

VectorField::VectorField(int rows, int cols, Vec2 initialVec) {
    this->rows = rows; this->cols = cols;
    if (lengthVec2(initialVec) > this->maxStrength) {
        initialVec = normalizeVec2(initialVec);
        initialVec.x *= maxStrength;
        initialVec.y *= maxStrength;
    }

    vectorField.resize(rows * cols, initialVec);
}

Vec2 VectorField::GetVector(int rowIdx, int colIdx) const {
    return this->vectorField[Index(rowIdx, colIdx)];
}

void VectorField::SetVector(int rowIdx, int colIdx, Vec2 newValue) {
    if (lengthVec2(newValue) > this->maxStrength) {
        newValue = normalizeVec2(newValue);
        newValue.x *= maxStrength;
        newValue.y *= maxStrength;
    }
    this->vectorField[Index(rowIdx, colIdx)] = newValue;
}

Vec2 VectorField::GetUnitVector(int rowIdx, int colIdx) const {
    return normalizeVec2(this->vectorField[Index(rowIdx, colIdx)]);
}

float VectorField::GetStrengthVector(int rowIdx, int colIdx) const {
    return lengthVec2(this->vectorField[Index(rowIdx, colIdx)]);
}

void VectorField::TestUpdate() {
    // rotate all vectors by a small angle (in radians)
    float angleRadians = -0.1f;
    float c = std::cos(angleRadians);
    float s = std::sin(angleRadians);

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            Vec2 curVec = GetVector(i, j);
            float x = curVec.x * c - curVec.y * s;
            float y = curVec.x * s + curVec.y * c;
            SetVector(i, j, {x, y});
        }
    }
}
