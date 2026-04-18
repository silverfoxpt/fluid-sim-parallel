#ifndef _VECTOR_FIELD_H_
#define _VECTOR_FIELD_H_

#include <iostream>
#include <vector>
#include <cmath>

struct Vec2 {
    float x;
    float y;
};

class VectorField {
    public:
        std::vector<Vec2> vectorField;
        int rows, cols;
        float maxStrength = 60.0f;

        VectorField() : rows(0), cols(0) { }
        VectorField(int rows, int cols, Vec2 initialVec);

        inline int Index(int rowIdx, int colIdx) const {
            return rowIdx * cols + colIdx;
        }

        Vec2 GetVector(int rowIdx, int colIdx) const;
        void SetVector(int rowIdx, int colIdx, Vec2 newValue);

        Vec2 GetUnitVector(int rowIdx, int colIdx) const;
        float GetStrengthVector(int rowIdx, int colIdx) const;

        void TestUpdate();

        // Swap function
        void SwapWith(VectorField& other) {
            std::swap(vectorField, other.vectorField);
            std::swap(rows, other.rows);
            std::swap(cols, other.cols);
            std::swap(maxStrength, other.maxStrength);
        }

        // CopyFrom function
        void CopyFrom(const VectorField& other) {
            vectorField = other.vectorField;
            rows = other.rows;
            cols = other.cols;
            maxStrength = other.maxStrength;
        }
};

#endif