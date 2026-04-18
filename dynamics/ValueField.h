#ifndef _VALUE_FIELD_H_
#define _VALUE_FIELD_H_

#include <iostream>
#include <vector>

class ValueField {
    public:
        std::vector<float> valueField; // 1D field
        int rows, cols;
        float maxValue = 1.0f;

        std::vector<float> colorData;

        ValueField() : rows(0), cols(0) { }
        ValueField(int rows, int cols, float initialVal);

        inline float GetValue(int rowIdx, int colIdx) const {
            return valueField[rowIdx * cols + colIdx];
        }
        inline void SetValue(int rowIdx, int colIdx, float newVal) {
            valueField[rowIdx * cols + colIdx] = newVal;
        }

        void SwapWith(ValueField& other) {
            std::swap(valueField, other.valueField);
            std::swap(rows, other.rows);
            std::swap(cols, other.cols);
            std::swap(maxValue, other.maxValue);
        }

        void CopyFrom(const ValueField& other) {
            valueField = other.valueField;
            rows = other.rows;
            cols = other.cols;
            maxValue = other.maxValue;
            colorData = other.colorData;
        }
};

#endif