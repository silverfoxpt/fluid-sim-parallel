#include "ValueField.h"

ValueField::ValueField(int rows, int cols, float initialVal)
    : rows(rows), cols(cols)
{
    valueField.resize(rows * cols, initialVal);
}