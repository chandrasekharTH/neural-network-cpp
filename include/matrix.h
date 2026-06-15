#pragma once

#include <vector>
#include <stdexcept>
#include <cmath>
#include <iostream>
#include <functional>
#include <random>

/**
 * Matrix - A lightweight 2D matrix class for neural network math.
 * Supports element-wise ops, dot product, transpose, and scalar ops.
 */
class Matrix {
public:
    int rows, cols;
    std::vector<std::vector<double>> data;

    // ── Constructors ──────────────────────────────────────────────────────────

    Matrix(int rows, int cols, double init = 0.0)
        : rows(rows), cols(cols),
          data(rows, std::vector<double>(cols, init)) {}

    // ── Static Factories ──────────────────────────────────────────────────────

    /// Xavier/Glorot uniform initialisation — best for sigmoid activations
    static Matrix xavier(int rows, int cols) {
        Matrix m(rows, cols);
        double limit = std::sqrt(6.0 / (rows + cols));
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (auto& row : m.data)
            for (auto& val : row)
                val = dist(rng);
        return m;
    }

    /// He initialisation — best for ReLU activations
    static Matrix he(int rows, int cols) {
        Matrix m(rows, cols);
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / rows));
        for (auto& row : m.data)
            for (auto& val : row)
                val = dist(rng);
        return m;
    }

    // ── Element Access ────────────────────────────────────────────────────────

    double& operator()(int r, int c) { return data[r][c]; }
    const double& operator()(int r, int c) const { return data[r][c]; }

    // ── Matrix Operations ─────────────────────────────────────────────────────

    /// Matrix multiplication (dot product)
    Matrix dot(const Matrix& other) const {
        if (cols != other.rows)
            throw std::invalid_argument(
                "Dot product shape mismatch: (" + std::to_string(rows) + "x" +
                std::to_string(cols) + ") vs (" + std::to_string(other.rows) +
                "x" + std::to_string(other.cols) + ")");

        Matrix result(rows, other.cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < other.cols; j++)
                for (int k = 0; k < cols; k++)
                    result(i, j) += data[i][k] * other.data[k][j];
        return result;
    }

    /// Transpose
    Matrix T() const {
        Matrix result(cols, rows);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result(j, i) = data[i][j];
        return result;
    }

    /// Element-wise apply a function
    Matrix apply(std::function<double(double)> fn) const {
        Matrix result(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result(i, j) = fn(data[i][j]);
        return result;
    }

    // ── Arithmetic Operators ──────────────────────────────────────────────────

    Matrix operator+(const Matrix& o) const {
        _check_shape(o);
        Matrix r(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                r(i, j) = data[i][j] + o.data[i][j];
        return r;
    }

    Matrix operator-(const Matrix& o) const {
        _check_shape(o);
        Matrix r(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                r(i, j) = data[i][j] - o.data[i][j];
        return r;
    }

    /// Element-wise multiplication (Hadamard product)
    Matrix operator*(const Matrix& o) const {
        _check_shape(o);
        Matrix r(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                r(i, j) = data[i][j] * o.data[i][j];
        return r;
    }

    Matrix operator*(double scalar) const {
        return apply([scalar](double v) { return v * scalar; });
    }

    Matrix operator/(double scalar) const {
        return apply([scalar](double v) { return v / scalar; });
    }

    Matrix& operator+=(const Matrix& o) { *this = *this + o; return *this; }
    Matrix& operator-=(const Matrix& o) { *this = *this - o; return *this; }

    // ── Utilities ─────────────────────────────────────────────────────────────

    double sum() const {
        double s = 0;
        for (auto& row : data) for (auto v : row) s += v;
        return s;
    }

    void print(const std::string& name = "") const {
        if (!name.empty()) std::cout << name << ":\n";
        for (auto& row : data) {
            for (auto v : row) std::cout << v << "\t";
            std::cout << "\n";
        }
    }

private:
    void _check_shape(const Matrix& o) const {
        if (rows != o.rows || cols != o.cols)
            throw std::invalid_argument("Shape mismatch");
    }
};
