#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include "matrix.h"

/**
 * Activation functions and their derivatives.
 * Each function operates element-wise on a Matrix.
 */
namespace Activation {

    // ── Sigmoid ───────────────────────────────────────────────────────────────

    inline Matrix sigmoid(const Matrix& m) {
        return m.apply([](double x) {
            return 1.0 / (1.0 + std::exp(-x));
        });
    }

    inline Matrix sigmoid_deriv(const Matrix& m) {
        // derivative: sigmoid(x) * (1 - sigmoid(x))
        Matrix s = sigmoid(m);
        return s * (s.apply([](double v) { return 1.0 - v; }));
    }

    // ── ReLU ──────────────────────────────────────────────────────────────────

    inline Matrix relu(const Matrix& m) {
        return m.apply([](double x) { return x > 0.0 ? x : 0.0; });
    }

    inline Matrix relu_deriv(const Matrix& m) {
        return m.apply([](double x) { return x > 0.0 ? 1.0 : 0.0; });
    }

    // ── Tanh ──────────────────────────────────────────────────────────────────

    inline Matrix tanh_fn(const Matrix& m) {
        return m.apply([](double x) { return std::tanh(x); });
    }

    inline Matrix tanh_deriv(const Matrix& m) {
        return m.apply([](double x) {
            double t = std::tanh(x);
            return 1.0 - t * t;
        });
    }

    // ── Linear (identity) ─────────────────────────────────────────────────────

    inline Matrix linear(const Matrix& m) { return m; }
    inline Matrix linear_deriv(const Matrix& m) {
        return Matrix(m.rows, m.cols, 1.0);
    }

    // ── Factory ───────────────────────────────────────────────────────────────

    using ActivationFn = Matrix(*)(const Matrix&);

    inline ActivationFn get(const std::string& name) {
        if (name == "sigmoid") return sigmoid;
        if (name == "relu")    return relu;
        if (name == "tanh")    return tanh_fn;
        if (name == "linear")  return linear;
        throw std::invalid_argument("Unknown activation: " + name);
    }

    inline ActivationFn get_deriv(const std::string& name) {
        if (name == "sigmoid") return sigmoid_deriv;
        if (name == "relu")    return relu_deriv;
        if (name == "tanh")    return tanh_deriv;
        if (name == "linear")  return linear_deriv;
        throw std::invalid_argument("Unknown activation derivative: " + name);
    }

} // namespace Activation
