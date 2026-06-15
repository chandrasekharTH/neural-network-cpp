#pragma once

#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include "matrix.h"
#include "activations.h"

/**
 * Layer - A single fully-connected layer with weights, biases, and activation.
 */
struct Layer {
    int in_size, out_size;
    std::string activation;
    Matrix weights;   // shape: (in_size, out_size)
    Matrix biases;    // shape: (1, out_size)
    Matrix z;         // pre-activation output (for backprop)
    Matrix a;         // post-activation output

    Layer(int in_size, int out_size, const std::string& activation)
        : in_size(in_size), out_size(out_size), activation(activation),
          weights(activation == "relu"
                  ? Matrix::he(in_size, out_size)
                  : Matrix::xavier(in_size, out_size)),
          biases(1, out_size, 0.0),
          z(1, out_size), a(1, out_size) {}
};

/**
 * NeuralNetwork - Feedforward neural network with backpropagation.
 *
 * Architecture is fully configurable:
 *   - Any number of hidden layers
 *   - Per-layer activation functions (sigmoid, relu, tanh, linear)
 *   - Stochastic Gradient Descent optimiser
 *   - Mean Squared Error loss
 *
 * Usage:
 *   NeuralNetwork nn;
 *   nn.add_layer(2, 4, "sigmoid");
 *   nn.add_layer(4, 1, "sigmoid");
 *   nn.train(X, y, 0.1, 1000);
 *   Matrix pred = nn.predict(X_test);
 */
class NeuralNetwork {
public:
    NeuralNetwork() = default;

    // ── Architecture ──────────────────────────────────────────────────────────

    void add_layer(int in_size, int out_size, const std::string& activation = "sigmoid") {
        layers_.emplace_back(in_size, out_size, activation);
    }

    // ── Forward Pass ──────────────────────────────────────────────────────────

    Matrix forward(const Matrix& X) {
        Matrix current = X;
        for (auto& layer : layers_) {
            // z = X * W + b  (broadcast bias across batch)
            layer.z = current.dot(layer.weights);
            for (int i = 0; i < layer.z.rows; i++)
                for (int j = 0; j < layer.z.cols; j++)
                    layer.z(i, j) += layer.biases(0, j);

            layer.a = Activation::get(layer.activation)(layer.z);
            current = layer.a;
        }
        return current;
    }

    // ── Loss ──────────────────────────────────────────────────────────────────

    double mse_loss(const Matrix& pred, const Matrix& y) const {
        Matrix diff = pred - y;
        double sum = 0.0;
        for (int i = 0; i < diff.rows; i++)
            for (int j = 0; j < diff.cols; j++)
                sum += diff(i, j) * diff(i, j);
        return sum / (diff.rows * diff.cols);
    }

    // ── Backward Pass (Backpropagation) ───────────────────────────────────────

    void backward(const Matrix& X, const Matrix& y, double lr) {
        int n = X.rows;
        Matrix pred = layers_.back().a;

        // Output layer error: dL/da = 2(pred - y)/n
        Matrix delta = (pred - y) * (2.0 / n);

        for (int l = (int)layers_.size() - 1; l >= 0; l--) {
            Layer& layer = layers_[l];
            Matrix& prev_a = (l == 0) ? const_cast<Matrix&>(X) : layers_[l-1].a;

            // delta = delta ⊙ activation'(z)
            Matrix act_grad = Activation::get_deriv(layer.activation)(layer.z);
            delta = delta * act_grad;

            // Gradients
            Matrix dW = prev_a.T().dot(delta);
            Matrix db(1, layer.out_size, 0.0);
            for (int i = 0; i < delta.rows; i++)
                for (int j = 0; j < delta.cols; j++)
                    db(0, j) += delta(i, j);

            // Propagate delta to previous layer
            Matrix delta_next = delta.dot(layer.weights.T());

            // Update weights and biases
            layer.weights -= dW * lr;
            layer.biases  -= db * lr;

            delta = delta_next;
        }
    }

    // ── Training ──────────────────────────────────────────────────────────────

    void train(const Matrix& X, const Matrix& y,
               double lr = 0.1, int epochs = 1000,
               int log_every = 100, bool verbose = true) {
        if (layers_.empty())
            throw std::runtime_error("No layers added. Call add_layer() first.");

        for (int epoch = 1; epoch <= epochs; epoch++) {
            Matrix pred = forward(X);
            double loss = mse_loss(pred, y);
            backward(X, y, lr);

            if (verbose && epoch % log_every == 0)
                std::cout << "Epoch " << epoch
                          << " | Loss: " << loss << "\n";
        }
    }

    // ── Inference ─────────────────────────────────────────────────────────────

    Matrix predict(const Matrix& X) { return forward(X); }

    /// Classify: returns 0 or 1 based on threshold
    std::vector<int> classify(const Matrix& X, double threshold = 0.5) {
        Matrix pred = predict(X);
        std::vector<int> labels;
        for (int i = 0; i < pred.rows; i++)
            labels.push_back(pred(i, 0) >= threshold ? 1 : 0);
        return labels;
    }

    // ── Persistence ───────────────────────────────────────────────────────────

    void save(const std::string& path) const {
        std::ofstream f(path);
        if (!f) throw std::runtime_error("Cannot open file: " + path);
        f << layers_.size() << "\n";
        for (auto& l : layers_) {
            f << l.in_size << " " << l.out_size << " " << l.activation << "\n";
            for (int i = 0; i < l.weights.rows; i++) {
                for (int j = 0; j < l.weights.cols; j++)
                    f << l.weights(i, j) << " ";
                f << "\n";
            }
            for (int j = 0; j < l.biases.cols; j++)
                f << l.biases(0, j) << " ";
            f << "\n";
        }
        std::cout << "Model saved to " << path << "\n";
    }

    void load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open file: " + path);
        int n_layers;
        f >> n_layers;
        layers_.clear();
        for (int l = 0; l < n_layers; l++) {
            int in_s, out_s; std::string act;
            f >> in_s >> out_s >> act;
            layers_.emplace_back(in_s, out_s, act);
            for (int i = 0; i < in_s; i++)
                for (int j = 0; j < out_s; j++)
                    f >> layers_.back().weights(i, j);
            for (int j = 0; j < out_s; j++)
                f >> layers_.back().biases(0, j);
        }
        std::cout << "Model loaded from " << path << "\n";
    }

private:
    std::vector<Layer> layers_;
};
