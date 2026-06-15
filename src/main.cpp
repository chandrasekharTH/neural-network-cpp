/**
 * Neural Network from Scratch — Demo
 *
 * Demonstrates:
 *   1. XOR problem (classic non-linearly separable problem)
 *   2. Training on a CSV dataset
 *   3. Model save / load
 *
 * Build:  cmake -B build && cmake --build build
 * Run:    ./build/nn_demo
 */

#include <iostream>
#include <iomanip>
#include <vector>
#include "neural_network.h"
#include "data_loader.h"

// ── Helpers ───────────────────────────────────────────────────────────────────

void print_separator(const std::string& title) {
    std::cout << "\n" << std::string(50, '=') << "\n";
    std::cout << "  " << title << "\n";
    std::cout << std::string(50, '=') << "\n";
}

// ── XOR Demo ──────────────────────────────────────────────────────────────────

void demo_xor() {
    print_separator("XOR Problem");

    // XOR truth table
    Matrix X(4, 2);
    X(0,0)=0; X(0,1)=0;
    X(1,0)=0; X(1,1)=1;
    X(2,0)=1; X(2,1)=0;
    X(3,0)=1; X(3,1)=1;

    Matrix y(4, 1);
    y(0,0)=0; y(1,0)=1; y(2,0)=1; y(3,0)=0;

    // 2-4-1 network
    NeuralNetwork nn;
    nn.add_layer(2, 4, "sigmoid");
    nn.add_layer(4, 1, "sigmoid");

    std::cout << "Training XOR (2-4-1 network, 5000 epochs)...\n\n";
    nn.train(X, y, /*lr=*/0.5, /*epochs=*/5000, /*log_every=*/1000);

    std::cout << "\nPredictions:\n";
    std::cout << std::left << std::setw(12) << "Input"
              << std::setw(12) << "Expected"
              << std::setw(12) << "Predicted"
              << "Class\n";
    std::cout << std::string(50, '-') << "\n";

    Matrix pred = nn.predict(X);
    for (int i = 0; i < 4; i++) {
        std::cout << std::setw(3) << (int)X(i,0) << " XOR "
                  << std::setw(5) << (int)X(i,1)
                  << std::setw(12) << (int)y(i,0)
                  << std::setw(12) << std::fixed << std::setprecision(4) << pred(i,0)
                  << (pred(i,0) >= 0.5 ? 1 : 0) << "\n";
    }

    // Save & reload
    nn.save("models/xor_model.txt");
    NeuralNetwork nn2;
    nn2.add_layer(2, 4, "sigmoid");
    nn2.add_layer(4, 1, "sigmoid");
    nn2.load("models/xor_model.txt");
    std::cout << "Model saved and reloaded successfully.\n";
}

// ── CSV Dataset Demo ──────────────────────────────────────────────────────────

void demo_csv(const std::string& path) {
    print_separator("CSV Dataset Training");

    try {
        auto ds = DataLoader::load_csv(path);
        std::cout << "Loaded " << ds.n_samples << " samples, "
                  << ds.n_features << " features\n\n";

        Matrix X_norm = DataLoader::normalize(ds.X);

        NeuralNetwork nn;
        nn.add_layer(ds.n_features, 8, "relu");
        nn.add_layer(8, 4, "relu");
        nn.add_layer(4, 1, "sigmoid");

        std::cout << "Training (N-8-4-1 network, 2000 epochs)...\n\n";
        nn.train(X_norm, ds.y, /*lr=*/0.01, /*epochs=*/2000, /*log_every=*/400);

        auto labels = nn.classify(X_norm);
        std::vector<int> truth;
        for (int i = 0; i < ds.y.rows; i++)
            truth.push_back(static_cast<int>(ds.y(i, 0)));

        double acc = DataLoader::accuracy(labels, truth);
        std::cout << "\nTraining Accuracy: " << std::fixed
                  << std::setprecision(2) << acc * 100.0 << "%\n";

    } catch (const std::exception& e) {
        std::cout << "CSV demo skipped: " << e.what() << "\n";
        std::cout << "Place a CSV file at '" << path
                  << "' with features + label in the last column.\n";
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────

int main() {
    std::cout << "╔══════════════════════════════════════════╗\n";
    std::cout << "║   Neural Network from Scratch in C++    ║\n";
    std::cout << "╚══════════════════════════════════════════╝\n";

    // Create models directory
    std::system("mkdir -p models");

    demo_xor();
    demo_csv("data/dataset.csv");

    print_separator("Done");
    std::cout << "All demos complete.\n";
    return 0;
}
