/**
 * Unit tests for Neural Network components.
 * Uses Google Test framework.
 * Run: ctest --test-dir build -V
 */

#include <gtest/gtest.h>
#include "matrix.h"
#include "activations.h"
#include "neural_network.h"
#include "data_loader.h"
#include <cmath>

// ── Matrix Tests ──────────────────────────────────────────────────────────────

TEST(MatrixTest, Initialisation) {
    Matrix m(3, 4, 1.0);
    EXPECT_EQ(m.rows, 3);
    EXPECT_EQ(m.cols, 4);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            EXPECT_DOUBLE_EQ(m(i, j), 1.0);
}

TEST(MatrixTest, Addition) {
    Matrix a(2, 2, 1.0), b(2, 2, 2.0);
    Matrix c = a + b;
    EXPECT_DOUBLE_EQ(c(0, 0), 3.0);
    EXPECT_DOUBLE_EQ(c(1, 1), 3.0);
}

TEST(MatrixTest, Subtraction) {
    Matrix a(2, 2, 5.0), b(2, 2, 3.0);
    Matrix c = a - b;
    EXPECT_DOUBLE_EQ(c(0, 0), 2.0);
}

TEST(MatrixTest, ScalarMultiply) {
    Matrix a(2, 2, 3.0);
    Matrix b = a * 2.0;
    EXPECT_DOUBLE_EQ(b(0, 0), 6.0);
}

TEST(MatrixTest, DotProduct) {
    Matrix a(2, 3, 1.0), b(3, 2, 1.0);
    Matrix c = a.dot(b);
    EXPECT_EQ(c.rows, 2);
    EXPECT_EQ(c.cols, 2);
    EXPECT_DOUBLE_EQ(c(0, 0), 3.0); // sum of 3 ones
}

TEST(MatrixTest, Transpose) {
    Matrix m(2, 3);
    m(0,0)=1; m(0,1)=2; m(0,2)=3;
    m(1,0)=4; m(1,1)=5; m(1,2)=6;
    Matrix t = m.T();
    EXPECT_EQ(t.rows, 3);
    EXPECT_EQ(t.cols, 2);
    EXPECT_DOUBLE_EQ(t(0,0), 1.0);
    EXPECT_DOUBLE_EQ(t(2,1), 6.0);
}

TEST(MatrixTest, ShapeMismatchThrows) {
    Matrix a(2, 3), b(4, 3);
    EXPECT_THROW(a + b, std::invalid_argument);
}

TEST(MatrixTest, DotShapeMismatchThrows) {
    Matrix a(2, 3), b(4, 2);
    EXPECT_THROW(a.dot(b), std::invalid_argument);
}

TEST(MatrixTest, XavierInit) {
    Matrix m = Matrix::xavier(10, 10);
    // All values should be within Xavier range
    double limit = std::sqrt(6.0 / 20.0);
    for (int i = 0; i < m.rows; i++)
        for (int j = 0; j < m.cols; j++)
            EXPECT_LE(std::abs(m(i, j)), limit + 1e-9);
}

// ── Activation Tests ──────────────────────────────────────────────────────────

TEST(ActivationTest, SigmoidRange) {
    Matrix m(1, 3);
    m(0,0) = -10.0; m(0,1) = 0.0; m(0,2) = 10.0;
    Matrix s = Activation::sigmoid(m);
    EXPECT_NEAR(s(0, 0), 0.0, 1e-4);
    EXPECT_NEAR(s(0, 1), 0.5, 1e-9);
    EXPECT_NEAR(s(0, 2), 1.0, 1e-4);
}

TEST(ActivationTest, ReLUZeroForNegative) {
    Matrix m(1, 3);
    m(0,0) = -5.0; m(0,1) = 0.0; m(0,2) = 3.0;
    Matrix r = Activation::relu(m);
    EXPECT_DOUBLE_EQ(r(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(r(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(r(0, 2), 3.0);
}

TEST(ActivationTest, TanhRange) {
    Matrix m(1, 2);
    m(0,0) = -100.0; m(0,1) = 100.0;
    Matrix t = Activation::tanh_fn(m);
    EXPECT_NEAR(t(0, 0), -1.0, 1e-6);
    EXPECT_NEAR(t(0, 1),  1.0, 1e-6);
}

TEST(ActivationTest, UnknownActivationThrows) {
    EXPECT_THROW(Activation::get("unknown"), std::invalid_argument);
}

// ── Neural Network Tests ──────────────────────────────────────────────────────

TEST(NeuralNetworkTest, ForwardShapeCorrect) {
    NeuralNetwork nn;
    nn.add_layer(2, 4, "sigmoid");
    nn.add_layer(4, 1, "sigmoid");

    Matrix X(3, 2, 0.5);
    Matrix out = nn.predict(X);
    EXPECT_EQ(out.rows, 3);
    EXPECT_EQ(out.cols, 1);
}

TEST(NeuralNetworkTest, OutputInSigmoidRange) {
    NeuralNetwork nn;
    nn.add_layer(2, 4, "sigmoid");
    nn.add_layer(4, 1, "sigmoid");

    Matrix X(4, 2, 1.0);
    Matrix out = nn.predict(X);
    for (int i = 0; i < out.rows; i++) {
        EXPECT_GE(out(i, 0), 0.0);
        EXPECT_LE(out(i, 0), 1.0);
    }
}

TEST(NeuralNetworkTest, NoLayersThrows) {
    NeuralNetwork nn;
    Matrix X(2, 2), y(2, 1);
    EXPECT_THROW(nn.train(X, y, 0.1, 10), std::runtime_error);
}

TEST(NeuralNetworkTest, LearnXOR) {
    // XOR should be solvable with enough epochs
    Matrix X(4, 2);
    X(0,0)=0; X(0,1)=0;
    X(1,0)=0; X(1,1)=1;
    X(2,0)=1; X(2,1)=0;
    X(3,0)=1; X(3,1)=1;

    Matrix y(4, 1);
    y(0,0)=0; y(1,0)=1; y(2,0)=1; y(3,0)=0;

    NeuralNetwork nn;
    nn.add_layer(2, 8, "sigmoid");
    nn.add_layer(8, 1, "sigmoid");
    nn.train(X, y, 0.5, 10000, 10000, false);

    auto labels = nn.classify(X);
    EXPECT_EQ(labels[0], 0); // 0 XOR 0 = 0
    EXPECT_EQ(labels[1], 1); // 0 XOR 1 = 1
    EXPECT_EQ(labels[2], 1); // 1 XOR 0 = 1
    EXPECT_EQ(labels[3], 0); // 1 XOR 1 = 0
}

TEST(NeuralNetworkTest, SaveLoad) {
    NeuralNetwork nn;
    nn.add_layer(2, 4, "sigmoid");
    nn.add_layer(4, 1, "sigmoid");

    Matrix X(1, 2, 0.5);
    Matrix before = nn.predict(X);

    nn.save("/tmp/test_model.txt");

    NeuralNetwork nn2;
    nn2.add_layer(2, 4, "sigmoid");
    nn2.add_layer(4, 1, "sigmoid");
    nn2.load("/tmp/test_model.txt");

    Matrix after = nn2.predict(X);
    EXPECT_NEAR(before(0, 0), after(0, 0), 1e-9);
}

// ── DataLoader Tests ──────────────────────────────────────────────────────────

TEST(DataLoaderTest, AccuracyPerfect) {
    std::vector<int> pred  = {0, 1, 1, 0};
    std::vector<int> truth = {0, 1, 1, 0};
    EXPECT_DOUBLE_EQ(DataLoader::accuracy(pred, truth), 1.0);
}

TEST(DataLoaderTest, AccuracyHalf) {
    std::vector<int> pred  = {0, 0, 1, 1};
    std::vector<int> truth = {1, 1, 0, 0};
    EXPECT_DOUBLE_EQ(DataLoader::accuracy(pred, truth), 0.0);
}

TEST(DataLoaderTest, AccuracySizeMismatchThrows) {
    std::vector<int> pred = {0, 1};
    std::vector<int> truth = {0};
    EXPECT_THROW(DataLoader::accuracy(pred, truth), std::invalid_argument);
}

TEST(DataLoaderTest, NormalizeBounds) {
    Matrix X(3, 2);
    X(0,0)=0; X(0,1)=10;
    X(1,0)=5; X(1,1)=20;
    X(2,0)=10; X(2,1)=30;
    Matrix norm = DataLoader::normalize(X);
    for (int i = 0; i < norm.rows; i++)
        for (int j = 0; j < norm.cols; j++) {
            EXPECT_GE(norm(i, j), 0.0);
            EXPECT_LE(norm(i, j), 1.0);
        }
}

TEST(DataLoaderTest, MissingFileThrows) {
    EXPECT_THROW(DataLoader::load_csv("nonexistent.csv"), std::runtime_error);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
