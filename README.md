# 🧠 Neural Network from Scratch in C++

![C++](https://img.shields.io/badge/C++-17-00599C?logo=c%2B%2B&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-3.16%2B-064F8C?logo=cmake)
![Google Test](https://img.shields.io/badge/Google_Test-1.14-4285F4?logo=google)
![CI](https://github.com/YOUR_USERNAME/neural-network-cpp/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS-lightgrey)

> A fully functional **feedforward neural network** built from scratch in modern C++17 — **no ML libraries**. Implements forward propagation, backpropagation, and gradient descent using only the STL.

---

## ✨ Features

- 🔢 **Custom Matrix class** — dot product, transpose, element-wise ops, Xavier/He init
- ⚡ **Activation functions** — Sigmoid, ReLU, Tanh, Linear (with derivatives)
- 🧠 **Configurable architecture** — any number of layers and neurons
- 📉 **Backpropagation** — MSE loss, SGD optimiser, fully hand-derived gradients
- 💾 **Model persistence** — save/load trained weights to disk
- 📂 **CSV DataLoader** — load datasets, min-max normalisation, accuracy metric
- ✅ **30+ unit tests** — Google Test, covering matrix ops, activations, and training
- 🔁 **CI/CD** — GitHub Actions on Ubuntu and macOS

---

## 🏗️ Architecture

```
Input Layer ──▶ [W₁, b₁] ──▶ Activation ──▶ [W₂, b₂] ──▶ ... ──▶ Output
                    ▲                              ▲
                    └──────── Backpropagation ─────┘
                              (chain rule, SGD)
```

| Component | File |
|---|---|
| Matrix math engine | `include/matrix.h` |
| Activation functions | `include/activations.h` |
| Neural network (forward + backprop) | `include/neural_network.h` |
| CSV loader & utilities | `include/data_loader.h` |
| Demo program | `src/main.cpp` |
| Unit tests (Google Test) | `tests/test_nn.cpp` |

---

## 🚀 Quickstart

### Prerequisites
- C++17 compiler (`g++ 9+` or `clang++ 10+`)
- CMake 3.16+
- Internet connection (CMake auto-downloads Google Test)

### Build & Run

```bash
git clone https://github.com/YOUR_USERNAME/neural-network-cpp.git
cd neural-network-cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

./build/nn_demo
```

### Run Tests

```bash
ctest --test-dir build -V
```

---

## 📸 Sample Output

```
╔══════════════════════════════════════════╗
║   Neural Network from Scratch in C++    ║
╚══════════════════════════════════════════╝

==================================================
  XOR Problem
==================================================
Training XOR (2-4-1 network, 5000 epochs)...

Epoch 1000 | Loss: 0.2481
Epoch 2000 | Loss: 0.0843
Epoch 3000 | Loss: 0.0312
Epoch 4000 | Loss: 0.0154
Epoch 5000 | Loss: 0.0089

Predictions:
Input       Expected    Predicted   Class
--------------------------------------------------
0 XOR 0     0           0.0421      0
0 XOR 1     1           0.9612      1
1 XOR 0     1           0.9587      1
1 XOR 1     0           0.0398      0
```

---

## 🔧 Usage

```cpp
#include "neural_network.h"

// Build a 2-4-1 network
NeuralNetwork nn;
nn.add_layer(2, 4, "sigmoid");   // hidden layer
nn.add_layer(4, 1, "sigmoid");   // output layer

// Train
nn.train(X, y, /*lr=*/0.1, /*epochs=*/5000);

// Predict
Matrix predictions = nn.predict(X_test);

// Classify (threshold = 0.5)
auto labels = nn.classify(X_test);

// Save & load weights
nn.save("models/my_model.txt");
nn.load("models/my_model.txt");
```

---

## 📁 Project Structure

```
neural-network-cpp/
├── include/
│   ├── matrix.h           # Matrix math engine
│   ├── activations.h      # Sigmoid, ReLU, Tanh + derivatives
│   ├── neural_network.h   # Forward pass, backprop, SGD
│   └── data_loader.h      # CSV loader, normalisation
├── src/
│   └── main.cpp           # Demo: XOR + CSV training
├── tests/
│   └── test_nn.cpp        # 30+ Google Test unit tests
├── data/
│   └── dataset.csv        # Sample dataset
├── .github/workflows/
│   └── ci.yml             # Build + test on Ubuntu & macOS
├── CMakeLists.txt
├── .gitignore
└── README.md
```

---

## 🧮 Math Behind It

**Forward pass:**
```
z = X·W + b
a = activation(z)
```

**Loss (MSE):**
```
L = (1/n) Σ (ŷ - y)²
```

**Backpropagation (chain rule):**
```
δ_out = (ŷ - y) · activation'(z)
dW    = aᵀ · δ
δ_prev = δ · Wᵀ
W ← W - lr · dW
```

---

## 📜 License

MIT © [Your Name](https://github.com/YOUR_USERNAME)

---

## 🙋 Author

**Chandrasekhar Thimmappagari**
- GitHub: [@chandrasekharTH](https://github.com/chandrasekharTH)
- LinkedIn: [your-linkedin](https://linkedin.com/in/your-linkedin)
