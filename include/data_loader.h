#pragma once

#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
#include "matrix.h"

/**
 * DataLoader - Utilities for loading CSV datasets into Matrix objects.
 *
 * CSV format expected:
 *   feature1,feature2,...,featureN,label
 *   0.1,0.5,...,0.3,1
 *   ...
 */
namespace DataLoader {

    struct Dataset {
        Matrix X;
        Matrix y;
        int n_samples;
        int n_features;
    };

    /**
     * Load a CSV file where the last column is the label.
     * Skips the header row if skip_header=true.
     */
    inline Dataset load_csv(const std::string& path,
                             bool skip_header = true,
                             char delimiter = ',') {
        std::ifstream file(path);
        if (!file.is_open())
            throw std::runtime_error("Cannot open file: " + path);

        std::vector<std::vector<double>> rows;
        std::string line;

        if (skip_header) std::getline(file, line); // skip header

        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::vector<double> row;
            std::stringstream ss(line);
            std::string cell;
            while (std::getline(ss, cell, delimiter))
                row.push_back(std::stod(cell));
            rows.push_back(row);
        }

        if (rows.empty())
            throw std::runtime_error("CSV file is empty: " + path);

        int n = rows.size();
        int f = rows[0].size() - 1; // last column = label

        Matrix X(n, f), y(n, 1);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < f; j++)
                X(i, j) = rows[i][j];
            y(i, 0) = rows[i][f];
        }

        return {X, y, n, f};
    }

    /**
     * Normalise features to [0, 1] range (min-max scaling).
     */
    inline Matrix normalize(const Matrix& X) {
        Matrix result = X;
        for (int j = 0; j < X.cols; j++) {
            double mn = X(0, j), mx = X(0, j);
            for (int i = 1; i < X.rows; i++) {
                mn = std::min(mn, X(i, j));
                mx = std::max(mx, X(i, j));
            }
            double range = (mx - mn) > 1e-9 ? mx - mn : 1.0;
            for (int i = 0; i < X.rows; i++)
                result(i, j) = (X(i, j) - mn) / range;
        }
        return result;
    }

    /**
     * Compute classification accuracy given predicted labels and ground truth.
     */
    inline double accuracy(const std::vector<int>& pred,
                           const std::vector<int>& truth) {
        if (pred.size() != truth.size())
            throw std::invalid_argument("Size mismatch in accuracy()");
        int correct = 0;
        for (size_t i = 0; i < pred.size(); i++)
            if (pred[i] == truth[i]) correct++;
        return static_cast<double>(correct) / pred.size();
    }

} // namespace DataLoader
