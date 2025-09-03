// Copyright (c) AntGroup, Inc. All rights reserved.

#pragma once

#include <random>

namespace optk {
class RandomGenerator {
 public:
  explicit RandomGenerator() = default;
  explicit RandomGenerator(int seed) {
    setSeed(seed);
  };


  void setSeed(int seed);

  // 均匀分布（浮点数）
  std::vector<double> generateUniformRealVector(int n, double min = 0.0, double max = 1.0, int precision = 4);

  // 正态分布（浮点数）
  std::vector<double> generateNormalDistributionVector(int n, double mean = 0.0, double stddev = 1.0,
                                                       int precision = 4);

 private:
  std::default_random_engine generator;
};
}  // namespace optk
