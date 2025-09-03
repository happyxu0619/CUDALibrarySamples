// Copyright (c) AntGroup, Inc. All rights reserved.

#include "random_utils.h"

namespace optk {

void RandomGenerator::setSeed(const int seed) { generator.seed(seed); }

std::vector<double> RandomGenerator::generateUniformRealVector(const int n, const double min, const double max,
                                                               const int precision) {
  const double scale = std::pow(10, precision);
  std::uniform_real_distribution distribution(min, max);

  std::vector<double> result(n);
  for (int i = 0; i < n; ++i) {
    const double raw = distribution(generator);
    result[i] = std::round(raw * scale) / scale;
  }

  return result;
}

std::vector<double> RandomGenerator::generateNormalDistributionVector(const int n, const double mean,
                                                                      const double stddev, const int precision) {
  const double scale = std::pow(10, precision);
  // 创建正态分布
  std::normal_distribution distribution(mean, stddev);
  // 生成 n 维 vector
  std::vector<double> result(n);
  for (int i = 0; i < n; ++i) {
    const double raw = distribution(generator);
    result[i] = std::round(raw * scale) / scale;
  }

  return result;
}

}  // namespace optk
