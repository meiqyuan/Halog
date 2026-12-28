//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog I/O 代价模型实现。

#include "db/ha_log_cost_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

namespace ROCKSDB_NAMESPACE {

namespace {

double ReadEnvDouble(const char* name, double default_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const double value = std::strtod(raw, &end);
  if (end == raw || *end != '\0' || !std::isfinite(value)) {
    return default_value;
  }
  return value;
}

double SanitizePositive(double value, double fallback) {
  if (!std::isfinite(value) || value <= 0.0) {
    return fallback;
  }
  return value;
}

double SanitizeGcG(double value) {
  if (!std::isfinite(value) || value <= 0.0 || value >= 1.0) {
    return HaLogCostModel::kDefaultGcG;
  }
  return value;
}

double SanitizeGamma(double value) {
  if (!std::isfinite(value) || value < 0.0 || value >= 1.0) {
    return HaLogCostModel::kDefaultCmsGamma;
  }
  return value;
}

uint16_t ClampToThreshold(double value) {
  if (!std::isfinite(value) || value <= 0.0) {
    return 0;
  }
  const double max_value =
      static_cast<double>(std::numeric_limits<uint16_t>::max());
  if (value >= max_value) {
    return std::numeric_limits<uint16_t>::max();
  }
  // 向下截断到 uint16_t 合法范围
  return static_cast<uint16_t>(value);
}

}  // namespace

HaLogCostModel::HaLogCostModel()
    : bw_mbps_(SanitizePositive(ReadEnvDouble("HALOG_BW_MBPS", kDefaultBwMBps),
                                kDefaultBwMBps)),
      bsr_mbps_(SanitizePositive(
          ReadEnvDouble("HALOG_BSR_MBPS", kDefaultBsrMBps),
          kDefaultBsrMBps)),
      br_mbps_(SanitizePositive(
          ReadEnvDouble("HALOG_BR_MBPS", kDefaultBrMBps), kDefaultBrMBps)),
      tr_us_(SanitizePositive(ReadEnvDouble("HALOG_TR_US", kDefaultTrUs),
                              kDefaultTrUs)),
      gc_g_(SanitizeGcG(ReadEnvDouble("HALOG_GC_G", kDefaultGcG))),
      cms_gamma_(SanitizeGamma(
          ReadEnvDouble("HALOG_GAMMA", kDefaultCmsGamma))) {}

HaLogCostModel::HaLogCostModel(double seq_write_mbps, double seq_read_mbps,
                               double random_read_mbps,
                               double random_read_latency_us,
                               double gc_garbage_ratio,
                               double cms_decay_gamma)
    : bw_mbps_(SanitizePositive(seq_write_mbps, kDefaultBwMBps)),
      bsr_mbps_(SanitizePositive(seq_read_mbps, kDefaultBsrMBps)),
      br_mbps_(SanitizePositive(random_read_mbps, kDefaultBrMBps)),
      tr_us_(SanitizePositive(random_read_latency_us, kDefaultTrUs)),
      gc_g_(SanitizeGcG(gc_garbage_ratio)),
      cms_gamma_(SanitizeGamma(cms_decay_gamma)) {}

double HaLogCostModel::beta_gc() const {
  // gc_g_ 已被约束到 (0, 1)
  return (1.0 - gc_g_) / gc_g_;
}

double HaLogCostModel::UpdateCacheMissRate(double current_miss_rate) {
  if (!std::isfinite(current_miss_rate) || current_miss_rate < 0.0) {
    current_miss_rate = kFallbackCacheMissRate;
  } else if (current_miss_rate > 1.0) {
    current_miss_rate = 1.0;
  }
  std::lock_guard<std::mutex> lock(m_mutex_);
  if (!has_m_ewma_) {
    m_ewma_ = current_miss_rate;
    has_m_ewma_ = true;
  } else {
    m_ewma_ = 0.2 * current_miss_rate + 0.8 * m_ewma_;
  }
  return m_ewma_;
}

double HaLogCostModel::GetCacheMissRate() const {
  std::lock_guard<std::mutex> lock(m_mutex_);
  if (!has_m_ewma_) {
    return kFallbackCacheMissRate;
  }
  return m_ewma_;
}

void HaLogCostModel::ComputeThresholds(size_t value_size, double remaining_wa,
                                       double cache_miss_rate,
                                       uint16_t* tau_down,
                                       uint16_t* tau_up) const {
  if (tau_down == nullptr || tau_up == nullptr) {
    return;
  }
  *tau_down = 0;
  *tau_up = 0;

  const double V = static_cast<double>(value_size);
  const double P = static_cast<double>(kPointerSize);
  double wc = remaining_wa;
  if (!std::isfinite(wc) || wc < 0.0) {
    wc = 0.0;
  }

  // Bw/Bsr/Br 单位 MB/s 与 bytes/us 数值相等（1 MB/s = 1e6 B/s = 1 B/us）
  const double bw = bw_mbps_;
  const double bsr = bsr_mbps_;
  const double br = br_mbps_;
  const double tr = tr_us_;
  if (!(bw > 0.0) || !(bsr > 0.0) || !(br > 0.0) || !(tr > 0.0)) {
    return;
  }

  const double beta = beta_gc();
  const double seq_terms = 1.0 / bw + 1.0 / bsr;
  const double read_denom = tr + V / br;
  if (!(read_denom > 0.0) || !std::isfinite(read_denom)) {
    return;
  }

  // 帕累托均衡点
  const double theta_star =
      (((V - P) * wc) - V * beta) * seq_terms / read_denom;
  // 防抖动带宽项
  const double delta_up = (V - P) / (bw * read_denom);
  const double delta_down = V / (bw * read_denom);
  const double theta_up = theta_star + 1.0 + delta_up;
  double theta_down = std::max(0.0, theta_star - delta_down);

  // theta* <= 0（最底层 W_c 极小、V <= P 等）时避免误剥离：
  // tau_down = 0 保证不会把内联 Value 强行热转冷。
  if (theta_star <= 0.0) {
    theta_down = 0.0;
  }

  // m 缺失、非法或过小时使用保底值，避免除零或阈值爆炸
  double m = cache_miss_rate;
  if (!std::isfinite(m) || m < kMinCacheMissRate) {
    m = kFallbackCacheMissRate;
  } else if (m > 1.0) {
    m = 1.0;
  }
  const double decay_factor = 1.0 - cms_gamma_;
  double scale = m * decay_factor;
  if (!std::isfinite(scale) || scale <= 1e-12) {
    scale = kFallbackCacheMissRate *
            std::max(1e-6, 1.0 - SanitizeGamma(cms_gamma_));
  }

  uint16_t td = ClampToThreshold(theta_down / scale);
  uint16_t tu = ClampToThreshold(theta_up / scale);
  if (td > tu) {
    td = tu;
  }
  *tau_down = td;
  *tau_up = tu;
}

double HaLogCostModel::EstimateRemainingWriteAmplification(int output_level,
                                                           int num_levels) {
  if (num_levels <= 1) {
    return 1.0;
  }
  if (output_level < 0) {
    output_level = 0;
  }
  if (output_level >= num_levels) {
    output_level = num_levels - 1;
  }
  const int remaining_levels = std::max(1, num_levels - output_level);
  return static_cast<double>(remaining_levels);
}

}  // namespace ROCKSDB_NAMESPACE
