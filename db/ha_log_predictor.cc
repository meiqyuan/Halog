//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog 热/冷预测器：无锁 Count-Mean-Min (CMM) + 原子衰减。

#include "db/ha_log_predictor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ROCKSDB_NAMESPACE {

HotColdPredictor::HotColdPredictor(uint32_t width, uint32_t depth,
                                   uint32_t hot_threshold,
                                   uint64_t decay_interval)
    : width_(width),
      depth_(depth),
      mask_(width - 1),
      hot_threshold_(hot_threshold),
      decay_interval_(decay_interval) {
  // 若 width 不是 2 的幂，则向上取整到最近的 2 的幂
  if (width_ == 0 || (width_ & (width_ - 1)) != 0) {
    uint32_t p2 = 1;
    while (p2 < width_) {
      p2 <<= 1;
    }
    width_ = p2;
  }
  mask_ = width_ - 1;
  depth_ = std::max<uint32_t>(1, depth_);
  depth_ = std::min<uint32_t>(depth_, kMaxDepth);

  if (decay_interval_ == 0) {
    // 缩短衰减周期：每 2 * width 次访问半衰一次（默认 width=131072 时为 262144）
    decay_interval_ = static_cast<uint64_t>(width_) * 2;
    if (decay_interval_ == 0) {
      decay_interval_ = 1;
    }
  }

  table_.reset(new std::atomic<uint16_t>[static_cast<size_t>(depth_) * width_]);
  for (size_t i = 0; i < static_cast<size_t>(depth_) * width_; ++i) {
    table_[i].store(0, std::memory_order_relaxed);
  }
  for (uint32_t i = 0; i < depth_; ++i) {
    row_sums_[i].store(0, std::memory_order_relaxed);
  }
}

HotColdPredictor::~HotColdPredictor() = default;

void HotColdPredictor::SaturatingIncrement(std::atomic<uint16_t>& cell) {
  uint16_t value = cell.load(std::memory_order_relaxed);
  while (value != std::numeric_limits<uint16_t>::max()) {
    if (cell.compare_exchange_weak(value,
                                   static_cast<uint16_t>(value + 1),
                                   std::memory_order_relaxed,
                                   std::memory_order_relaxed)) {
      return;
    }
  }
}

bool HotColdPredictor::IsHot(const Slice& key) const {
  return Estimate(key) >= hot_threshold_;
}

uint16_t HotColdPredictor::Estimate(const Slice& key) const {
  std::array<double, kMaxDepth> corrected{};
  uint16_t raw_cms_min = std::numeric_limits<uint16_t>::max();
  const uint64_t sigma_denom = width_ > 1 ? (width_ - 1) : 1;

  for (uint32_t i = 0; i < depth_; ++i) {
    const uint32_t h = Hash(key.data(), key.size(), kSeeds[i]);
    const uint16_t cell = Cell(i, h).load(std::memory_order_relaxed);
    raw_cms_min = std::min(raw_cms_min, cell);

    // Count-Mean-Min：从本行总计数中扣除该 cell 自身，估计其余 cell 的
    // 平均碰撞噪声，再将该 cell 减去噪声（不小于 0）。
    const uint64_t row_sum = row_sums_[i].load(std::memory_order_relaxed);
    const uint64_t other_sum = row_sum > cell ? (row_sum - cell) : 0;
    const double noise =
        static_cast<double>(other_sum) / static_cast<double>(sigma_denom);
    const double corrected_value =
        std::max(0.0, static_cast<double>(cell) - noise);
    corrected[i] = corrected_value;
  }

  std::sort(corrected.begin(), corrected.begin() + depth_);
  double cmm_median = 0.0;
  if ((depth_ & 1U) != 0U) {
    cmm_median = corrected[depth_ / 2];
  } else {
    cmm_median = 0.5 * (corrected[depth_ / 2 - 1] + corrected[depth_ / 2]);
  }
  // 向下取整抑制残余碰撞底噪，并限制在 uint16_t 范围内
  const double max_u16 =
      static_cast<double>(std::numeric_limits<uint16_t>::max());
  uint16_t cmm_estimate = 0;
  if (cmm_median >= max_u16) {
    cmm_estimate = std::numeric_limits<uint16_t>::max();
  } else if (cmm_median > 0.0) {
    cmm_estimate = static_cast<uint16_t>(std::floor(cmm_median));
  }
  return std::min(raw_cms_min, cmm_estimate);
}

void HotColdPredictor::RecordAccess(const Slice& key) {
  const uint64_t total =
      total_accesses_.fetch_add(1, std::memory_order_relaxed) + 1;

  for (uint32_t i = 0; i < depth_; ++i) {
    const uint32_t h = Hash(key.data(), key.size(), kSeeds[i]);
    SaturatingIncrement(Cell(i, h));
    row_sums_[i].fetch_add(1, std::memory_order_relaxed);
  }

  if (decay_interval_ > 0 && (total % decay_interval_) == 0) {
    Decay();
  }
}

void HotColdPredictor::Decay() {
  for (uint32_t row = 0; row < depth_; ++row) {
    uint64_t row_sum = 0;
    const size_t row_offset = static_cast<size_t>(row) * width_;
    for (uint32_t col = 0; col < width_; ++col) {
      std::atomic<uint16_t>& cell = table_[row_offset + col];
      uint16_t value = cell.load(std::memory_order_relaxed);
      while (value > 0) {
        const uint16_t next = static_cast<uint16_t>(value >> 1);
        if (cell.compare_exchange_weak(value, next, std::memory_order_relaxed,
                                       std::memory_order_relaxed)) {
          value = next;
          break;
        }
      }
      row_sum += value;
    }
    row_sums_[row].store(row_sum, std::memory_order_relaxed);
  }
}

}  // namespace ROCKSDB_NAMESPACE
