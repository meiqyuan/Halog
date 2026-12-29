//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog 热/冷预测器：无锁 Count-Mean-Min (CMM) 热度估算实现。

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

#include "rocksdb/slice.h"
#include "util/hash.h"

namespace ROCKSDB_NAMESPACE {

// 无锁 Count-Mean-Min (CMM) 预测器。
// - 默认 4 行 × 131072 列，u16 饱和计数器（约 1MB），默认每 2*width 次访问半衰
// - RecordAccess(key): 记录一次读访问，同时维护每行 counter 总和 row_sums_
// - Estimate(key): Count-Min 原始最小值与 CMM 行估计中位数的较小值；
//   通过 (row_sum - cell) / (width - 1) 扣除均匀碰撞底噪
// - IsHot(key): 若估计访问次数 >= hot_threshold_ 则认为是热
class HotColdPredictor {
 public:
  // width 必须为 2 的幂，便于使用 mask 加速取模。
  // decay_interval 为 0 时使用默认值 2 * width（默认约 262144 次访问）。
  explicit HotColdPredictor(uint32_t width = 1u << 17, uint32_t depth = 4,
                            uint32_t hot_threshold = 8,
                            uint64_t decay_interval = 0);
  ~HotColdPredictor();

  HotColdPredictor(const HotColdPredictor&) = delete;
  HotColdPredictor& operator=(const HotColdPredictor&) = delete;

  bool IsHot(const Slice& key) const;

  // CMM 热度估算（扣除行内平均碰撞噪声后的中位数与原始最小值取 min）
  uint16_t Estimate(const Slice& key) const;

  // 兼容旧接口，等价于 Estimate(key)
  uint16_t EstimateHeat(const Slice& key) const { return Estimate(key); }

  void RecordAccess(const Slice& key);

  // 将所有计数器按原子 CAS 右移 1 位（半衰），并重算每行 row_sums_
  void Decay();

  uint64_t decay_interval() const { return decay_interval_; }

 private:
  static constexpr uint32_t kMaxDepth = 8;
  static constexpr std::array<uint32_t, kMaxDepth> kSeeds = {
      0x1234abcdU, 0x9e3779b9U, 0x7f4a7c15U, 0x85ebca6bU,
      0xc2b2ae35U, 0x27d4eb2fU, 0x165667b1U, 0xd3a2646cU};

  std::atomic<uint16_t>& Cell(uint32_t row, uint32_t hash) {
    return table_[row * width_ + (hash & mask_)];
  }
  const std::atomic<uint16_t>& Cell(uint32_t row, uint32_t hash) const {
    return table_[row * width_ + (hash & mask_)];
  }

  static void SaturatingIncrement(std::atomic<uint16_t>& cell);

  std::atomic<uint64_t> total_accesses_{0};
  uint32_t width_;
  uint32_t depth_;
  uint32_t mask_;
  uint32_t hot_threshold_;
  uint64_t decay_interval_;
  std::unique_ptr<std::atomic<uint16_t>[]> table_;
  // 每行所有 u16 counter 的和，用于 CMM 噪声估计；Decay 时按衰减后的实际计数重算
  std::array<std::atomic<uint64_t>, kMaxDepth> row_sums_;
};

}  // namespace ROCKSDB_NAMESPACE
