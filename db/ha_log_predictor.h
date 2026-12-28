//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog 热/冷预测器：无锁 Count-Min Sketch 实现。

#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>

#include "rocksdb/slice.h"
#include "util/hash.h"

namespace ROCKSDB_NAMESPACE {

// 无锁 Count-Min Sketch 预测器。
// - 默认 4 行 × 131072 列，u16 饱和计数器（约 1MB）
// - RecordAccess(key): 记录一次读访问
// - EstimateHeat(key): 估算访问热度
// - IsHot(key): 若估计访问次数 >= hot_threshold_ 则认为是热
class HotColdPredictor {
 public:
  // width 必须为 2 的幂，便于使用 mask 加速取模
  explicit HotColdPredictor(uint32_t width = 1u << 17, uint32_t depth = 4,
                            uint32_t hot_threshold = 8,
                            uint64_t decay_interval = 1000000);
  ~HotColdPredictor();

  HotColdPredictor(const HotColdPredictor&) = delete;
  HotColdPredictor& operator=(const HotColdPredictor&) = delete;

  bool IsHot(const Slice& key) const;

  uint16_t EstimateHeat(const Slice& key) const;

  void RecordAccess(const Slice& key);

  // 将所有计数器按原子 CAS 右移 1 位（半衰）
  void Decay();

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
};

}  // namespace ROCKSDB_NAMESPACE
