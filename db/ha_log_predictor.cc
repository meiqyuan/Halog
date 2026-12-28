//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog 热/冷预测器：无锁 Count-Min Sketch + 原子衰减。

#include "db/ha_log_predictor.h"

#include <algorithm>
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
    decay_interval_ = static_cast<uint64_t>(width_) * 10;
    if (decay_interval_ == 0) {
      decay_interval_ = 1;
    }
  }

  table_.reset(new std::atomic<uint16_t>[static_cast<size_t>(depth_) * width_]);
  for (size_t i = 0; i < static_cast<size_t>(depth_) * width_; ++i) {
    table_[i].store(0, std::memory_order_relaxed);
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
  return EstimateHeat(key) >= hot_threshold_;
}

uint16_t HotColdPredictor::EstimateHeat(const Slice& key) const {
  uint16_t minv = std::numeric_limits<uint16_t>::max();
  for (uint32_t i = 0; i < depth_; ++i) {
    const uint32_t h = Hash(key.data(), key.size(), kSeeds[i]);
    minv = std::min(minv, Cell(i, h).load(std::memory_order_relaxed));
  }
  return minv;
}

void HotColdPredictor::RecordAccess(const Slice& key) {
  const uint64_t total =
      total_accesses_.fetch_add(1, std::memory_order_relaxed) + 1;

  for (uint32_t i = 0; i < depth_; ++i) {
    const uint32_t h = Hash(key.data(), key.size(), kSeeds[i]);
    SaturatingIncrement(Cell(i, h));
  }

  if (decay_interval_ > 0 && (total % decay_interval_) == 0) {
    Decay();
  }
}

void HotColdPredictor::Decay() {
  const size_t num_cells = static_cast<size_t>(depth_) * width_;
  for (size_t i = 0; i < num_cells; ++i) {
    std::atomic<uint16_t>& cell = table_[i];
    uint16_t value = cell.load(std::memory_order_relaxed);
    while (value > 0) {
      const uint16_t next = static_cast<uint16_t>(value >> 1);
      if (cell.compare_exchange_weak(value, next, std::memory_order_relaxed,
                                     std::memory_order_relaxed)) {
        break;
      }
    }
  }
}

}  // namespace ROCKSDB_NAMESPACE
