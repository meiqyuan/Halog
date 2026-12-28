//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog I/O 代价模型：根据硬件参数、剩余写放大、Block Cache 未命中率与 CMS
// 衰减参数，计算冷热双向流转的防抖动双阈值并映射为 CMS 计数门槛。

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "rocksdb/rocksdb_namespace.h"

namespace ROCKSDB_NAMESPACE {

class HaLogCostModel {
 public:
  // 默认 NVMe 参数
  static constexpr double kDefaultBwMBps = 2000.0;       // 顺序写带宽
  static constexpr double kDefaultBsrMBps = 3000.0;      // 顺序读带宽
  static constexpr double kDefaultBrMBps = 1500.0;       // 随机读带宽
  static constexpr double kDefaultTrUs = 80.0;           // 单次随机读延迟(us)
  static constexpr double kDefaultGcG = 0.5;             // GC 触发垃圾率
  static constexpr double kDefaultCmsGamma = 0.5;        // CMS 衰减系数
  static constexpr size_t kPointerSize = 18;             // 指针尺寸 P
  static constexpr double kMinCacheMissRate = 0.05;      // m 过小时使用保底值
  static constexpr double kFallbackCacheMissRate = 0.2;  // 保底 m

  // 使用默认 NVMe 参数，并读取环境变量覆盖：
  // HALOG_BW_MBPS / HALOG_BSR_MBPS / HALOG_BR_MBPS / HALOG_TR_US /
  // HALOG_GC_G（可选 HALOG_GAMMA）。
  HaLogCostModel();

  // 显式指定全部参数（主要供测试使用，不读取环境变量；非法值自动回退默认值）
  HaLogCostModel(double seq_write_mbps, double seq_read_mbps,
                 double random_read_mbps, double random_read_latency_us,
                 double gc_garbage_ratio, double cms_decay_gamma = kDefaultCmsGamma);

  HaLogCostModel(const HaLogCostModel&) = delete;
  HaLogCostModel& operator=(const HaLogCostModel&) = delete;

  // 系统参数访问器
  double sequential_write_mbps() const { return bw_mbps_; }
  double sequential_read_mbps() const { return bsr_mbps_; }
  double random_read_mbps() const { return br_mbps_; }
  double random_read_latency_us() const { return tr_us_; }
  double gc_garbage_ratio() const { return gc_g_; }
  double beta_gc() const;
  double cms_decay_gamma() const { return cms_gamma_; }
  size_t pointer_size() const { return kPointerSize; }

  // EWMA 更新实时 Block Cache 未命中率 m：
  // 首次采样直接初始化，之后 m_ewma = 0.2 * m_curr + 0.8 * m_prev。
  double UpdateCacheMissRate(double current_miss_rate);

  // 返回当前平滑后的未命中率（尚未采样时返回保底值 0.2）
  double GetCacheMissRate() const;

  // 计算防抖动双阈值并映射为 CMS 计数门槛 [tau_down, tau_up]。
  // 所有边界情况（缺失/极小 m、theta* <= 0、非法输入）均做保护，
  // 并保证结果位于 uint16_t 合法范围且 tau_down <= tau_up。
  void ComputeThresholds(size_t value_size, double remaining_wa,
                         double cache_miss_rate, uint16_t* tau_down,
                         uint16_t* tau_up) const;

  // 根据 Compaction 输出层级估算剩余期望写放大 W_c：
  // 输出层越深 W_c 越小（最底层为 1.0，向上按剩余层数线性增长）。
  static double EstimateRemainingWriteAmplification(int output_level,
                                                    int num_levels);

 private:
  double bw_mbps_;
  double bsr_mbps_;
  double br_mbps_;
  double tr_us_;
  double gc_g_;
  double cms_gamma_;

  mutable std::mutex m_mutex_;
  double m_ewma_ = kFallbackCacheMissRate;
  bool has_m_ewma_ = false;
};

}  // namespace ROCKSDB_NAMESPACE
