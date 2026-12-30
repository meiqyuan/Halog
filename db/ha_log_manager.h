//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog vLog 管理器：管理 Hot-vLog 与 Cold-vLog 的写入与按指针读取。
//
// 存储格式：
// - Hot Log：轻量顺序追加，无块压缩，指针 offset 即文件内字节偏移。
// - Cold Log：按 64MB 切段，段内按 Data Block（~16KB）组织并可选压缩；
//   段轮换/关闭时在段尾追加不压缩的 BlockIndex 与固定长度 Footer。
//   Footer 布局（20 字节）：[index_offset: u64][index_size: u64][magic: u32]
//   BlockIndex 布局：[index_magic: u32][num_blocks: u32] + N * {
//       logical_start: u64, physical_offset: u64,
//       compressed_size: u32, uncompressed_size: u32, compression: u8 }
//   Cold 指针的 offset 是段内逻辑偏移（未压缩字节偏移）。

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rocksdb/compression_type.h"
#include "rocksdb/env.h"
#include "rocksdb/ha_log_types.h"
#include "rocksdb/slice.h"
#include "rocksdb/status.h"

// HaLog 调试日志宏：
// - 默认情况下使用 std::fprintf(stderr, ...) 输出调试信息；
// - 当在编译选项中定义 HALOG_BENCHMARK 时（如 CXXFLAGS="-DHALOG_BENCHMARK -O3"），
//   该宏为空实现，所有调试打印会在编译期被优化掉，从而避免影响 benchmark 吞吐。
#ifdef HALOG_BENCHMARK
#define HALOG_LOG(...) ((void)0)
#else
#define HALOG_LOG(...) std::fprintf(stderr, __VA_ARGS__)
#endif

namespace ROCKSDB_NAMESPACE {

class VLogManager {
 public:
  // Cold Log 段大小与数据块目标大小（常量公开以便测试/工具使用）
  static constexpr uint64_t kColdLogRotationSize = 64ull * 1024 * 1024;
  static constexpr size_t kColdLogDataBlockSize = 16 * 1024;
  static constexpr uint32_t kColdLogFooterMagic = 0x48414C47U;  // "HALG"
  static constexpr size_t kColdLogFooterSize = 20;
  static constexpr uint32_t kColdLogIndexMagic = 0x48414958U;  // "HAIX"
  // 异步封口队列上限（最多 4 个待落盘段，约 256MB），用于限制脏页堆积
  static constexpr size_t kMaxPendingColdSeals = 4;

  // 在 dir 目录下管理 halog_hot_*.vlog 与 halog_cold_*.vlog。
  // use_direct_reads: 已封口（不可变）的 .vlog 文件使用 O_DIRECT 读取，
  // 活跃（仍可写）文件保持 buffered 读并设置 POSIX_FADV_RANDOM。
  // cold_rotation_size: Cold 段轮换阈值，默认 64MB，主要供测试降低阈值。
  explicit VLogManager(Env* env, const std::string& dir,
                       CompressionType cold_compression = kNoCompression,
                       bool use_direct_reads = false,
                       uint64_t cold_rotation_size = kColdLogRotationSize);
  ~VLogManager();

  VLogManager(const VLogManager&) = delete;
  VLogManager& operator=(const VLogManager&) = delete;

  // 扫描已有 vLog 文件并创建新的当前 Hot/Cold 段，构造后调用一次
  Status Open();

  // 将 value 追加到 is_hot 对应的 vLog，返回指向该段的指针（并发安全）
  Status Append(const Slice& value, bool is_hot, HaLogPointer* out_ptr);

  // 根据 ptr 从对应 vLog 的 offset 处读取 ptr.size 字节到 result
  Status Read(const HaLogPointer& ptr, std::string* result);

  // 将当前 Cold Log 活跃块落盘并 Flush/Sync 当前 Cold writer，
  // 供 Compaction 在提交 MANIFEST 前确保持久性。
  Status FlushColdLog();

  // 统计 Hot vLog 中仍被引用的数据字节数（用于 GC 判定）
  uint64_t GetHotLiveBytes() const {
    return hot_vlog_live_bytes_.load(std::memory_order_relaxed);
  }

  // 追加成功后更新引用统计
  void OnAppend(uint32_t size, bool is_hot);

  // 当某段 Hot vLog 数据在 Flush/Compaction 中被 Inline 到 SST 后调用
  void OnInlined(uint32_t size);

  // 轮换 Hot Log，创建新的 Hot Log 文件，返回新的文件编号。
  // wal_log_number: 轮换时当前 WAL 编号，用于 WAL-aware 安全删除。
  uint64_t RotateHotLog(uint64_t wal_log_number = 0);

  // 获取当前正在写入的 Hot/Cold 文件编号
  uint64_t GetCurrentHotFileNumber() const {
    return current_hot_file_number_;
  }
  uint64_t GetCurrentColdFileNumber() const {
    std::shared_lock<std::shared_mutex> lock(cold_active_mutex_);
    return current_cold_file_number_;
  }

  // 标记 Hot Log 文件待删除，并记录该文件轮换时的 WAL 编号
  Status MarkLogForDeletion(uint64_t file_number, uint64_t wal_log_number);

  // 延迟删除机制：仅当 live_bytes == 0 且 wal_log_number <
  // min_log_number_to_keep 时物理删除文件；DeleteFile 在锁外执行。
  Status PurgeObsoleteHotLogs(uint64_t min_log_number_to_keep);

  // 在 Hot pointer 被 Flush/Compaction 成功内联时，释放对底层文件的物理引用
  void OnHotValueInlined(uint32_t file_id, uint32_t size);

  bool use_direct_reads() const { return use_direct_reads_; }

  // Put 阶段与 Flush/Compaction 代价模型共享的动态热阈值缓存（无锁原子）。
  // 写入路径使用 heat > GetCachedTauUp() 判定热 Key，与 Flush/Compaction 的
  // heat > tau_up 口径保持一致。缓存值下限为 kMinCachedTauUp。
  static constexpr double kMinCachedTauUp = 2.0;
  void UpdateCachedTauUp(double tau_up) {
    if (!(tau_up >= kMinCachedTauUp)) {
      tau_up = kMinCachedTauUp;
    }
    if (tau_up > 65535.0) {
      tau_up = 65535.0;
    }
    cached_tau_up_.store(tau_up, std::memory_order_relaxed);
  }
  double GetCachedTauUp() const {
    return cached_tau_up_.load(std::memory_order_relaxed);
  }

 private:
  struct ColdBlockMeta {
    uint64_t logical_start = 0;
    uint64_t physical_offset = 0;
    uint32_t compressed_size = 0;
    uint32_t uncompressed_size = 0;
    uint8_t compression = 0;  // CompressionType
  };

  struct ColdSegment {
    // reader 使用 shared_ptr 托管：替换为 O_DIRECT reader 时，正在 pread() 的
    // 读线程仍持有旧 reader 的 shared_ptr，旧 fd 不会被提前关闭。
    mutable std::mutex reader_mutex;
    std::shared_ptr<RandomAccessFile> reader;
    // 活跃段会在每次 16KB 块落盘时追加 blocks，读线程与写线程通过读写锁共享
    mutable std::shared_mutex blocks_mutex;
    std::vector<ColdBlockMeta> blocks;
  };

  // 独立于业务锁的 Cold 段封口任务：后台线程在无 cold_mutex_ 状态下执行
  // Flush -> Sync -> Close -> (可选) O_DIRECT 重开并替换段 reader。
  struct ColdSealTask {
    uint64_t file_number = 0;
    std::string path;
    std::shared_ptr<ColdSegment> segment;
    std::unique_ptr<WritableFile> writer;
    bool reopen_direct = false;

    ColdSealTask() = default;
    ColdSealTask(ColdSealTask&&) noexcept = default;
    ColdSealTask& operator=(ColdSealTask&&) noexcept = default;
    ColdSealTask(const ColdSealTask&) = delete;
    ColdSealTask& operator=(const ColdSealTask&) = delete;
  };

  struct PendingHotLogDeletion {
    uint64_t file_number = 0;
    uint64_t wal_log_number = 0;
  };

  std::string GetHotLogFileName(uint64_t file_number) const;
  std::string GetColdLogFileName(uint64_t file_number) const;

  Status AppendHot(const Slice& value, HaLogPointer* out_ptr);
  Status AppendCold(const Slice& value, HaLogPointer* out_ptr);
  Status ReadHot(const HaLogPointer& ptr, std::string* result);
  Status ReadCold(const HaLogPointer& ptr, std::string* result);

  // 以下 Cold 辅助函数调用时需持有 cold_mutex_
  Status FlushActiveColdBlockLocked();
  // 同步关闭当前 Cold 段：写入索引/Footer 后将封口任务排入后台队列并
  // 停止/等待/join 封口线程（调用方不得持有 cold_mutex_）。
  Status FinalizeCurrentColdSegmentLocked(bool reopen_direct = false);
  Status WriteColdIndexAndFooterLocked();
  Status CreateNewColdSegmentLocked(uint64_t file_number);
  // 仅完成活跃块落盘与 Index/Footer 写入，将 writer/segment 打包进 task，
  // 并立即切换/打开下一代活跃段；Flush/Sync/Close/O_DIRECT 重开由后台线程执行。
  Status RotateColdLogLocked(std::unique_ptr<ColdSealTask>* out_task);

  // reader 懒打开（分别需持有 hot_readers_mutex_ / cold_readers_mutex_ 独占锁）
  Status OpenColdReaderIfNeeded(uint64_t file_number);
  Status OpenHotReaderIfNeeded(uint64_t file_number);

  // Cold 段查找/reader 句柄访问辅助
  bool FindColdBlockInSegment(const ColdSegment& segment,
                              uint64_t logical_offset, uint32_t size,
                              ColdBlockMeta* out) const;
  std::shared_ptr<RandomAccessFile> GetColdSegmentReader(
      const ColdSegment& segment) const;
  void ReplaceColdSegmentReader(const std::shared_ptr<ColdSegment>& segment,
                                std::shared_ptr<RandomAccessFile> reader);

  // 后台封口线程与有界队列
  void ColdSealLoop();
  void ExecuteColdSealTask(ColdSealTask task);
  Status EnqueueColdSealTask(ColdSealTask&& task);
  void StopAndJoinColdSealThread();
  void WaitForPendingColdSeals();
  Status GetColdSealError() const;
  void RecordColdSealError(const Status& s);

  // 活跃文件：buffered 打开并设置 POSIX_FADV_RANDOM
  Status OpenBufferedReader(const std::string& path,
                            std::unique_ptr<RandomAccessFile>* reader) const;
  // 已封口文件：use_direct_reads_ 时尝试 O_DIRECT 打开，失败记录警告并
  // 降级为 buffered + POSIX_FADV_RANDOM；否则直接 buffered + fadvise。
  Status OpenSealedReader(const std::string& path,
                          std::unique_ptr<RandomAccessFile>* reader) const;
  // 精确读取 [offset, offset+len)。direct reader 时自动按 4096 对齐
  // offset/len 与缓冲区（<=16KB 使用栈上 alignas(4096) buffer，否则堆分配），
  // 并校验 EOF 短读 / 返回实际字节数。
  Status ReadExact(const RandomAccessFile& reader, uint64_t offset, size_t len,
                   std::string* result) const;
  bool CompressColdBlock(const Slice& raw, CompressionType type,
                         std::string* out, CompressionType* used_type) const;
  Status DecompressColdBlock(CompressionType type, const std::string& data,
                             std::string* out) const;
  Status ReadColdBlockFromSegment(
      const std::shared_ptr<RandomAccessFile>& reader,
      const ColdBlockMeta& block, uint64_t internal_offset, uint32_t size,
      std::string* result) const;

  Env* const env_;
  const std::string dir_;
  CompressionType cold_compression_ = kNoCompression;
  const bool use_direct_reads_ = false;
  const uint64_t cold_rotation_size_ = kColdLogRotationSize;
  // Put 路由阈值缓存：默认 7.0，配合写入路径严格大于判断 (heat > tau_up)
  // 等价于历史 hot_threshold=8 (heat >= 8)。
  std::atomic<double> cached_tau_up_{7.0};

  // --- Hot Log ---
  uint64_t current_hot_file_number_ = 1;
  mutable std::recursive_mutex hot_mutex_;
  std::map<uint64_t, std::unique_ptr<WritableFile>> hot_writers_;
  WritableFile* hot_writer_ = nullptr;
  uint64_t hot_offset_ = 0;
  mutable std::shared_mutex hot_readers_mutex_;
  std::map<uint64_t, std::shared_ptr<RandomAccessFile>> hot_readers_;

  // --- Cold Log ---
  // current_cold_file_number_ / cold_logical_offset_ / active_block_buf_ /
  // cold_active_block_start_ 由 cold_active_mutex_ 保护，ReadCold 只短暂持读锁
  // 检查/读取活跃块，不接触 cold_mutex_ 或封口 I/O。
  uint64_t current_cold_file_number_ = 1;
  mutable std::shared_mutex cold_active_mutex_;
  std::mutex cold_mutex_;
  mutable std::shared_mutex cold_readers_mutex_;
  // 包含当前活跃段与所有历史冷段（历史段首次读取时懒加载）；
  // 段在排队/封口期间始终保留在表中，仅替换其 reader 句柄。
  std::map<uint64_t, std::shared_ptr<ColdSegment>> cold_readers_;
  std::unique_ptr<WritableFile> current_cold_writer_;
  std::shared_ptr<ColdSegment> current_cold_segment_;
  uint64_t cold_logical_offset_ = 0;
  uint64_t cold_active_block_start_ = 0;
  uint64_t cold_physical_offset_ = 0;
  std::string active_block_buf_;
  bool current_cold_finalized_ = false;

  // 单后台封口线程与有界待封口队列
  std::deque<ColdSealTask> cold_seal_queue_;
  mutable std::mutex cold_seal_mutex_;
  std::condition_variable cold_seal_cv_;
  std::condition_variable cold_seal_idle_cv_;
  size_t cold_seal_pending_count_ = 0;
  bool cold_seal_stop_ = false;
  std::thread cold_seal_thread_;
  mutable std::mutex cold_seal_error_mutex_;
  Status cold_seal_error_status_;
  std::atomic<bool> cold_seal_has_error_{false};

  // --- Hot Log 引用统计 / 延迟回收 ---
  std::atomic<uint64_t> hot_vlog_live_bytes_{0};
  std::vector<PendingHotLogDeletion> pending_delete_hot_logs_;
  std::mutex ref_mutex_;
  std::unordered_map<uint32_t, uint64_t> hot_live_bytes_per_file_;
};

}  // namespace ROCKSDB_NAMESPACE
