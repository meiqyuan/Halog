//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog vLog 管理器实现。

#include "db/ha_log_manager.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>

#include "rocksdb/env.h"
#include "rocksdb/ha_log_types.h"
#include "rocksdb/slice.h"
#include "rocksdb/status.h"
#include "util/coding.h"
#include "util/compression.h"

namespace ROCKSDB_NAMESPACE {

namespace {

// 仅当 ROCKSDB_HALOG_DEBUG=1 时打印 VLogAppend/VLogRead，避免 benchmark 时百万次 fprintf 拖慢吞吐。
inline bool HaLogDebugEnabled() {
  static bool enabled = (std::getenv("ROCKSDB_HALOG_DEBUG") != nullptr);
  return enabled;
}

bool ParseVLogFileNumber(const std::string& fname, const std::string& prefix,
                         uint64_t* number) {
  const std::string suffix = ".vlog";
  if (fname.size() <= prefix.size() + suffix.size()) {
    return false;
  }
  if (fname.compare(0, prefix.size(), prefix) != 0) {
    return false;
  }
  if (fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) != 0) {
    return false;
  }
  const size_t begin = prefix.size();
  const size_t end = fname.size() - suffix.size();
  if (begin >= end) {
    return false;
  }
  uint64_t value = 0;
  for (size_t i = begin; i < end; ++i) {
    const char c = fname[i];
    if (c < '0' || c > '9') {
      return false;
    }
    if (value > (std::numeric_limits<uint64_t>::max() - (c - '0')) / 10) {
      return false;
    }
    value = value * 10 + static_cast<uint64_t>(c - '0');
  }
  *number = value;
  return true;
}

bool IsSupportedColdCompression(CompressionType type) {
  return type == kSnappyCompression || type == kLZ4Compression ||
         type == kLZ4HCCompression;
}

constexpr uint64_t kHaLogDirectIoAlignment = 4096;
constexpr size_t kHaLogMaxStackDirectBufferSize = 16 * 1024;

void WarnDirectIoFallback(const std::string& path, const Status& s) {
  std::fprintf(
      stderr,
      "[HaLog][VLogManager] WARN: O_DIRECT open failed for %s: %s; "
      "falling back to buffered reads with POSIX_FADV_RANDOM\n",
      path.c_str(), s.ToString().c_str());
}

}  // namespace

VLogManager::VLogManager(Env* env, const std::string& dir,
                         CompressionType cold_compression,
                         bool use_direct_reads, uint64_t cold_rotation_size)
    : env_(env),
      dir_(dir),
      cold_compression_(cold_compression),
      use_direct_reads_(use_direct_reads),
      cold_rotation_size_(cold_rotation_size == 0 ? kColdLogRotationSize
                                                   : cold_rotation_size) {
  // 单个轻量后台封口线程：负责 Cold 段 Flush/Sync/Close/O_DIRECT 重开，
  // 避免 64MB Sync 阻塞写线程或读线程。
  cold_seal_thread_ = std::thread([this]() { ColdSealLoop(); });
}

VLogManager::~VLogManager() {
  // 同步封口当前 Cold 段，并等待队列中全部已提交的 ColdSealTask 完成，
  // 最后停止并 join 后台线程；Finalize 内部不在持有 cold_mutex_ 时等待。
  Status s = FinalizeCurrentColdSegmentLocked(/*reopen_direct=*/false);
  if (!s.ok()) {
    std::fprintf(stderr,
                 "[HaLog][VLogManager] finalize cold segment on close failed: "
                 "%s\n",
                 s.ToString().c_str());
  }
  if (current_cold_writer_) {
    current_cold_writer_->Close().PermitUncheckedError();
    current_cold_writer_.reset();
  }
  {
    std::lock_guard<std::recursive_mutex> lock(hot_mutex_);
    for (auto& kv : hot_writers_) {
      if (kv.second) {
        kv.second->Close().PermitUncheckedError();
      }
    }
  }
}

Status VLogManager::Open() {
  Status s = env_->CreateDirIfMissing(dir_);
  if (!s.ok()) {
    return s;
  }

  // 扫描已有 vLog 文件，当前编号从 max_found + 1 开始，避免重启后复用编号。
  uint64_t max_hot_number = 0;
  uint64_t max_cold_number = 0;
  std::vector<std::string> children;
  s = env_->GetChildren(dir_, &children);
  if (!s.ok()) {
    return s;
  }
  for (const auto& fname : children) {
    uint64_t number = 0;
    if (ParseVLogFileNumber(fname, "halog_hot_", &number)) {
      max_hot_number = std::max(max_hot_number, number);
    } else if (ParseVLogFileNumber(fname, "halog_cold_", &number)) {
      max_cold_number = std::max(max_cold_number, number);
    }
  }
  current_hot_file_number_ = max_hot_number + 1;
  {
    std::unique_lock<std::shared_mutex> active_lock(cold_active_mutex_);
    current_cold_file_number_ = max_cold_number + 1;
  }

  EnvOptions opts;

  // 创建新的当前 Hot 文件
  const std::string initial_hot_path =
      GetHotLogFileName(current_hot_file_number_);
  std::unique_ptr<WritableFile> hot_writer;
  std::unique_ptr<RandomAccessFile> hot_reader;
  s = env_->NewWritableFile(initial_hot_path, &hot_writer, opts);
  if (!s.ok()) {
    return s;
  }
  // 当前活跃 Hot 文件保持 buffered 读，并设置 POSIX_FADV_RANDOM
  s = OpenBufferedReader(initial_hot_path, &hot_reader);
  if (!s.ok()) {
    hot_writer->Close().PermitUncheckedError();
    return s;
  }
  hot_writers_[current_hot_file_number_] = std::move(hot_writer);
  hot_writer_ = hot_writers_[current_hot_file_number_].get();
  {
    std::unique_lock<std::shared_mutex> rl(hot_readers_mutex_);
    hot_readers_[current_hot_file_number_] =
        std::shared_ptr<RandomAccessFile>(std::move(hot_reader));
  }
  hot_offset_ = 0;

  // 创建新的当前 Cold 段
  {
    std::lock_guard<std::mutex> cold_lock(cold_mutex_);
    current_cold_writer_.reset();
    current_cold_segment_.reset();
    cold_physical_offset_ = 0;
    current_cold_finalized_ = false;
    {
      std::unique_lock<std::shared_mutex> active_lock(cold_active_mutex_);
      cold_logical_offset_ = 0;
      cold_active_block_start_ = 0;
      active_block_buf_.clear();
    }
    s = CreateNewColdSegmentLocked(current_cold_file_number_);
    if (!s.ok()) {
      return s;
    }
  }
  return Status::OK();
}

Status VLogManager::Append(const Slice& value, bool is_hot,
                           HaLogPointer* out_ptr) {
  if (out_ptr == nullptr) {
    return Status::InvalidArgument("VLogManager: out_ptr is nullptr");
  }
  if (value.size() > std::numeric_limits<uint32_t>::max()) {
    return Status::InvalidArgument("VLogManager: value size overflows uint32_t");
  }
  if (is_hot) {
    return AppendHot(value, out_ptr);
  }
  return AppendCold(value, out_ptr);
}

Status VLogManager::AppendHot(const Slice& value, HaLogPointer* out_ptr) {
  std::lock_guard<std::recursive_mutex> lock(hot_mutex_);
  if (hot_writer_ == nullptr) {
    return Status::IOError("VLogManager: hot writer not open");
  }
  const uint32_t size = static_cast<uint32_t>(value.size());
  Status s = hot_writer_->Append(value);
  if (!s.ok()) {
    return s;
  }
  const uint32_t file_id = static_cast<uint32_t>(current_hot_file_number_);
  out_ptr->flags = kHaLogFlagHot;
  out_ptr->file_id = file_id;
  out_ptr->offset = hot_offset_;
  out_ptr->size = size;
  hot_offset_ += value.size();

  OnAppend(size, true);
  {
    std::lock_guard<std::mutex> ref_lock(ref_mutex_);
    hot_live_bytes_per_file_[file_id] += size;
  }
  if (HaLogDebugEnabled()) {
    HALOG_LOG(
        "[HaLog][VLogAppend] is_hot=1 file_id=%u offset=%llu size=%u\n",
        static_cast<unsigned>(file_id),
        static_cast<unsigned long long>(out_ptr->offset),
        static_cast<unsigned>(size));
  }
  return Status::OK();
}

Status VLogManager::AppendCold(const Slice& value, HaLogPointer* out_ptr) {
  Status seal_err = GetColdSealError();
  if (!seal_err.ok()) {
    return seal_err;
  }

  std::unique_ptr<ColdSealTask> seal_task;
  std::unique_lock<std::mutex> lock(cold_mutex_);
  seal_err = GetColdSealError();
  if (!seal_err.ok()) {
    return seal_err;
  }
  if (!current_cold_writer_ || !current_cold_segment_) {
    return Status::IOError("VLogManager: cold writer not open");
  }
  const size_t size = value.size();

  // 段轮换（仅当当前段已有数据时轮换，避免超大单条记录死循环）
  uint64_t logical_offset = 0;
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    logical_offset = cold_logical_offset_;
  }
  if (logical_offset > 0 &&
      logical_offset + size > cold_rotation_size_) {
    Status s = RotateColdLogLocked(&seal_task);
    if (!s.ok()) {
      return s;
    }
  }

  // 当前活跃块将超过目标大小时先落盘
  size_t active_size = 0;
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    active_size = active_block_buf_.size();
  }
  if (active_size > 0 && active_size + size > kColdLogDataBlockSize) {
    Status s = FlushActiveColdBlockLocked();
    if (!s.ok()) {
      return s;
    }
  }

  HaLogPointer ptr;
  const size_t old_buf_size = active_size;
  uint64_t old_active_start = 0;
  {
    std::unique_lock<std::shared_mutex> active_wlock(cold_active_mutex_);
    if (active_block_buf_.empty()) {
      cold_active_block_start_ = cold_logical_offset_;
    }
    old_active_start = cold_active_block_start_;
    ptr.flags = 0;  // 1=Hot，0=Cold
    ptr.file_id = static_cast<uint32_t>(current_cold_file_number_);
    ptr.offset = cold_logical_offset_;
    ptr.size = static_cast<uint32_t>(size);
    active_block_buf_.append(value.data(), value.size());
    cold_logical_offset_ += size;
  }

  bool need_flush = false;
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    need_flush = active_block_buf_.size() >= kColdLogDataBlockSize;
  }
  if (need_flush) {
    Status s = FlushActiveColdBlockLocked();
    if (!s.ok()) {
      std::unique_lock<std::shared_mutex> active_wlock(cold_active_mutex_);
      active_block_buf_.resize(old_buf_size);
      if (old_buf_size == 0) {
        cold_active_block_start_ = old_active_start;
      }
      cold_logical_offset_ -= size;
      return s;
    }
  }

  if (HaLogDebugEnabled()) {
    HALOG_LOG(
        "[HaLog][VLogAppend] is_hot=0 file_id=%u offset=%llu size=%u\n",
        static_cast<unsigned>(ptr.file_id),
        static_cast<unsigned long long>(ptr.offset),
        static_cast<unsigned>(ptr.size));
  }
  *out_ptr = ptr;

  // 写线程不在 cold_mutex_ 内等待封口队列背压；ReadCold 也不依赖 cold_mutex_。
  lock.unlock();
  if (seal_task) {
    Status enqueue_s = EnqueueColdSealTask(std::move(*seal_task));
    if (!enqueue_s.ok()) {
      return enqueue_s;
    }
  }
  return Status::OK();
}

Status VLogManager::Read(const HaLogPointer& ptr, std::string* result) {
  if (result == nullptr) {
    return Status::InvalidArgument("VLogManager: result is nullptr");
  }
  if (ptr.size == 0) {
    result->clear();
    return Status::OK();
  }
  if (HaLogDebugEnabled()) {
    HALOG_LOG(
        "[HaLog][VLogRead] is_hot=%d file_id=%u offset=%llu size=%u\n",
        ptr.is_hot() ? 1 : 0, static_cast<unsigned>(ptr.file_id),
        static_cast<unsigned long long>(ptr.offset),
        static_cast<unsigned>(ptr.size));
  }
  if (ptr.is_hot()) {
    return ReadHot(ptr, result);
  }
  return ReadCold(ptr, result);
}

Status VLogManager::ReadHot(const HaLogPointer& ptr, std::string* result) {
  std::shared_ptr<RandomAccessFile> reader;
  {
    std::shared_lock<std::shared_mutex> rlock(hot_readers_mutex_);
    auto it = hot_readers_.find(ptr.file_id);
    if (it != hot_readers_.end()) {
      reader = it->second;
    }
  }
  if (!reader) {
    std::unique_lock<std::shared_mutex> wlock(hot_readers_mutex_);
    auto it = hot_readers_.find(ptr.file_id);
    if (it == hot_readers_.end()) {
      Status s = OpenHotReaderIfNeeded(ptr.file_id);
      if (!s.ok()) {
        return s;
      }
      it = hot_readers_.find(ptr.file_id);
    }
    reader = (it != hot_readers_.end()) ? it->second : nullptr;
  }
  if (!reader) {
    return Status::IOError("VLogManager: hot reader not open or file_id invalid");
  }
  Status s = ReadExact(*reader, ptr.offset, ptr.size, result);
  if (!s.ok()) {
    return s;
  }
  return Status::OK();
}

Status VLogManager::ReadCold(const HaLogPointer& ptr, std::string* result) {
  std::shared_ptr<ColdSegment> segment;
  {
    std::shared_lock<std::shared_mutex> rlock(cold_readers_mutex_);
    auto it = cold_readers_.find(ptr.file_id);
    if (it != cold_readers_.end()) {
      segment = it->second;
    }
  }
  if (!segment) {
    std::unique_lock<std::shared_mutex> wlock(cold_readers_mutex_);
    auto it = cold_readers_.find(ptr.file_id);
    if (it == cold_readers_.end()) {
      Status s = OpenColdReaderIfNeeded(ptr.file_id);
      if (!s.ok()) {
        return s;
      }
      it = cold_readers_.find(ptr.file_id);
    }
    if (it != cold_readers_.end()) {
      segment = it->second;
    }
  }
  if (!segment) {
    return Status::IOError(
        "VLogManager: cold reader not open or file_id invalid");
  }

  // 活跃块内存读取：仅短暂持有 cold_active_mutex_ 读锁，不接触 cold_mutex_，
  // 也不会被后台 Flush/Sync/O_DIRECT 重开阻塞。
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    if (ptr.file_id == current_cold_file_number_) {
      const uint64_t active_size = active_block_buf_.size();
      const uint64_t active_start =
          cold_logical_offset_ >= active_size
              ? cold_logical_offset_ - active_size
              : 0;
      if (ptr.offset >= active_start) {
        const uint64_t rel = ptr.offset - active_start;
        if (rel > active_size ||
            static_cast<uint64_t>(ptr.size) > active_size - rel) {
          return Status::Corruption(
              "VLogManager: cold pointer out of active block range");
        }
        result->assign(active_block_buf_.data() + rel, ptr.size);
        return Status::OK();
      }
    }
  }

  // 已落盘块（活跃段旧块或已封口历史段）：只在查表时短暂持有段内
  // blocks_mutex / reader_mutex，pread 过程不持有 cold_mutex_ 或 cold_readers_mutex_。
  ColdBlockMeta block;
  if (!FindColdBlockInSegment(*segment, ptr.offset, ptr.size, &block)) {
    return Status::Corruption(
        "VLogManager: cold pointer not found in segment blocks");
  }
  std::shared_ptr<RandomAccessFile> reader = GetColdSegmentReader(*segment);
  if (!reader) {
    return Status::Corruption(
        "VLogManager: cold reader not open or file_id invalid");
  }
  return ReadColdBlockFromSegment(reader, block, ptr.offset - block.logical_start,
                                  ptr.size, result);
}

Status VLogManager::ReadColdBlockFromSegment(
    const std::shared_ptr<RandomAccessFile>& reader,
    const ColdBlockMeta& block, uint64_t internal_offset, uint32_t size,
    std::string* result) const {
  if (!reader || block.compressed_size == 0) {
    return Status::Corruption("VLogManager: invalid cold block metadata");
  }
  if (internal_offset > block.uncompressed_size ||
      static_cast<uint64_t>(size) >
          static_cast<uint64_t>(block.uncompressed_size) - internal_offset) {
    return Status::Corruption("VLogManager: cold record out of block bounds");
  }

  const CompressionType type = static_cast<CompressionType>(block.compression);
  if (type == kNoCompression) {
    // 无压缩块：物理布局与逻辑布局一致，按目标记录精确偏移/长度点读，
    // 避免整块 16KB 读取放大。
    if (block.compressed_size != block.uncompressed_size) {
      return Status::Corruption(
          "VLogManager: uncompressed cold block size mismatch");
    }
    const uint64_t physical_off =
        block.physical_offset + internal_offset;
    if (physical_off < block.physical_offset ||
        static_cast<uint64_t>(size) >
            static_cast<uint64_t>(block.compressed_size) - internal_offset) {
      return Status::Corruption("VLogManager: cold record physical bounds");
    }
    return ReadExact(*reader, physical_off, size, result);
  }

  // 压缩块：必须读取整块后解压再切片，保持原有整块解压语义。
  std::string raw;
  Status s = ReadExact(*reader, block.physical_offset, block.compressed_size,
                       &raw);
  if (!s.ok()) {
    return s;
  }
  std::string uncompressed;
  s = DecompressColdBlock(type, raw, &uncompressed);
  if (!s.ok()) {
    return s;
  }
  if (uncompressed.size() != block.uncompressed_size) {
    return Status::Corruption("VLogManager: cold block size mismatch");
  }
  result->assign(uncompressed.data() + internal_offset, size);
  return Status::OK();
}

Status VLogManager::FlushColdLog() {
  Status s;
  {
    std::lock_guard<std::mutex> lock(cold_mutex_);
    if (!current_cold_writer_ || current_cold_finalized_) {
      s = Status::OK();
    } else {
      s = FlushActiveColdBlockLocked();
      if (s.ok()) {
        s = current_cold_writer_->Flush();
        if (s.IsNotSupported()) {
          s = Status::OK();
        }
      }
      if (s.ok()) {
        s = current_cold_writer_->Sync();
        if (s.IsNotSupported()) {
          s = Status::OK();
        }
      }
    }
  }
  if (!s.ok()) {
    return s;
  }
  // 显式同步落盘也等待此前轮换排队的异步封口任务完成，保证 Compaction
  // 提交 MANIFEST 前引用到的 Cold 指针均已在旧段持久化。
  WaitForPendingColdSeals();
  return GetColdSealError();
}

Status VLogManager::FlushActiveColdBlockLocked() {
  std::string uncompressed_buf;
  uint64_t logical_start = 0;
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    if (active_block_buf_.empty()) {
      return Status::OK();
    }
    uncompressed_buf = active_block_buf_;
    logical_start = cold_active_block_start_;
  }
  if (!current_cold_writer_ || !current_cold_segment_) {
    return Status::IOError("VLogManager: cold writer not open");
  }

  const size_t uncompressed_size = uncompressed_buf.size();
  std::string stored;
  CompressionType used_type = kNoCompression;
  if (cold_compression_ != kNoCompression &&
      IsSupportedColdCompression(cold_compression_) &&
      CompressionTypeSupported(cold_compression_)) {
    std::string compressed;
    if (CompressColdBlock(Slice(uncompressed_buf), cold_compression_,
                          &compressed, &used_type)) {
      if (compressed.size() < uncompressed_size) {
        stored = std::move(compressed);
      } else {
        used_type = kNoCompression;
      }
    } else {
      used_type = kNoCompression;
    }
  }
  if (used_type == kNoCompression) {
    stored = uncompressed_buf;
  }
  if (stored.size() > std::numeric_limits<uint32_t>::max() ||
      uncompressed_size > std::numeric_limits<uint32_t>::max()) {
    return Status::InvalidArgument("VLogManager: cold block too large");
  }

  ColdBlockMeta block;
  block.logical_start = logical_start;
  block.physical_offset = cold_physical_offset_;
  block.compressed_size = static_cast<uint32_t>(stored.size());
  block.uncompressed_size = static_cast<uint32_t>(uncompressed_size);
  block.compression = static_cast<uint8_t>(used_type);

  // Append 写入 OS page cache；不持有 cold_active_mutex_ 读/写锁阻塞读线程
  Status s = current_cold_writer_->Append(Slice(stored));
  if (!s.ok()) {
    return s;
  }
  cold_physical_offset_ += stored.size();
  {
    std::unique_lock<std::shared_mutex> block_lock(
        current_cold_segment_->blocks_mutex);
    current_cold_segment_->blocks.push_back(block);
  }
  // 先发布块元数据，再清空活跃缓存并推进 active_start，保证读线程切换
  // 路径时不会出现“内存中已无、块表中还没有”的窗口。
  {
    std::unique_lock<std::shared_mutex> active_wlock(cold_active_mutex_);
    active_block_buf_.clear();
    cold_active_block_start_ = cold_logical_offset_;
  }
  return Status::OK();
}

Status VLogManager::WriteColdIndexAndFooterLocked() {
  if (!current_cold_writer_ || !current_cold_segment_) {
    return Status::IOError("VLogManager: cold writer not open");
  }
  std::vector<ColdBlockMeta> blocks;
  {
    std::shared_lock<std::shared_mutex> block_lock(
        current_cold_segment_->blocks_mutex);
    blocks = current_cold_segment_->blocks;
  }
  std::string index;
  PutFixed32(&index, kColdLogIndexMagic);
  PutFixed32(&index, static_cast<uint32_t>(blocks.size()));
  for (const auto& block : blocks) {
    PutFixed64(&index, block.logical_start);
    PutFixed64(&index, block.physical_offset);
    PutFixed32(&index, block.compressed_size);
    PutFixed32(&index, block.uncompressed_size);
    index.push_back(static_cast<char>(block.compression));
  }

  const uint64_t index_offset = cold_physical_offset_;
  Status s = current_cold_writer_->Append(Slice(index));
  if (!s.ok()) {
    return s;
  }
  cold_physical_offset_ += index.size();

  std::string footer;
  PutFixed64(&footer, index_offset);
  PutFixed64(&footer, static_cast<uint64_t>(index.size()));
  PutFixed32(&footer, kColdLogFooterMagic);
  s = current_cold_writer_->Append(Slice(footer));
  if (!s.ok()) {
    return s;
  }
  cold_physical_offset_ += footer.size();
  return Status::OK();
}

Status VLogManager::FinalizeCurrentColdSegmentLocked(bool reopen_direct) {
  std::unique_ptr<ColdSealTask> task;
  Status status = Status::OK();
  {
    std::lock_guard<std::mutex> lock(cold_mutex_);
    if (current_cold_writer_ && current_cold_segment_ &&
        !current_cold_finalized_) {
      status = FlushActiveColdBlockLocked();
      if (status.ok()) {
        status = WriteColdIndexAndFooterLocked();
      }
      if (status.ok()) {
        uint64_t file_number = 0;
        {
          std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
          file_number = current_cold_file_number_;
        }
        task = std::make_unique<ColdSealTask>();
        task->file_number = file_number;
        task->path = GetColdLogFileName(file_number);
        task->segment = current_cold_segment_;
        task->writer = std::move(current_cold_writer_);
        task->reopen_direct = reopen_direct;
        current_cold_finalized_ = true;
      }
    } else if (!current_cold_writer_ || !current_cold_segment_) {
      current_cold_finalized_ = true;
    }
  }
  if (!status.ok()) {
    std::lock_guard<std::mutex> lock(cold_mutex_);
    if (current_cold_writer_) {
      current_cold_writer_->Close().PermitUncheckedError();
      current_cold_writer_.reset();
    }
    current_cold_finalized_ = true;
  }

  Status enqueue_status = Status::OK();
  if (task) {
    enqueue_status = EnqueueColdSealTask(std::move(*task));
  }
  // 置停机标志、唤醒并等待队列内所有封口任务完成，然后 join 后台线程。
  // 此处不持有 cold_mutex_，后台任务也无需请求 cold_mutex_。
  StopAndJoinColdSealThread();
  if (!enqueue_status.ok()) {
    return enqueue_status;
  }
  if (!status.ok()) {
    return status;
  }
  return GetColdSealError();
}

Status VLogManager::CreateNewColdSegmentLocked(uint64_t file_number) {
  const std::string path = GetColdLogFileName(file_number);
  EnvOptions opts;
  std::unique_ptr<WritableFile> writer;
  std::unique_ptr<RandomAccessFile> reader;
  Status s = env_->NewWritableFile(path, &writer, opts);
  if (!s.ok()) {
    return s;
  }
  s = OpenBufferedReader(path, &reader);
  if (!s.ok()) {
    writer->Close().PermitUncheckedError();
    return s;
  }
  auto segment = std::make_shared<ColdSegment>();
  segment->reader = std::shared_ptr<RandomAccessFile>(std::move(reader));
  {
    std::unique_lock<std::shared_mutex> rlock(cold_readers_mutex_);
    cold_readers_[file_number] = segment;
  }
  current_cold_writer_ = std::move(writer);
  current_cold_segment_ = segment;
  cold_physical_offset_ = 0;
  current_cold_finalized_ = false;
  {
    std::unique_lock<std::shared_mutex> active_wlock(cold_active_mutex_);
    current_cold_file_number_ = file_number;
    cold_logical_offset_ = 0;
    cold_active_block_start_ = 0;
    active_block_buf_.clear();
  }
  return Status::OK();
}

Status VLogManager::RotateColdLogLocked(
    std::unique_ptr<ColdSealTask>* out_task) {
  if (out_task == nullptr) {
    return Status::InvalidArgument("VLogManager: out_task is nullptr");
  }
  out_task->reset();
  if (!current_cold_writer_ || !current_cold_segment_) {
    return Status::IOError("VLogManager: cold writer not open");
  }

  // 1. 活跃块落盘 + 写入 BlockIndex/Footer（小数据量写页缓存，保证已封口段
  //    通过其既有 buffered reader 立即可见全部数据、元数据）。
  Status s = FlushActiveColdBlockLocked();
  if (!s.ok()) {
    return s;
  }
  s = WriteColdIndexAndFooterLocked();
  if (!s.ok()) {
    return s;
  }

  // 2. 打包待封口任务：writer 所有权移出，后续 Flush/Sync/Close/O_DIRECT 重开
  //    全部在 cold_mutex_ 之外由后台封口线程执行。
  uint64_t old_file_number = 0;
  {
    std::shared_lock<std::shared_mutex> active_rlock(cold_active_mutex_);
    old_file_number = current_cold_file_number_;
  }
  auto task = std::make_unique<ColdSealTask>();
  task->file_number = old_file_number;
  task->path = GetColdLogFileName(old_file_number);
  task->segment = current_cold_segment_;
  task->writer = std::move(current_cold_writer_);
  task->reopen_direct = true;
  current_cold_finalized_ = true;

  // 3. 立即切换并打开新的活跃 Cold 段（重置 active 状态），随后调用方
  //    释放 cold_mutex_ 并入队等待背压。
  const uint64_t new_file_number = old_file_number + 1;
  s = CreateNewColdSegmentLocked(new_file_number);
  if (!s.ok()) {
    // 新段创建失败：旧段 writer 仍在 task 中，关闭以避免 fd/句柄泄漏。
    if (task->writer) {
      task->writer->Close().PermitUncheckedError();
      task->writer.reset();
    }
    return s;
  }
  *out_task = std::move(task);
  return Status::OK();
}

bool VLogManager::FindColdBlockInSegment(const ColdSegment& segment,
                                         uint64_t logical_offset,
                                         uint32_t size,
                                         ColdBlockMeta* out) const {
  if (out == nullptr) {
    return false;
  }
  std::shared_lock<std::shared_mutex> block_lock(segment.blocks_mutex);
  const auto& blocks = segment.blocks;
  if (blocks.empty()) {
    return false;
  }
  auto it = std::upper_bound(
      blocks.begin(), blocks.end(), logical_offset,
      [](uint64_t offset, const ColdBlockMeta& block) {
        return offset < block.logical_start;
      });
  if (it == blocks.begin()) {
    return false;
  }
  --it;
  if (logical_offset < it->logical_start) {
    return false;
  }
  const uint64_t internal = logical_offset - it->logical_start;
  if (internal + size > it->uncompressed_size) {
    return false;
  }
  *out = *it;
  return true;
}

std::shared_ptr<RandomAccessFile> VLogManager::GetColdSegmentReader(
    const ColdSegment& segment) const {
  std::lock_guard<std::mutex> lock(segment.reader_mutex);
  return segment.reader;
}

void VLogManager::ReplaceColdSegmentReader(
    const std::shared_ptr<ColdSegment>& segment,
    std::shared_ptr<RandomAccessFile> reader) {
  if (!segment) {
    return;
  }
  std::shared_ptr<RandomAccessFile> old_reader;
  {
    std::lock_guard<std::mutex> lock(segment->reader_mutex);
    old_reader = std::move(segment->reader);
    segment->reader = std::move(reader);
  }
  // 旧 reader 若正被读线程通过 shared_ptr 持有，fd 会延迟到读完才关闭。
  old_reader.reset();
}

void VLogManager::ColdSealLoop() {
  while (true) {
    ColdSealTask task;
    bool has_task = false;
    {
      std::unique_lock<std::mutex> lock(cold_seal_mutex_);
      cold_seal_cv_.wait(lock, [this]() {
        return !cold_seal_queue_.empty() || cold_seal_stop_;
      });
      if (!cold_seal_queue_.empty()) {
        task = std::move(cold_seal_queue_.front());
        cold_seal_queue_.pop_front();
        has_task = true;
      } else if (cold_seal_stop_) {
        break;
      }
    }
    if (!has_task) {
      continue;
    }
    ExecuteColdSealTask(std::move(task));
    {
      std::lock_guard<std::mutex> lock(cold_seal_mutex_);
      if (cold_seal_pending_count_ > 0) {
        --cold_seal_pending_count_;
      }
      if (cold_seal_pending_count_ == 0) {
        cold_seal_idle_cv_.notify_all();
      }
      // 唤醒因有界队列满而背压等待的写线程
      cold_seal_cv_.notify_all();
    }
  }
}

void VLogManager::ExecuteColdSealTask(ColdSealTask task) {
  Status first_error = Status::OK();
  auto record_error = [&first_error](const Status& s) {
    if (first_error.ok() && !s.ok() && !s.IsNotSupported()) {
      first_error = s;
    }
  };

  if (task.writer) {
    record_error(task.writer->Flush());
    record_error(task.writer->Sync());
    record_error(task.writer->Close());
    task.writer.reset();
  }
  if (!first_error.ok()) {
    RecordColdSealError(first_error);
  }

  if (task.reopen_direct && use_direct_reads_ && first_error.ok()) {
    EnvOptions direct_opts;
    direct_opts.use_direct_reads = true;
    std::unique_ptr<RandomAccessFile> direct_reader;
    Status ds = env_->NewRandomAccessFile(task.path, &direct_reader,
                                          direct_opts);
    if (ds.ok()) {
      ReplaceColdSegmentReader(
          task.segment,
          std::shared_ptr<RandomAccessFile>(std::move(direct_reader)));
    } else {
      std::fprintf(
          stderr,
          "[HaLog][VLogManager] WARN: failed to reopen sealed cold log %s "
          "with O_DIRECT: %s; keeping existing buffered reader\n",
          task.path.c_str(), ds.ToString().c_str());
    }
  }
}

Status VLogManager::EnqueueColdSealTask(ColdSealTask&& task) {
  {
    std::unique_lock<std::mutex> lock(cold_seal_mutex_);
    cold_seal_cv_.wait(lock, [this]() {
      return cold_seal_stop_ ||
             cold_seal_pending_count_ < kMaxPendingColdSeals;
    });
    if (cold_seal_stop_) {
      lock.unlock();
      if (task.writer) {
        task.writer->Close().PermitUncheckedError();
        task.writer.reset();
      }
      return Status::ShutdownInProgress(
          "VLogManager: cold seal thread is stopped");
    }
    cold_seal_queue_.push_back(std::move(task));
    ++cold_seal_pending_count_;
  }
  cold_seal_cv_.notify_all();
  return Status::OK();
}

void VLogManager::StopAndJoinColdSealThread() {
  {
    std::lock_guard<std::mutex> lock(cold_seal_mutex_);
    cold_seal_stop_ = true;
  }
  cold_seal_cv_.notify_all();
  if (cold_seal_thread_.joinable()) {
    cold_seal_thread_.join();
  }
}

void VLogManager::WaitForPendingColdSeals() {
  std::unique_lock<std::mutex> lock(cold_seal_mutex_);
  cold_seal_idle_cv_.wait(lock, [this]() {
    return cold_seal_pending_count_ == 0;
  });
}

Status VLogManager::GetColdSealError() const {
  if (!cold_seal_has_error_.load(std::memory_order_acquire)) {
    return Status::OK();
  }
  std::lock_guard<std::mutex> lock(cold_seal_error_mutex_);
  return cold_seal_error_status_;
}

void VLogManager::RecordColdSealError(const Status& s) {
  if (s.ok()) {
    return;
  }
  std::lock_guard<std::mutex> lock(cold_seal_error_mutex_);
  if (cold_seal_error_status_.ok()) {
    cold_seal_error_status_ = s;
  }
  cold_seal_has_error_.store(true, std::memory_order_release);
}

Status VLogManager::OpenColdReaderIfNeeded(uint64_t file_number) {
  if (cold_readers_.find(file_number) != cold_readers_.end()) {
    return Status::OK();
  }
  const std::string path = GetColdLogFileName(file_number);
  std::unique_ptr<RandomAccessFile> reader;
  Status s = OpenSealedReader(path, &reader);
  if (!s.ok()) {
    return s;
  }
  uint64_t file_size = 0;
  s = env_->GetFileSize(path, &file_size);
  if (!s.ok()) {
    return s;
  }
  if (file_size < kColdLogFooterSize) {
    return Status::Corruption("VLogManager: cold log too small for footer");
  }

  // 读取 Footer（通过 ReadExact 兼容 O_DIRECT 对齐读取）
  std::string footer_buf;
  s = ReadExact(*reader, file_size - kColdLogFooterSize, kColdLogFooterSize,
                &footer_buf);
  if (!s.ok()) {
    return s;
  }
  if (footer_buf.size() != kColdLogFooterSize) {
    return Status::Corruption("VLogManager: short read on cold log footer");
  }
  Slice fs(footer_buf.data(), footer_buf.size());
  uint64_t index_offset = 0;
  uint64_t index_size = 0;
  uint32_t magic = 0;
  if (!GetFixed64(&fs, &index_offset) || !GetFixed64(&fs, &index_size) ||
      !GetFixed32(&fs, &magic)) {
    return Status::Corruption("VLogManager: failed to decode cold log footer");
  }
  if (magic != kColdLogFooterMagic) {
    return Status::Corruption("VLogManager: bad cold log footer magic");
  }
  const uint64_t data_end = file_size - kColdLogFooterSize;
  if (index_offset > data_end || index_size > data_end - index_offset) {
    return Status::Corruption("VLogManager: invalid cold log index bounds");
  }
  if (index_size > (1ull << 30)) {
    return Status::Corruption("VLogManager: cold log index too large");
  }

  // 读取索引块（通过 ReadExact 兼容 O_DIRECT 对齐读取）
  std::string index_buf;
  s = ReadExact(*reader, index_offset, static_cast<size_t>(index_size),
                &index_buf);
  if (!s.ok()) {
    return s;
  }
  if (index_buf.size() != index_size) {
    return Status::Corruption("VLogManager: short read on cold log index");
  }
  Slice is(index_buf.data(), index_buf.size());
  uint32_t index_magic = 0;
  uint32_t num_blocks = 0;
  if (!GetFixed32(&is, &index_magic) || !GetFixed32(&is, &num_blocks)) {
    return Status::Corruption("VLogManager: failed to read cold log index");
  }
  if (index_magic != kColdLogIndexMagic) {
    return Status::Corruption("VLogManager: bad cold log index magic");
  }
  auto segment = std::make_shared<ColdSegment>();
  segment->blocks.reserve(num_blocks);
  for (uint32_t i = 0; i < num_blocks; ++i) {
    ColdBlockMeta block;
    if (!GetFixed64(&is, &block.logical_start) ||
        !GetFixed64(&is, &block.physical_offset) ||
        !GetFixed32(&is, &block.compressed_size) ||
        !GetFixed32(&is, &block.uncompressed_size)) {
      return Status::Corruption("VLogManager: truncated cold log index entry");
    }
    if (is.empty()) {
      return Status::Corruption("VLogManager: missing compression in index");
    }
    block.compression = static_cast<uint8_t>(is[0]);
    is.remove_prefix(1);
    if (block.physical_offset > index_offset ||
        block.compressed_size > index_offset - block.physical_offset) {
      return Status::Corruption(
          "VLogManager: cold block physical range out of bounds");
    }
    if (!segment->blocks.empty()) {
      const ColdBlockMeta& prev = segment->blocks.back();
      if (block.logical_start <
          prev.logical_start + prev.uncompressed_size) {
        return Status::Corruption("VLogManager: cold blocks overlap");
      }
    }
    segment->blocks.push_back(block);
  }
  if (!is.empty()) {
    return Status::Corruption("VLogManager: trailing bytes in cold log index");
  }
  segment->reader = std::shared_ptr<RandomAccessFile>(std::move(reader));
  cold_readers_[file_number] = segment;
  return Status::OK();
}

Status VLogManager::OpenHotReaderIfNeeded(uint64_t file_number) {
  if (hot_readers_.find(file_number) != hot_readers_.end()) {
    return Status::OK();
  }
  const std::string path = GetHotLogFileName(file_number);
  std::unique_ptr<RandomAccessFile> reader;
  Status s = OpenSealedReader(path, &reader);
  if (!s.ok()) {
    return Status::NotFound(s.ToString());
  }
  hot_readers_[file_number] =
      std::shared_ptr<RandomAccessFile>(std::move(reader));
  return Status::OK();
}

std::string VLogManager::GetHotLogFileName(uint64_t file_number) const {
  std::ostringstream oss;
  oss << dir_ << "/halog_hot_" << std::setfill('0') << std::setw(5)
      << file_number << ".vlog";
  return oss.str();
}

std::string VLogManager::GetColdLogFileName(uint64_t file_number) const {
  std::ostringstream oss;
  oss << dir_ << "/halog_cold_" << std::setfill('0') << std::setw(5)
      << file_number << ".vlog";
  return oss.str();
}

uint64_t VLogManager::RotateHotLog(uint64_t wal_log_number) {
  std::lock_guard<std::recursive_mutex> lock(hot_mutex_);

  const uint64_t old_file_number = current_hot_file_number_;
  if (old_file_number > 0) {
    MarkLogForDeletion(old_file_number, wal_log_number);
  }

  current_hot_file_number_++;
  const std::string new_hot_path = GetHotLogFileName(current_hot_file_number_);
  EnvOptions opts;
  std::unique_ptr<WritableFile> new_writer;
  std::unique_ptr<RandomAccessFile> new_reader;
  Status s = env_->NewWritableFile(new_hot_path, &new_writer, opts);
  if (!s.ok()) {
    HALOG_LOG(
        "[HaLog][VLogManager] RotateHotLog failed to create writer: %s\n",
        s.ToString().c_str());
    current_hot_file_number_ = old_file_number;
    return old_file_number;
  }
  s = OpenBufferedReader(new_hot_path, &new_reader);
  if (!s.ok()) {
    HALOG_LOG(
        "[HaLog][VLogManager] RotateHotLog failed to create reader: %s\n",
        s.ToString().c_str());
    new_writer->Close().PermitUncheckedError();
    current_hot_file_number_ = old_file_number;
    return old_file_number;
  }

  hot_writers_[current_hot_file_number_] = std::move(new_writer);
  hot_writer_ = hot_writers_[current_hot_file_number_].get();
  {
    std::unique_lock<std::shared_mutex> rlock(hot_readers_mutex_);
    hot_readers_[current_hot_file_number_] =
        std::shared_ptr<RandomAccessFile>(std::move(new_reader));
  }
  hot_offset_ = 0;

  HALOG_LOG(
      "[HaLog][VLogManager] RotateHotLog: new file %s created, file_number=%llu\n",
      new_hot_path.c_str(),
      static_cast<unsigned long long>(current_hot_file_number_));
  return current_hot_file_number_;
}

Status VLogManager::MarkLogForDeletion(uint64_t file_number,
                                       uint64_t wal_log_number) {
  std::lock_guard<std::recursive_mutex> lock(hot_mutex_);

  auto writer_it = hot_writers_.find(file_number);
  if (writer_it != hot_writers_.end()) {
    WritableFile* old_writer = writer_it->second.get();
    Status flush_s = old_writer->Flush();
    if (!flush_s.ok() && !flush_s.IsNotSupported()) {
      HALOG_LOG("[HaLog][VLogManager] flush hot log %s failed: %s\n",
                GetHotLogFileName(file_number).c_str(),
                flush_s.ToString().c_str());
    }
    Status sync_s = old_writer->Sync();
    if (!sync_s.ok() && !sync_s.IsNotSupported()) {
      HALOG_LOG("[HaLog][VLogManager] sync hot log %s failed: %s\n",
                GetHotLogFileName(file_number).c_str(),
                sync_s.ToString().c_str());
    }
    old_writer->Close().PermitUncheckedError();
    hot_writers_.erase(writer_it);
    if (hot_writer_ == old_writer) {
      hot_writer_ = nullptr;
    }
  }

  if (use_direct_reads_) {
    // 已封口（已 fsync 并关闭 writer）的 Hot Log 重新以 O_DIRECT 打开；
    // 失败时 OpenSealedReader 内部会记录警告并降级 buffered + fadvise。
    const std::string hot_path = GetHotLogFileName(file_number);
    std::unique_ptr<RandomAccessFile> sealed_reader;
    Status rs = OpenSealedReader(hot_path, &sealed_reader);
    if (rs.ok()) {
      std::unique_lock<std::shared_mutex> rlock(hot_readers_mutex_);
      hot_readers_[file_number] =
          std::shared_ptr<RandomAccessFile>(std::move(sealed_reader));
    } else {
      std::fprintf(
          stderr,
          "[HaLog][VLogManager] WARN: failed to reopen sealed hot log %s: "
          "%s\n",
          hot_path.c_str(), rs.ToString().c_str());
    }
  }

  pending_delete_hot_logs_.push_back(
      PendingHotLogDeletion{file_number, wal_log_number});
  HALOG_LOG(
      "[HaLog][VLogManager] MarkLogForDeletion: enqueue hot log file %s "
      "(wal_log_number=%llu)\n",
      GetHotLogFileName(file_number).c_str(),
      static_cast<unsigned long long>(wal_log_number));
  return Status::OK();
}

Status VLogManager::PurgeObsoleteHotLogs(uint64_t min_log_number_to_keep) {
  std::vector<PendingHotLogDeletion> to_delete;
  {
    std::lock_guard<std::recursive_mutex> hot_lock(hot_mutex_);
    std::lock_guard<std::mutex> ref_lock(ref_mutex_);

    std::vector<PendingHotLogDeletion> remaining;
    remaining.reserve(pending_delete_hot_logs_.size());
    for (const auto& entry : pending_delete_hot_logs_) {
      // WAL-aware 条件：只有对应 WAL 已经不再需要保留时才允许回收
      if (entry.wal_log_number >= min_log_number_to_keep) {
        remaining.push_back(entry);
        continue;
      }
      auto live_it = hot_live_bytes_per_file_.find(
          static_cast<uint32_t>(entry.file_number));
      if (live_it != hot_live_bytes_per_file_.end() && live_it->second > 0) {
        HALOG_LOG(
            "[HaLog][VLogManager] PurgeObsoleteHotLogs: keep file %s, "
            "live_bytes=%llu > 0\n",
            GetHotLogFileName(entry.file_number).c_str(),
            static_cast<unsigned long long>(live_it->second));
        remaining.push_back(entry);
        continue;
      }
      hot_live_bytes_per_file_.erase(
          static_cast<uint32_t>(entry.file_number));
      to_delete.push_back(entry);
    }
    pending_delete_hot_logs_.swap(remaining);
  }

  // DeleteFile 在锁外执行
  Status overall_status = Status::OK();
  std::vector<PendingHotLogDeletion> failed;
  for (const auto& entry : to_delete) {
    const std::string file_path = GetHotLogFileName(entry.file_number);
    Status s = env_->DeleteFile(file_path);
    if (s.ok() || s.IsNotFound()) {
      {
        std::unique_lock<std::shared_mutex> rlock(hot_readers_mutex_);
        hot_readers_.erase(entry.file_number);
      }
      HALOG_LOG(
          "[HaLog][VLogManager] PurgeObsoleteHotLogs: safely deleted hot log "
          "file %s\n",
          file_path.c_str());
    } else {
      failed.push_back(entry);
      overall_status = s;
    }
  }
  if (!failed.empty()) {
    std::lock_guard<std::recursive_mutex> hot_lock(hot_mutex_);
    pending_delete_hot_logs_.insert(pending_delete_hot_logs_.end(),
                                    failed.begin(), failed.end());
  }
  return overall_status;
}

void VLogManager::OnAppend(uint32_t size, bool is_hot) {
  if (!is_hot || size == 0) {
    return;
  }
  hot_vlog_live_bytes_.fetch_add(size, std::memory_order_relaxed);
}

void VLogManager::OnInlined(uint32_t size) {
  if (size == 0) {
    return;
  }
  uint64_t old = hot_vlog_live_bytes_.load(std::memory_order_relaxed);
  while (true) {
    if (old < size) {
      if (hot_vlog_live_bytes_.compare_exchange_weak(
              old, 0, std::memory_order_relaxed, std::memory_order_relaxed)) {
        HALOG_LOG(
            "[HaLog][VLogManager] OnInlined underflow: old=%llu, "
            "size=%u, force reset to 0\n",
            static_cast<unsigned long long>(old),
            static_cast<unsigned>(size));
        return;
      }
      continue;
    }
    if (hot_vlog_live_bytes_.compare_exchange_weak(
            old, old - size, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      return;
    }
  }
}

void VLogManager::OnHotValueInlined(uint32_t file_id, uint32_t size) {
  if (size == 0) {
    return;
  }
  std::lock_guard<std::mutex> ref_lock(ref_mutex_);
  auto it = hot_live_bytes_per_file_.find(file_id);
  if (it != hot_live_bytes_per_file_.end()) {
    if (it->second >= size) {
      it->second -= size;
    } else {
      it->second = 0;
    }
    if (it->second == 0) {
      HALOG_LOG(
          "[HaLog][VLogManager] OnHotValueInlined: file_id=%u all bytes inlined, "
          "ready for purge\n",
          static_cast<unsigned>(file_id));
    }
  }
}

Status VLogManager::OpenBufferedReader(
    const std::string& path,
    std::unique_ptr<RandomAccessFile>* reader) const {
  if (reader == nullptr) {
    return Status::InvalidArgument("VLogManager: reader is nullptr");
  }
  EnvOptions opts;
  std::unique_ptr<RandomAccessFile> opened;
  Status s = env_->NewRandomAccessFile(path, &opened, opts);
  if (!s.ok()) {
    return s;
  }
  // 活跃文件与 buffered 降级读取统一禁用内核顺序预读放大
  opened->Hint(RandomAccessFile::RANDOM);
  *reader = std::move(opened);
  return Status::OK();
}

Status VLogManager::OpenSealedReader(
    const std::string& path,
    std::unique_ptr<RandomAccessFile>* reader) const {
  if (reader == nullptr) {
    return Status::InvalidArgument("VLogManager: reader is nullptr");
  }
  if (use_direct_reads_) {
    EnvOptions direct_opts;
    direct_opts.use_direct_reads = true;
    std::unique_ptr<RandomAccessFile> direct_reader;
    Status s = env_->NewRandomAccessFile(path, &direct_reader, direct_opts);
    if (s.ok()) {
      *reader = std::move(direct_reader);
      return Status::OK();
    }
    WarnDirectIoFallback(path, s);
  }
  return OpenBufferedReader(path, reader);
}

Status VLogManager::ReadExact(const RandomAccessFile& reader, uint64_t offset,
                              size_t len, std::string* result) const {
  if (result == nullptr) {
    return Status::InvalidArgument("VLogManager: result is nullptr");
  }
  if (len == 0) {
    result->clear();
    return Status::OK();
  }
  if (!reader.use_direct_io()) {
    result->resize(len);
    Slice read_slice;
    Status s = reader.Read(offset, len, &read_slice, &(*result)[0]);
    if (!s.ok()) {
      return s;
    }
    if (read_slice.size() != len) {
      return Status::Corruption("VLogManager: short read from vlog file");
    }
    if (read_slice.data() != result->data()) {
      result->assign(read_slice.data(), read_slice.size());
    }
    return Status::OK();
  }

  // Direct I/O：offset/len/缓冲区都必须满足对齐要求。
  size_t align = static_cast<size_t>(kHaLogDirectIoAlignment);
  const size_t required_align = reader.GetRequiredBufferAlignment();
  if (required_align > align) {
    align = required_align;
  }
  if (align == 0 || (align & (align - 1)) != 0) {
    align = static_cast<size_t>(kHaLogDirectIoAlignment);
  }
  if (len > std::numeric_limits<uint64_t>::max() - offset) {
    return Status::InvalidArgument("VLogManager: read range overflow");
  }
  const uint64_t align_mask = static_cast<uint64_t>(align - 1);
  const uint64_t aligned_off = offset & ~align_mask;
  const uint64_t end = offset + len;
  if (end > std::numeric_limits<uint64_t>::max() - align_mask) {
    return Status::InvalidArgument("VLogManager: aligned read overflow");
  }
  const uint64_t aligned_end = (end + align_mask) & ~align_mask;
  const uint64_t aligned_len_u64 = aligned_end - aligned_off;
  if (aligned_len_u64 > std::numeric_limits<size_t>::max()) {
    return Status::InvalidArgument("VLogManager: aligned read too large");
  }
  const size_t aligned_len = static_cast<size_t>(aligned_len_u64);

  alignas(4096) char stack_buf[kHaLogMaxStackDirectBufferSize];
  char* buf = stack_buf;
  std::vector<char> heap_buf;
  if (aligned_len > sizeof(stack_buf) || align > 4096) {
    heap_buf.resize(aligned_len + align);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(heap_buf.data());
    const uintptr_t aligned_raw =
        (raw + align - 1) & ~static_cast<uintptr_t>(align - 1);
    buf = reinterpret_cast<char*>(aligned_raw);
  }

  // 循环处理短读；Direct I/O 下不足一个对齐块的短读只应出现在文件末尾。
  // PosixRandomAccessFile::Read 内部已对 EINTR 进行重试。
  size_t bytes_read = 0;
  while (bytes_read < aligned_len) {
    Slice read_slice;
    const size_t remaining = aligned_len - bytes_read;
    Status s = reader.Read(aligned_off + bytes_read, remaining, &read_slice,
                           buf + bytes_read);
    if (!s.ok()) {
      return s;
    }
    if (read_slice.size() == 0) {
      break;
    }
    if (read_slice.size() > remaining) {
      return Status::Corruption(
          "VLogManager: direct read returned more bytes than requested");
    }
    if (read_slice.data() != buf + bytes_read) {
      std::memmove(buf + bytes_read, read_slice.data(), read_slice.size());
    }
    bytes_read += read_slice.size();
    if ((bytes_read % align) != 0) {
      // 非对齐尾读发生在 EOF，继续读不会得到更多数据
      break;
    }
  }

  const size_t head = static_cast<size_t>(offset - aligned_off);
  if (len > std::numeric_limits<size_t>::max() - head) {
    return Status::InvalidArgument("VLogManager: read head overflow");
  }
  const size_t required = head + len;
  if (bytes_read < required) {
    return Status::Corruption(
        "VLogManager: short read (EOF) from O_DIRECT vlog file");
  }
  result->assign(buf + head, len);
  return Status::OK();
}

bool VLogManager::CompressColdBlock(const Slice& raw, CompressionType type,
                                    std::string* out,
                                    CompressionType* used_type) const {
  if (type == kNoCompression || !IsSupportedColdCompression(type)) {
    return false;
  }
  CompressionOptions opts;
  CompressionContext context(type, opts);
  CompressionInfo info(opts, context, CompressionDict::GetEmptyDict(), type);
  std::string compressed;
  if (!OLD_CompressData(raw, info, 1 /*compress_format_version*/, &compressed)) {
    return false;
  }
  *out = std::move(compressed);
  *used_type = type;
  return true;
}

Status VLogManager::DecompressColdBlock(CompressionType type,
                                        const std::string& data,
                                        std::string* out) const {
  if (type == kNoCompression) {
    *out = data;
    return Status::OK();
  }
  if (!IsSupportedColdCompression(type) ||
      !CompressionTypeSupported(type)) {
    return Status::Corruption("VLogManager: unsupported cold block compression");
  }
  UncompressionContext context(type);
  UncompressionInfo info(context, UncompressionDict::GetEmptyDict(), type);
  size_t uncompressed_size = 0;
  const char* error_message = nullptr;
  CacheAllocationPtr output = OLD_UncompressData(
      info, data.data(), data.size(), &uncompressed_size,
      1 /*compress_format_version*/, nullptr /*allocator*/, &error_message);
  if (!output) {
    return Status::Corruption(
        error_message != nullptr ? error_message
                                 : "VLogManager: cold block decompression failed");
  }
  out->assign(output.get(), uncompressed_size);
  return Status::OK();
}

}  // namespace ROCKSDB_NAMESPACE
