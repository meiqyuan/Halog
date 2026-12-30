//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog 单元/集成测试：HaLogPointer、Cold Log 块压缩与索引、Flush 二次重判、
// DB 重启恢复、Iterator 解引用、WAL-aware Hot Log 安全删除等。

#include "db/ha_log_manager.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "db/ha_log_cost_model.h"
#include "db/ha_log_predictor.h"
#include "rocksdb/compression_type.h"
#include "rocksdb/db.h"
#include "rocksdb/env.h"
#include "rocksdb/ha_log_types.h"
#include "rocksdb/iterator.h"
#include "rocksdb/options.h"
#include "rocksdb/slice.h"
#include "rocksdb/status.h"
#include "test_util/testharness.h"
#include "util/coding.h"

namespace ROCKSDB_NAMESPACE {

class HaLogTest : public testing::Test {
 public:
  HaLogTest() : env_(Env::Default()) {}

  std::string NewPath(const std::string& name) {
    return test::TmpDir(env_) + "/ha_log_v2_test_" + name;
  }

  void CleanDir(const std::string& path) {
    std::vector<std::string> children;
    Status s = env_->GetChildren(path, &children);
    if (s.ok()) {
      for (const auto& child : children) {
        if (child == "." || child == "..") {
          continue;
        }
        env_->DeleteFile(path + "/" + child).PermitUncheckedError();
      }
    }
  }

  std::string NewCleanDir(const std::string& name) {
    const std::string path = NewPath(name);
    CleanDir(path);
    env_->CreateDirIfMissing(path).PermitUncheckedError();
    return path;
  }

  std::string NewCleanDbPath(const std::string& name) {
    const std::string path = NewPath(name);
    Options opts;
    DestroyDB(path, opts).PermitUncheckedError();
    CleanDir(path);
    return path;
  }

  bool FileContains(Env* env, const std::string& path,
                    const std::string& needle) {
    uint64_t file_size = 0;
    if (!env->GetFileSize(path, &file_size).ok() || file_size == 0) {
      return false;
    }
    std::unique_ptr<RandomAccessFile> rf;
    if (!env->NewRandomAccessFile(path, &rf, EnvOptions()).ok()) {
      return false;
    }
    std::string buf(static_cast<size_t>(file_size), '\0');
    Slice got;
    if (!rf->Read(0, static_cast<size_t>(file_size), &got, &buf[0]).ok()) {
      return false;
    }
    std::string contents(got.data(), got.size());
    return contents.find(needle) != std::string::npos;
  }

  std::set<std::string> ListSstFiles(Env* env, const std::string& dir) {
    std::set<std::string> result;
    std::vector<std::string> children;
    if (!env->GetChildren(dir, &children).ok()) {
      return result;
    }
    for (const auto& fname : children) {
      if (fname.size() >= 4 &&
          fname.compare(fname.size() - 4, 4, ".sst") == 0) {
        result.insert(fname);
      }
    }
    return result;
  }

  bool SstContains(Env* env, const std::string& dir,
                   const std::string& needle) {
    for (const auto& fname : ListSstFiles(env, dir)) {
      if (FileContains(env, dir + "/" + fname, needle)) {
        return true;
      }
    }
    return false;
  }

  bool NewSstFilesContain(Env* env, const std::string& dir,
                          const std::set<std::string>& before,
                          const std::string& needle) {
    for (const auto& fname : ListSstFiles(env, dir)) {
      if (before.count(fname) != 0) {
        continue;
      }
      if (FileContains(env, dir + "/" + fname, needle)) {
        return true;
      }
    }
    return false;
  }

  Status CompactLevel0To(DB* db, int output_level) {
    ColumnFamilyMetaData meta;
    db->GetColumnFamilyMetaData(&meta);
    if (meta.levels.empty()) {
      return Status::NotFound("no levels");
    }
    std::vector<std::string> files;
    for (const auto& file : meta.levels[0].files) {
      files.push_back(file.db_path + "/" + file.name);
    }
    if (files.empty()) {
      return Status::NotFound("no L0 files");
    }
    return db->CompactFiles(CompactionOptions(), files, output_level);
  }

  Env* env_;
};

TEST_F(HaLogTest, PointerEncodeDecode) {
  ASSERT_EQ(kHaLogPointerEncodedSize, 18u);

  HaLogPointer ptr;
  ptr.flags = kHaLogFlagHot | kHaLogFlagCompressed;
  ptr.file_id = 7;
  ptr.offset = 1024;
  ptr.size = 100;
  ASSERT_TRUE(ptr.is_hot());
  ASSERT_TRUE(ptr.is_compressed());

  std::string encoded = ptr.Encode();
  ASSERT_EQ(encoded.size(), kHaLogPointerEncodedSize);
  ASSERT_EQ(static_cast<unsigned char>(encoded[0]), kHaLogPointerPrefix);
  ASSERT_EQ(static_cast<unsigned char>(encoded[1]),
            kHaLogFlagHot | kHaLogFlagCompressed);

  HaLogPointer decoded;
  Slice input(encoded);
  ASSERT_OK(HaLogPointer::Decode(&input, &decoded));
  ASSERT_EQ(decoded.flags, ptr.flags);
  ASSERT_EQ(decoded.file_id, ptr.file_id);
  ASSERT_EQ(decoded.offset, ptr.offset);
  ASSERT_EQ(decoded.size, ptr.size);
  ASSERT_TRUE(decoded.is_hot());
  ASSERT_TRUE(decoded.is_compressed());
  ASSERT_TRUE(input.empty());

  // Decode(const Slice&, ...) 严格长度匹配
  HaLogPointer strict_decoded;
  ASSERT_OK(HaLogPointer::Decode(Slice(encoded), &strict_decoded));
  ASSERT_EQ(strict_decoded.file_id, ptr.file_id);
  std::string too_long = encoded + "x";
  ASSERT_FALSE(HaLogPointer::IsPointer(Slice(too_long)));
  ASSERT_FALSE(HaLogPointer::Decode(Slice(too_long), &strict_decoded).ok());
  std::string too_short = encoded.substr(0, encoded.size() - 1);
  ASSERT_FALSE(HaLogPointer::IsPointer(Slice(too_short)));
  ASSERT_FALSE(HaLogPointer::Decode(Slice(too_short), &strict_decoded).ok());

  ASSERT_TRUE(HaLogPointer::IsPointer(Slice(encoded)));
  ASSERT_FALSE(HaLogPointer::IsPointer(Slice("plain_value")));

  // Cold 指针 flags = 0
  HaLogPointer cold;
  cold.file_id = 3;
  cold.offset = 5;
  cold.size = 6;
  std::string cold_encoded = cold.Encode();
  ASSERT_FALSE(cold.is_hot());
  ASSERT_FALSE(cold.is_compressed());
  HaLogPointer cold_decoded;
  ASSERT_OK(HaLogPointer::Decode(Slice(cold_encoded), &cold_decoded));
  ASSERT_FALSE(cold_decoded.is_hot());
  ASSERT_EQ(cold_decoded.file_id, 3u);
}

TEST_F(HaLogTest, VLogAppendAndReadBack) {
  const std::string dir = NewCleanDir("vlog_append_read");
  VLogManager manager(env_, dir);
  ASSERT_OK(manager.Open());

  const std::string value = "hello_vlog_value_12345";
  HaLogPointer ptr;
  ASSERT_OK(manager.Append(Slice(value), true /* is_hot */, &ptr));
  ASSERT_TRUE(ptr.is_hot());
  ASSERT_FALSE(ptr.is_compressed());
  ASSERT_EQ(ptr.file_id, 1u);
  ASSERT_EQ(ptr.size, value.size());

  std::string result;
  ASSERT_OK(manager.Read(ptr, &result));
  ASSERT_EQ(result, value);
}

TEST_F(HaLogTest, VLogHotAndCold) {
  const std::string dir = NewCleanDir("vlog_hot_cold");
  VLogManager manager(env_, dir);
  ASSERT_OK(manager.Open());

  const std::string hot_val = "hot_data";
  const std::string cold_val = "cold_data";
  HaLogPointer hot_ptr, cold_ptr;
  ASSERT_OK(manager.Append(Slice(hot_val), true /* is_hot */, &hot_ptr));
  ASSERT_OK(manager.Append(Slice(cold_val), false /* is_hot */, &cold_ptr));

  ASSERT_TRUE(hot_ptr.is_hot());
  ASSERT_FALSE(cold_ptr.is_hot());
  ASSERT_EQ(hot_ptr.file_id, 1u);
  ASSERT_EQ(cold_ptr.file_id, 1u);

  std::string read_hot, read_cold;
  ASSERT_OK(manager.Read(hot_ptr, &read_hot));
  ASSERT_OK(manager.Read(cold_ptr, &read_cold));
  ASSERT_EQ(read_hot, hot_val);
  ASSERT_EQ(read_cold, cold_val);
}

TEST_F(HaLogTest, ColdLogBlockCompressionAndSegmentIndex) {
  const CompressionType types[] = {kNoCompression, kLZ4Compression,
                                   kSnappyCompression};
  for (CompressionType type : types) {
    const std::string dir =
        NewCleanDir("cold_blocks_" + std::to_string(static_cast<int>(type)));
    std::vector<std::pair<HaLogPointer, std::string>> records;
    {
      VLogManager manager(env_, dir, type);
      ASSERT_OK(manager.Open());
      ASSERT_EQ(manager.GetCurrentColdFileNumber(), 1u);

      const std::string pattern = "cold_block_compressible_data_0123456789_";
      for (int i = 0; i < 12; ++i) {
        std::string value = pattern + std::to_string(i);
        value.resize(8192, static_cast<char>('A' + (i % 26)));
        HaLogPointer ptr;
        ASSERT_OK(manager.Append(Slice(value), false /* is_hot */, &ptr));
        ASSERT_FALSE(ptr.is_hot());
        ASSERT_EQ(ptr.file_id, 1u);
        records.emplace_back(ptr, value);
      }

      // 当前活跃块（未落盘）读取
      const std::string tiny = "tiny_active_block_value";
      HaLogPointer tiny_ptr;
      ASSERT_OK(manager.Append(Slice(tiny), false /* is_hot */, &tiny_ptr));
      records.emplace_back(tiny_ptr, tiny);

      for (const auto& rec : records) {
        std::string out;
        ASSERT_OK(manager.Read(rec.first, &out));
        ASSERT_EQ(out, rec.second);
      }
    }

    // manager 析构后应在段尾写入未压缩索引块与 Footer
    const std::string path = dir + "/halog_cold_00001.vlog";
    uint64_t file_size = 0;
    ASSERT_OK(env_->GetFileSize(path, &file_size));
    ASSERT_GE(file_size, VLogManager::kColdLogFooterSize);

    std::unique_ptr<RandomAccessFile> rf;
    ASSERT_OK(env_->NewRandomAccessFile(path, &rf, EnvOptions()));
    std::string footer_buf(VLogManager::kColdLogFooterSize, '\0');
    Slice footer_slice;
    ASSERT_OK(rf->Read(file_size - VLogManager::kColdLogFooterSize,
                       VLogManager::kColdLogFooterSize, &footer_slice,
                       &footer_buf[0]));
    ASSERT_EQ(footer_slice.size(), VLogManager::kColdLogFooterSize);
    Slice fs(footer_slice.data(), footer_slice.size());
    uint64_t index_offset = 0;
    uint64_t index_size = 0;
    uint32_t footer_magic = 0;
    ASSERT_TRUE(GetFixed64(&fs, &index_offset));
    ASSERT_TRUE(GetFixed64(&fs, &index_size));
    ASSERT_TRUE(GetFixed32(&fs, &footer_magic));
    ASSERT_EQ(footer_magic, VLogManager::kColdLogFooterMagic);
    ASSERT_LE(index_offset + index_size,
              file_size - VLogManager::kColdLogFooterSize);

    std::string index_buf(static_cast<size_t>(index_size), '\0');
    Slice index_slice;
    ASSERT_OK(rf->Read(index_offset, static_cast<size_t>(index_size),
                       &index_slice, &index_buf[0]));
    ASSERT_EQ(index_slice.size(), index_size);
    Slice is(index_slice.data(), index_slice.size());
    uint32_t index_magic = 0;
    uint32_t num_blocks = 0;
    ASSERT_TRUE(GetFixed32(&is, &index_magic));
    ASSERT_EQ(index_magic, VLogManager::kColdLogIndexMagic);
    ASSERT_TRUE(GetFixed32(&is, &num_blocks));
    ASSERT_GT(num_blocks, 0u);

    // 重新打开：应扫描到 max_cold=1，当前段从 2 开始；旧指针可从段尾索引懒加载读取
    {
      VLogManager manager2(env_, dir, type);
      ASSERT_OK(manager2.Open());
      ASSERT_EQ(manager2.GetCurrentColdFileNumber(), 2u);
      for (const auto& rec : records) {
        std::string out;
        ASSERT_OK(manager2.Read(rec.first, &out));
        ASSERT_EQ(out, rec.second);
      }

      const std::string new_value = "new cold segment value";
      HaLogPointer new_ptr;
      ASSERT_OK(manager2.Append(Slice(new_value), false /* is_hot */, &new_ptr));
      ASSERT_EQ(new_ptr.file_id, 2u);
      std::string out;
      ASSERT_OK(manager2.Read(new_ptr, &out));
      ASSERT_EQ(out, new_value);
    }
  }
}

TEST_F(HaLogTest, HotLogWalAwarePurge) {
  const std::string dir = NewCleanDir("hot_wal_purge");
  VLogManager manager(env_, dir);
  ASSERT_OK(manager.Open());
  ASSERT_EQ(manager.GetCurrentHotFileNumber(), 1u);

  const std::string value = "hot_value_for_wal_purge";
  HaLogPointer ptr;
  ASSERT_OK(manager.Append(Slice(value), true /* is_hot */, &ptr));
  ASSERT_TRUE(ptr.is_hot());
  ASSERT_EQ(ptr.file_id, 1u);
  ASSERT_GE(manager.GetHotLiveBytes(), static_cast<uint64_t>(value.size()));

  const std::string hot_file1 = dir + "/halog_hot_00001.vlog";
  ASSERT_TRUE(env_->FileExists(hot_file1).ok());

  // 轮换时记录 WAL 编号 10
  const uint64_t new_hot_number = manager.RotateHotLog(10 /*wal_log_number*/);
  ASSERT_EQ(new_hot_number, 2u);

  // live_bytes > 0：不删除
  ASSERT_OK(manager.PurgeObsoleteHotLogs(100));
  ASSERT_TRUE(env_->FileExists(hot_file1).ok());

  // 扣减 live_bytes 到 0，但 WAL 编号 10 尚未低于 min(5)：仍不删除
  manager.OnInlined(ptr.size);
  manager.OnHotValueInlined(ptr.file_id, ptr.size);
  ASSERT_EQ(manager.GetHotLiveBytes(), 0u);
  ASSERT_OK(manager.PurgeObsoleteHotLogs(5));
  ASSERT_TRUE(env_->FileExists(hot_file1).ok());

  // min_log_number_to_keep = 11 > 10，且 live_bytes == 0：允许删除
  ASSERT_OK(manager.PurgeObsoleteHotLogs(11));
  ASSERT_TRUE(env_->FileExists(hot_file1).IsNotFound());
  std::string deleted_out;
  ASSERT_FALSE(manager.Read(ptr, &deleted_out).ok());

  // 新 Hot 写入应落到文件 2 且可读
  const std::string value2 = "hot_value_in_file_2";
  HaLogPointer ptr2;
  ASSERT_OK(manager.Append(Slice(value2), true /* is_hot */, &ptr2));
  ASSERT_EQ(ptr2.file_id, 2u);
  ASSERT_TRUE(ptr2.is_hot());
  std::string out;
  ASSERT_OK(manager.Read(ptr2, &out));
  ASSERT_EQ(out, value2);
}

TEST_F(HaLogTest, DBPutGetThroughVLog) {
  const std::string db_path = NewCleanDbPath("put_get_vlog");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const std::string key = "halog_key";
  const std::string value = "halog_value_1234567890";

  // 首次 Put 时预测器为冷，写入 Cold Log；WAL/MemTable/SST 中只存指针。
  ASSERT_OK(db->Put(WriteOptions(), key, value));

  FlushOptions flush_options;
  flush_options.wait = true;
  ASSERT_OK(db->Flush(flush_options));

  std::string got;
  ASSERT_OK(db->Get(ReadOptions(), key, &got));
  ASSERT_EQ(got, value);
}

TEST_F(HaLogTest, CompactionPromotesHotKeysToInline) {
  const std::string db_path = NewCleanDbPath("compaction_stage4");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;
  DestroyDB(db_path, options).PermitUncheckedError();

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const int kNumKeys = 10;
  std::vector<std::string> keys;
  std::vector<std::string> values;
  keys.reserve(kNumKeys);
  values.reserve(kNumKeys);

  for (int i = 0; i < kNumKeys; ++i) {
    keys.emplace_back("key_" + std::to_string(i));
    values.emplace_back("value_for_key_" + std::to_string(i) +
                        "_xxxxxxxxxxxxxxxxxxxx");
  }

  for (int i = 0; i < kNumKeys; ++i) {
    ASSERT_OK(db->Put(WriteOptions(), keys[i], values[i]));
  }

  FlushOptions flush_options;
  flush_options.wait = true;
  ASSERT_OK(db->Flush(flush_options));

  // 读热前 3 个 Key（GetImpl 中纯读计数）
  const int kNumHotKeys = 3;
  const int kHeatRounds = 100;
  for (int r = 0; r < kHeatRounds; ++r) {
    for (int i = 0; i < kNumHotKeys; ++i) {
      std::string got;
      ASSERT_OK(db->Get(ReadOptions(), keys[i], &got));
      ASSERT_EQ(got, values[i]);
    }
  }

  for (int i = 0; i < kNumKeys; ++i) {
    ASSERT_OK(db->Put(WriteOptions(), keys[i], values[i]));
  }
  ASSERT_OK(db->Flush(flush_options));

  CompactRangeOptions cro;
  cro.change_level = true;
  cro.target_level = 1;
  ASSERT_OK(db->CompactRange(cro, nullptr, nullptr));

  for (int i = 0; i < kNumKeys; ++i) {
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), keys[i], &got));
    ASSERT_EQ(got, values[i]);
  }
}

TEST_F(HaLogTest, DBReopenRecoveryNoLossOrMix) {
  const std::string db_path = NewCleanDbPath("reopen_recovery");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;

  const int kNumKeys = 10;
  std::vector<std::string> keys;
  std::vector<std::string> values;
  for (int i = 0; i < kNumKeys; ++i) {
    keys.emplace_back("reopen_key_" + std::to_string(i));
    values.emplace_back("reopen_value_" + std::to_string(i) +
                        "_payload_0123456789");
  }

  {
    DB* db_raw = nullptr;
    ASSERT_OK(DB::Open(options, db_path, &db_raw));
    std::unique_ptr<DB> db(db_raw);
    for (int i = 0; i < kNumKeys; ++i) {
      ASSERT_OK(db->Put(WriteOptions(), keys[i], values[i]));
    }
    // 读热 key_0 后再写一次 -> Hot 指针；其余在 Flush 后保留为 Cold 指针
    for (int r = 0; r < 12; ++r) {
      std::string got;
      ASSERT_OK(db->Get(ReadOptions(), keys[0], &got));
      ASSERT_EQ(got, values[0]);
    }
    ASSERT_OK(db->Put(WriteOptions(), keys[0], values[0]));
    FlushOptions flush_options;
    flush_options.wait = true;
    ASSERT_OK(db->Flush(flush_options));
  }
  ASSERT_TRUE(env_->FileExists(db_path + "/halog_cold_00001.vlog").ok());

  // 第一次 Reopen：新写入应进入编号 2 的新段
  {
    DB* db_raw = nullptr;
    ASSERT_OK(DB::Open(options, db_path, &db_raw));
    std::unique_ptr<DB> db(db_raw);
    for (int i = 0; i < kNumKeys; ++i) {
      std::string got;
      ASSERT_OK(db->Get(ReadOptions(), keys[i], &got));
      ASSERT_EQ(got, values[i]);
    }
    ASSERT_OK(
        db->Put(WriteOptions(), "reopen_key_new_1", "new_value_1_payload"));
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), "reopen_key_new_1", &got));
    ASSERT_EQ(got, "new_value_1_payload");
  }
  ASSERT_TRUE(env_->FileExists(db_path + "/halog_cold_00002.vlog").ok());

  // 第二次 Reopen：旧段（1、2）数据均不丢不串
  {
    DB* db_raw = nullptr;
    ASSERT_OK(DB::Open(options, db_path, &db_raw));
    std::unique_ptr<DB> db(db_raw);
    for (int i = 0; i < kNumKeys; ++i) {
      std::string got;
      ASSERT_OK(db->Get(ReadOptions(), keys[i], &got));
      ASSERT_EQ(got, values[i]);
    }
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), "reopen_key_new_1", &got));
    ASSERT_EQ(got, "new_value_1_payload");
  }
}

TEST_F(HaLogTest, DBIteratorRangeScanDereferences) {
  const std::string db_path = NewCleanDbPath("iterator_scan");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const int kNumKeys = 20;
  for (int i = 0; i < kNumKeys; ++i) {
    char key_buf[16];
    snprintf(key_buf, sizeof(key_buf), "scan_key_%03d", i);
    const std::string key(key_buf);
    const std::string value = "scan_value_" + std::to_string(i) +
                              "_abcdefghijklmnopqrstuvwxyz";
    ASSERT_OK(db->Put(WriteOptions(), key, value));
  }
  FlushOptions flush_options;
  flush_options.wait = true;
  ASSERT_OK(db->Flush(flush_options));

  std::unique_ptr<Iterator> iter(db->NewIterator(ReadOptions()));

  // 正向扫描
  int count = 0;
  for (iter->SeekToFirst(); iter->Valid(); iter->Next(), ++count) {
    const int i = count;
    const std::string expected_key = [&]() {
      char key_buf[16];
      snprintf(key_buf, sizeof(key_buf), "scan_key_%03d", i);
      return std::string(key_buf);
    }();
    const std::string expected_value =
        "scan_value_" + std::to_string(i) +
        "_abcdefghijklmnopqrstuvwxyz";
    ASSERT_EQ(iter->key().ToString(), expected_key);
    ASSERT_EQ(iter->value().ToString(), expected_value);
  }
  ASSERT_EQ(count, kNumKeys);
  ASSERT_OK(iter->status());

  // 反向扫描
  count = 0;
  for (iter->SeekToLast(); iter->Valid(); iter->Prev(), ++count) {
    const int i = kNumKeys - 1 - count;
    const std::string expected_value =
        "scan_value_" + std::to_string(i) +
        "_abcdefghijklmnopqrstuvwxyz";
    ASSERT_EQ(iter->value().ToString(), expected_value);
  }
  ASSERT_EQ(count, kNumKeys);
  ASSERT_OK(iter->status());

  // Seek / SeekForPrev
  iter->Seek("scan_key_010");
  ASSERT_TRUE(iter->Valid());
  ASSERT_EQ(iter->value().ToString(),
            "scan_value_10_abcdefghijklmnopqrstuvwxyz");
  iter->SeekForPrev("scan_key_010");
  ASSERT_TRUE(iter->Valid());
  ASSERT_EQ(iter->value().ToString(),
            "scan_value_10_abcdefghijklmnopqrstuvwxyz");
}

TEST_F(HaLogTest, FlushSecondRejudge) {
  const std::string db_path = NewCleanDbPath("flush_rejudge");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const std::string hot_key = "rejudge_hot_key";
  const std::string hot_value =
      "REJUDGE_HOT_INLINE_VALUE_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const std::string cold_key = "rejudge_cold_key";
  const std::string cold_value =
      "REJUDGE_COLD_POINTER_VALUE_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ";

  // 写入时两者均为冷数据（Put 不再更新预测器）
  ASSERT_OK(db->Put(WriteOptions(), hot_key, hot_value));
  ASSERT_OK(db->Put(WriteOptions(), cold_key, cold_value));

  // 内存期反复读取 hot_key，使其变热
  for (int i = 0; i < 12; ++i) {
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), hot_key, &got));
    ASSERT_EQ(got, hot_value);
  }

  FlushOptions flush_options;
  flush_options.wait = true;
  ASSERT_OK(db->Flush(flush_options));

  // 二次重判：hot_key 内联进 L0 SST（SST 中可见真实 Value），cold_key 仍为指针
  ASSERT_TRUE(SstContains(env_, db_path, hot_value));
  ASSERT_FALSE(SstContains(env_, db_path, cold_value));

  std::string got;
  ASSERT_OK(db->Get(ReadOptions(), cold_key, &got));
  ASSERT_EQ(got, cold_value);
}

TEST_F(HaLogTest, CrashRecoveryVLogOffset) {
  const std::string db_path = NewCleanDbPath("stage5_recovery");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;
  DestroyDB(db_path, options).PermitUncheckedError();

  const int kNumKeys = 1000;
  std::vector<std::string> keys;
  std::vector<std::string> values;
  keys.reserve(kNumKeys + 1);
  values.reserve(kNumKeys + 1);
  for (int i = 0; i <= kNumKeys; ++i) {
    keys.emplace_back("k" + std::to_string(i));
    values.emplace_back("v" + std::to_string(i) + "_data_xxxxxxxx");
  }

  {
    DB* db_raw = nullptr;
    ASSERT_OK(DB::Open(options, db_path, &db_raw));
    std::unique_ptr<DB> db(db_raw);
    for (int i = 0; i < kNumKeys; ++i) {
      ASSERT_OK(db->Put(WriteOptions(), keys[i], values[i]));
    }
    uint64_t cold_size_before = 0;
    env_->GetFileSize(db_path + "/halog_cold_00001.vlog", &cold_size_before)
        .PermitUncheckedError();
    ASSERT_GT(cold_size_before, 0u);
  }

  // 重启后旧文件保留，新写入进入新编号文件
  {
    DB* db_raw = nullptr;
    ASSERT_OK(DB::Open(options, db_path, &db_raw));
    std::unique_ptr<DB> db(db_raw);

    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), keys[500], &got));
    ASSERT_EQ(got, values[500]);

    ASSERT_OK(db->Put(WriteOptions(), keys[kNumKeys], values[kNumKeys]));
    ASSERT_OK(db->Get(ReadOptions(), keys[kNumKeys], &got));
    ASSERT_EQ(got, values[kNumKeys]);

    ASSERT_OK(db->Get(ReadOptions(), keys[0], &got));
    ASSERT_EQ(got, values[0]);
  }
  ASSERT_TRUE(env_->FileExists(db_path + "/halog_cold_00001.vlog").ok());
  ASSERT_TRUE(env_->FileExists(db_path + "/halog_cold_00002.vlog").ok());
}

TEST_F(HaLogTest, VLogOpenFailureBlocksDB) {
  const std::string db_path_fail = NewPath("open_fail");
  env_->DeleteFile(db_path_fail).PermitUncheckedError();
  Options options;
  options.create_if_missing = true;
  // 使 db_path_fail 成为普通文件，VLogManager::Open 中 CreateDirIfMissing 会失败。
  {
    std::unique_ptr<WritableFile> f;
    ASSERT_OK(env_->NewWritableFile(db_path_fail, &f, EnvOptions()));
    ASSERT_OK(f->Close());
  }
  DB* db_raw = nullptr;
  Status s = DB::Open(options, db_path_fail, &db_raw);
  ASSERT_FALSE(s.ok());
  ASSERT_TRUE(db_raw == nullptr);
  env_->DeleteFile(db_path_fail).PermitUncheckedError();
}

TEST_F(HaLogTest, HotVLogLiveBytesAccounting) {
  const std::string dir = NewCleanDir("hot_gc_cycle");
  VLogManager manager(env_, dir);
  ASSERT_OK(manager.Open());

  const uint32_t kSize = 1 * 1024 * 1024;
  std::string big_value(kSize, 'H');
  HaLogPointer ptr;
  ASSERT_OK(manager.Append(Slice(big_value), true /* is_hot */, &ptr));
  ASSERT_TRUE(ptr.is_hot());
  ASSERT_EQ(ptr.size, kSize);
  uint64_t hot_size = 0;
  ASSERT_OK(env_->GetFileSize(dir + "/halog_hot_00001.vlog", &hot_size));
  ASSERT_GE(hot_size, static_cast<uint64_t>(kSize));
  ASSERT_GE(manager.GetHotLiveBytes(), static_cast<uint64_t>(kSize));

  std::string out;
  ASSERT_OK(manager.Read(ptr, &out));
  ASSERT_EQ(out, big_value);

  manager.OnInlined(ptr.size);
  ASSERT_EQ(manager.GetHotLiveBytes(), 0u);
}

TEST_F(HaLogTest, ColdOnlyDataStayInColdVLog) {
  const std::string dir = NewCleanDir("cold_only");
  VLogManager manager(env_, dir);
  ASSERT_OK(manager.Open());

  const uint32_t kSize = 512 * 1024;
  std::string big_value(kSize, 'C');
  HaLogPointer cold_ptr;
  ASSERT_OK(manager.Append(Slice(big_value), false /* is_hot */, &cold_ptr));
  ASSERT_FALSE(cold_ptr.is_hot());
  ASSERT_EQ(manager.GetHotLiveBytes(), 0u);

  std::string out;
  ASSERT_OK(manager.Read(cold_ptr, &out));
  ASSERT_EQ(out, big_value);

  uint64_t cold_size = 0;
  ASSERT_OK(env_->GetFileSize(dir + "/halog_cold_00001.vlog", &cold_size));
  ASSERT_GE(cold_size, static_cast<uint64_t>(kSize));
  uint64_t hot_size = 0;
  env_->GetFileSize(dir + "/halog_hot_00001.vlog", &hot_size)
      .PermitUncheckedError();
  ASSERT_EQ(hot_size, 0u);
}

TEST_F(HaLogTest, PredictorCMMSuppressesCollisionNoise) {
  HotColdPredictor predictor;
  // 默认衰减周期缩短为 2 * width = 262144
  EXPECT_EQ(predictor.decay_interval(), 2u * (1u << 17));

  const int kNumKeys = 200000;
  const int kHotKeys = 8;
  const int kHotAccesses = 30;
  const uint64_t kTotalAccesses = 500000;
  const uint64_t kBackgroundKeys =
      static_cast<uint64_t>(kNumKeys - kHotKeys);
  const uint64_t kBackgroundAccesses =
      kTotalAccesses - static_cast<uint64_t>(kHotKeys) * kHotAccesses;

  std::vector<std::string> keys;
  keys.reserve(kNumKeys);
  for (int i = 0; i < kNumKeys; ++i) {
    char buf[32];
    snprintf(buf, sizeof(buf), "cmm_key_%06d", i);
    keys.emplace_back(buf);
  }

  uint64_t background_done = 0;
  auto record_background = [&]() {
    predictor.RecordAccess(keys[kHotKeys + (background_done % kBackgroundKeys)]);
    ++background_done;
  };

  // 先进行 262144 次均匀背景访问触发一次 Decay
  const uint64_t first_phase = predictor.decay_interval();
  const uint64_t phase_end =
      std::min<uint64_t>(first_phase, kBackgroundAccesses);
  while (background_done < phase_end) {
    record_background();
  }

  // Decay 之后为 8 个热 Key 各记录 30 次读访问（总访问数仍为 50 万）
  for (int h = 0; h < kHotKeys; ++h) {
    for (int r = 0; r < kHotAccesses; ++r) {
      predictor.RecordAccess(keys[h]);
    }
  }
  while (background_done < kBackgroundAccesses) {
    record_background();
  }

  // 冷 Key：含已访问的低频 Key 与从未访问的 Key，CMM 均应扣除碰撞底噪 <= 1
  const int cold_indices[] = {kHotKeys, kNumKeys / 2,
                              kNumKeys - 1};
  uint16_t max_cold = 0;
  for (int idx : cold_indices) {
    const uint16_t est = predictor.Estimate(keys[idx]);
    max_cold = std::max(max_cold, est);
    EXPECT_LE(est, 1u) << "cold key " << keys[idx];
  }
  EXPECT_LE(predictor.Estimate(Slice("cmm_never_accessed_key")), 1u);

  // 热 Key：真实 30 次，CMM 估计应接近 30 且显著高于冷 Key
  for (int h = 0; h < kHotKeys; ++h) {
    const uint16_t est = predictor.Estimate(keys[h]);
    EXPECT_GE(est, 20u) << "hot key " << keys[h];
    EXPECT_LE(est, 35u) << "hot key " << keys[h];
    EXPECT_GT(est, max_cold + 10) << "hot key " << keys[h];
  }
}

TEST_F(HaLogTest, ColdLogDirectIOPreciseReadAcrossPagesAndEOF) {
  const std::string dir = NewCleanDir("cold_direct_io");
  const size_t sizes[] = {100, 4096, 4112, 12000};

  auto make_value = [](size_t size, uint8_t seed) {
    std::string value(size, '\0');
    for (size_t i = 0; i < size; ++i) {
      value[i] = static_cast<char>((seed * 31u + i * 17u + (i >> 8)) & 0xFFu);
    }
    return value;
  };

  struct Record {
    HaLogPointer ptr;
    std::string value;
  };

  std::vector<Record> cold_records;
  std::vector<Record> hot_records;
  {
    VLogManager manager(env_, dir, kNoCompression,
                        /*use_direct_reads=*/true);
    EXPECT_TRUE(manager.use_direct_reads());
    ASSERT_OK(manager.Open());

    // 非页对齐前缀，迫使后续 100/4096/4112/12000B 记录跨页
    const std::string prefix(37, 'P');
    HaLogPointer prefix_ptr;
    ASSERT_OK(manager.Append(Slice(prefix), false /* is_hot */, &prefix_ptr));
    std::string got;
    ASSERT_OK(manager.Read(prefix_ptr, &got));
    ASSERT_EQ(got, prefix);

    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      Record rec;
      rec.value = make_value(sizes[i], static_cast<uint8_t>(i + 1));
      ASSERT_OK(manager.Append(Slice(rec.value), false /* is_hot */,
                               &rec.ptr));
      cold_records.push_back(rec);
    }
    // 将最后一个 12000B 块落盘，使活跃段文件末尾正好是该记录末尾
    ASSERT_OK(manager.FlushColdLog());
    for (const auto& rec : cold_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }
  }

  // 重新打开：旧 Cold 段（file_id=1）已封口，懒加载时以 O_DIRECT 打开；
  // Footer/Index/记录点读均跨页且 Footer 位于文件末尾（触发 EOF 短读处理）。
  {
    VLogManager manager(env_, dir, kNoCompression,
                        /*use_direct_reads=*/true);
    ASSERT_OK(manager.Open());
    for (const auto& rec : cold_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }

    // 活跃 Cold 段（file_id=2）：100/4096/4112B 在已落盘块中（buffered+fadvise），
    // 12000B 先在活跃内存块、落盘后从活跃文件精确读取。
    std::vector<Record> active_records;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      Record rec;
      rec.value = make_value(sizes[i], static_cast<uint8_t>(i + 11));
      ASSERT_OK(manager.Append(Slice(rec.value), false /* is_hot */,
                               &rec.ptr));
      active_records.push_back(rec);
    }
    for (const auto& rec : active_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }
    ASSERT_OK(manager.FlushColdLog());
    for (const auto& rec : active_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }

    // 封口 Hot 段（RotateHotLog 后以 O_DIRECT 重新打开），最后一条 12000B
    // 记录正好结束于文件 EOF，验证 aligned read 的 EOF 短读判定。
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
      Record rec;
      rec.value = make_value(sizes[i], static_cast<uint8_t>(i + 21));
      ASSERT_OK(manager.Append(Slice(rec.value), true /* is_hot */, &rec.ptr));
      hot_records.push_back(rec);
    }
    for (const auto& rec : hot_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }
    const uint64_t sealed_hot_file = manager.GetCurrentHotFileNumber();
    manager.RotateHotLog(1);
    ASSERT_NE(manager.GetCurrentHotFileNumber(), sealed_hot_file);
    for (const auto& rec : hot_records) {
      std::string out;
      ASSERT_OK(manager.Read(rec.ptr, &out));
      ASSERT_EQ(out, rec.value);
    }
  }
}

TEST_F(HaLogTest, ColdLogConcurrentRotationAsyncSealStress) {
  const std::string dir = NewCleanDir("cold_concurrent_async_seal");
  auto count_open_fds = [this]() {
    std::vector<std::string> children;
    Status s = env_->GetChildren("/proc/self/fd", &children);
    if (!s.ok()) {
      return -1;
    }
    int count = 0;
    for (const auto& child : children) {
      if (child != "." && child != "..") {
        ++count;
      }
    }
    return count;
  };
  int baseline_fds = count_open_fds();
  baseline_fds = count_open_fds();

  const int kNumRecords = 800;
  const uint64_t kRotateSize = 128 * 1024;
  const size_t kSizes[] = {100, 4096, 4112, 12000};
  std::vector<std::string> values(kNumRecords);
  for (int i = 0; i < kNumRecords; ++i) {
    const size_t size = kSizes[i % 4];
    std::string value(size, '\0');
    for (size_t j = 0; j < size; ++j) {
      value[j] = static_cast<char>(
          (static_cast<uint64_t>(i) * 131u + j * 17u + (j >> 8)) & 0xFFu);
    }
    values[i] = std::move(value);
  }
  std::vector<HaLogPointer> ptrs(kNumRecords);

  {
    VLogManager manager(env_, dir, kNoCompression,
                        /*use_direct_reads=*/true, kRotateSize);
    ASSERT_TRUE(manager.use_direct_reads());
    ASSERT_OK(manager.Open());

    std::atomic<uint64_t> published{0};
    std::atomic<bool> writer_done{false};
    std::atomic<bool> failed{false};
    std::atomic<uint64_t> total_reads{0};
    std::mutex err_mutex;
    std::string err_msg;
    auto record_error = [&](const std::string& msg) {
      if (!failed.exchange(true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lock(err_mutex);
        err_msg = msg;
      }
    };

    const int kNumReaders = 4;
    std::vector<std::thread> readers;
    readers.reserve(kNumReaders);
    for (int r = 0; r < kNumReaders; ++r) {
      readers.emplace_back([&, r]() {
        uint64_t state = static_cast<uint64_t>(r) * 0x9e3779b97f4a7c15ULL + 1;
        auto check_one = [&](uint64_t idx) -> bool {
          std::string out;
          Status s = manager.Read(ptrs[idx], &out);
          if (!s.ok()) {
            record_error("Read failed for idx " + std::to_string(idx) + ": " +
                         s.ToString());
            return false;
          }
          if (out != values[idx]) {
            record_error("Read mismatch for idx " + std::to_string(idx));
            return false;
          }
          total_reads.fetch_add(1, std::memory_order_relaxed);
          return true;
        };

        while (!writer_done.load(std::memory_order_acquire)) {
          const uint64_t count = published.load(std::memory_order_acquire);
          if (count == 0) {
            std::this_thread::yield();
            continue;
          }
          state ^= state << 13;
          state ^= state >> 7;
          state ^= state << 17;
          if (!check_one(state % count)) {
            break;
          }
        }
        // writer 完成后做一次完整校验，覆盖已封口/正在异步封口的段
        if (!failed.load(std::memory_order_acquire)) {
          const uint64_t count = published.load(std::memory_order_acquire);
          for (uint64_t idx = 0; idx < count; ++idx) {
            if (!check_one(idx)) {
              break;
            }
          }
        }
      });
    }

    std::thread writer([&]() {
      for (int i = 0; i < kNumRecords; ++i) {
        HaLogPointer ptr;
        Status s = manager.Append(Slice(values[i]), /*is_hot=*/false, &ptr);
        if (!s.ok()) {
          record_error("Append failed for idx " + std::to_string(i) + ": " +
                       s.ToString());
          break;
        }
        ptrs[i] = ptr;
        published.store(static_cast<uint64_t>(i + 1),
                        std::memory_order_release);
      }
      writer_done.store(true, std::memory_order_release);
    });

    writer.join();
    for (auto& t : readers) {
      t.join();
    }
    if (failed.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lock(err_mutex);
      FAIL() << err_msg;
    }
    ASSERT_EQ(published.load(std::memory_order_acquire),
              static_cast<uint64_t>(kNumRecords));
    // 等待所有异步封口任务完成并检查后台错误状态
    ASSERT_OK(manager.FlushColdLog());

    for (int i = 0; i < kNumRecords; ++i) {
      std::string out;
      ASSERT_OK(manager.Read(ptrs[i], &out));
      ASSERT_EQ(out, values[i]);
    }
  }

  int after_first_fds = count_open_fds();
  if (baseline_fds >= 0 && after_first_fds >= 0) {
    EXPECT_EQ(after_first_fds, baseline_fds);
  }

  // 重开后读取所有已封口段（懒加载 O_DIRECT reader），逐字节一致
  {
    VLogManager manager(env_, dir, kNoCompression,
                        /*use_direct_reads=*/true, kRotateSize);
    ASSERT_OK(manager.Open());
    for (int i = 0; i < kNumRecords; ++i) {
      std::string out;
      ASSERT_OK(manager.Read(ptrs[i], &out));
      ASSERT_EQ(out, values[i]);
    }
  }

  int after_second_fds = count_open_fds();
  if (baseline_fds >= 0 && after_second_fds >= 0) {
    EXPECT_EQ(after_second_fds, baseline_fds);
  }
}

TEST_F(HaLogTest, CostModelThresholdsMonotonicAndHysteresis) {
  HaLogCostModel model;
  EXPECT_DOUBLE_EQ(model.sequential_write_mbps(), 2000.0);
  EXPECT_DOUBLE_EQ(model.sequential_read_mbps(), 3000.0);
  EXPECT_DOUBLE_EQ(model.random_read_mbps(), 1500.0);
  EXPECT_DOUBLE_EQ(model.random_read_latency_us(), 80.0);
  EXPECT_DOUBLE_EQ(model.gc_garbage_ratio(), 0.5);
  EXPECT_DOUBLE_EQ(model.beta_gc(), 1.0);
  EXPECT_DOUBLE_EQ(model.cms_decay_gamma(), 0.5);
  EXPECT_EQ(model.pointer_size(), 18u);

  // 显式构造 + EWMA 平滑
  HaLogCostModel ewma_model(2000.0, 3000.0, 1500.0, 80.0, 0.5, 0.5);
  EXPECT_NEAR(ewma_model.GetCacheMissRate(), 0.2, 1e-9);
  const double m1 = ewma_model.UpdateCacheMissRate(0.5);
  EXPECT_NEAR(m1, 0.5, 1e-9);
  const double m2 = ewma_model.UpdateCacheMissRate(0.1);
  EXPECT_NEAR(m2, 0.2 * 0.1 + 0.8 * 0.5, 1e-9);

  const size_t values[] = {0,   1,      18,     64,     1024,
                           4096, 131072, 1 << 20, 64 << 20};
  const double was[] = {0.0, 0.5, 1.0, 2.0, 6.0, 10.0};
  const double miss_rates[] = {-1.0, 0.0, 0.01, 0.05, 0.2,
                               0.8,  1.0, 2.0,  std::nan("")};
  for (size_t V : values) {
    for (double wc : was) {
      for (double m : miss_rates) {
        uint16_t td = 0xFFFF;
        uint16_t tu = 0xFFFF;
        model.ComputeThresholds(V, wc, m, &td, &tu);
        EXPECT_LE(td, tu);
        if (V <= kHaLogPointerEncodedSize || wc == 0.0) {
          // theta* <= 0：避免误剥离
          EXPECT_EQ(td, 0u);
        }
      }
    }
  }

  // 典型大 Value 下滞回区间有效
  uint16_t td = 0;
  uint16_t tu = 0;
  model.ComputeThresholds(1 << 20, 6.0, 0.2, &td, &tu);
  EXPECT_GT(td, 0u);
  EXPECT_GT(tu, td);

  // m 过小 / 缺失均使用 fallback 0.2
  uint16_t td_small = 0;
  uint16_t tu_small = 0;
  model.ComputeThresholds(1 << 20, 6.0, 0.01, &td_small, &tu_small);
  EXPECT_EQ(td_small, td);
  EXPECT_EQ(tu_small, tu);
  uint16_t td_nan = 0;
  uint16_t tu_nan = 0;
  model.ComputeThresholds(1 << 20, 6.0, std::nan(""), &td_nan, &tu_nan);
  EXPECT_EQ(td_nan, td);
  EXPECT_EQ(tu_nan, tu);

  // 非法显式参数回退默认值
  HaLogCostModel invalid_model(-1.0, 0.0, -5.0, -2.0, 2.0, 1.5);
  EXPECT_DOUBLE_EQ(invalid_model.sequential_write_mbps(), 2000.0);
  EXPECT_DOUBLE_EQ(invalid_model.sequential_read_mbps(), 3000.0);
  EXPECT_DOUBLE_EQ(invalid_model.random_read_mbps(), 1500.0);
  EXPECT_DOUBLE_EQ(invalid_model.random_read_latency_us(), 80.0);
  EXPECT_DOUBLE_EQ(invalid_model.gc_garbage_ratio(), 0.5);
  EXPECT_DOUBLE_EQ(invalid_model.cms_decay_gamma(), 0.5);

  // EstimateRemainingWriteAmplification 单调性
  EXPECT_DOUBLE_EQ(
      HaLogCostModel::EstimateRemainingWriteAmplification(6, 7), 1.0);
  EXPECT_DOUBLE_EQ(
      HaLogCostModel::EstimateRemainingWriteAmplification(1, 7), 6.0);
  EXPECT_GT(HaLogCostModel::EstimateRemainingWriteAmplification(0, 7),
            HaLogCostModel::EstimateRemainingWriteAmplification(1, 7));
}

TEST_F(HaLogTest, CompactionHotToColdDemotion) {
  const std::string db_path = NewCleanDbPath("compaction_demotion");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;
  options.disable_auto_compactions = true;
  options.level_compaction_dynamic_level_bytes = false;

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const std::string key = "demote_key";
  const std::string header = "DEMOTE_INLINE_VALUE_HEADER_0123456789";
  std::string value(1024 * 1024, 'D');
  value.replace(0, header.size(), header);

  FlushOptions fo;
  fo.wait = true;
  CompactRangeOptions cro;
  cro.change_level = true;
  cro.target_level = 1;

  // 先在同一 key 上构造一个 L1 文件，确保后续 L0->L1 Compaction 非平凡
  ASSERT_OK(db->Put(WriteOptions(), key, "seed_small_value"));
  ASSERT_OK(db->Flush(fo));
  ASSERT_OK(db->CompactRange(cro, nullptr, nullptr));

  // 写入冷指针，读热超过当前动态阈值（small seed Flush 刷新后 tau_up≈9）
  // 后重写为 Hot 指针并 Flush 内联到 L0 SST
  ASSERT_OK(db->Put(WriteOptions(), key, value));
  for (int i = 0; i < 12; ++i) {
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), key, &got));
    ASSERT_EQ(got, value);
  }
  ASSERT_OK(db->Put(WriteOptions(), key, value));
  ASSERT_OK(db->Flush(fo));
  ASSERT_TRUE(SstContains(env_, db_path, header));

  // 验证当前上下文下 tau_down > 8，确保 Compaction 会把 1MB 内联值剥离为 Cold 指针
  HaLogCostModel model;
  const double remaining_wa =
      HaLogCostModel::EstimateRemainingWriteAmplification(1, options.num_levels);
  uint16_t td = 0;
  uint16_t tu = 0;
  model.ComputeThresholds(value.size(), remaining_wa, 0.2, &td, &tu);
  ASSERT_GT(td, 8u);

  const auto before = ListSstFiles(env_, db_path);
  ASSERT_OK(db->CompactRange(cro, nullptr, nullptr));
  const auto after = ListSstFiles(env_, db_path);
  bool has_new_sst = false;
  for (const auto& fname : after) {
    if (before.count(fname) == 0) {
      has_new_sst = true;
      break;
    }
  }
  ASSERT_TRUE(has_new_sst);
  ASSERT_FALSE(NewSstFilesContain(env_, db_path, before, header));

  // 剥离为 Cold 指针后，Get 与 NewIterator 仍能解引用读出原始 Value
  std::string got;
  ASSERT_OK(db->Get(ReadOptions(), key, &got));
  ASSERT_EQ(got, value);
  std::unique_ptr<Iterator> iter(db->NewIterator(ReadOptions()));
  iter->Seek(key);
  ASSERT_TRUE(iter->Valid());
  ASSERT_EQ(iter->key().ToString(), key);
  ASSERT_EQ(iter->value().ToString(), value);
  ASSERT_OK(iter->status());
}

TEST_F(HaLogTest, CompactionHysteresisNoThrashing) {
  const std::string db_path = NewCleanDbPath("compaction_hysteresis");
  Options options;
  options.create_if_missing = true;
  options.compression = kNoCompression;
  options.disable_auto_compactions = true;
  options.level_compaction_dynamic_level_bytes = false;

  DB* db_raw = nullptr;
  ASSERT_OK(DB::Open(options, db_path, &db_raw));
  std::unique_ptr<DB> db(db_raw);

  const size_t kValueSize = 1024 * 1024;
  const std::string warm_key = "hyst_warm_key";
  const std::string cold_key = "hyst_cold_key";
  const std::string warm_header = "HYST_WARM_INLINE_HEADER_0123456789";
  const std::string cold_header = "HYST_COLD_POINTER_HEADER_0123456789";
  std::string warm_value(kValueSize, 'W');
  warm_value.replace(0, warm_header.size(), warm_header);
  std::string cold_value(kValueSize, 'C');
  cold_value.replace(0, cold_header.size(), cold_header);

  HaLogCostModel model;
  const double compaction_wa =
      HaLogCostModel::EstimateRemainingWriteAmplification(1, options.num_levels);
  const double flush_wa =
      HaLogCostModel::EstimateRemainingWriteAmplification(0, options.num_levels);
  uint16_t td = 0;
  uint16_t tu = 0;
  uint16_t td_flush = 0;
  uint16_t tu_flush = 0;
  model.ComputeThresholds(kValueSize, compaction_wa, 0.2, &td, &tu);
  model.ComputeThresholds(kValueSize, flush_wa, 0.2, &td_flush, &tu_flush);
  ASSERT_LT(td, tu);
  const int low = std::max<int>(static_cast<int>(td), 8);
  const int high = std::min<int>(static_cast<int>(tu),
                                 static_cast<int>(tu_flush));
  ASSERT_LE(low, high);
  const int heat_target = (low + high) / 2;
  ASSERT_GE(heat_target, static_cast<int>(td));
  ASSERT_LE(heat_target, static_cast<int>(tu));
  ASSERT_LE(heat_target, static_cast<int>(tu_flush));

  FlushOptions fo;
  fo.wait = true;
  CompactRangeOptions cro;
  cro.change_level = true;
  cro.target_level = 1;

  // 构造与 cold_key 重叠的 L1 文件，保证后续 L0->L1 Compaction 非平凡
  ASSERT_OK(db->Put(WriteOptions(), cold_key, "seed_small_value"));
  ASSERT_OK(db->Flush(fo));
  ASSERT_OK(db->CompactRange(cro, nullptr, nullptr));

  // cold_key：写入为 Cold 指针，读热到滞回区间，不重写
  ASSERT_OK(db->Put(WriteOptions(), cold_key, cold_value));
  for (int i = 0; i < heat_target; ++i) {
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), cold_key, &got));
    ASSERT_EQ(got, cold_value);
  }

  // warm_key：写入为 Cold 指针，读热到同一滞回区间后再写为 Hot 指针，
  // Flush 时因原指针为 Hot 被内联到 L0 SST。
  ASSERT_OK(db->Put(WriteOptions(), warm_key, warm_value));
  for (int i = 0; i < heat_target; ++i) {
    std::string got;
    ASSERT_OK(db->Get(ReadOptions(), warm_key, &got));
    ASSERT_EQ(got, warm_value);
  }
  ASSERT_OK(db->Put(WriteOptions(), warm_key, warm_value));
  ASSERT_OK(db->Flush(fo));

  // Flush 二次重判：warm_key 内联，cold_key 保持 Cold 指针
  ASSERT_TRUE(SstContains(env_, db_path, warm_header));
  ASSERT_FALSE(SstContains(env_, db_path, cold_header));

  const auto before = ListSstFiles(env_, db_path);
  ASSERT_OK(db->CompactRange(cro, nullptr, nullptr));
  const auto after = ListSstFiles(env_, db_path);
  bool has_new_sst = false;
  for (const auto& fname : after) {
    if (before.count(fname) == 0) {
      has_new_sst = true;
      break;
    }
  }
  ASSERT_TRUE(has_new_sst);

  // 滞回区间内：warm_key 保持内联，cold_key 保持 Cold 指针（不抖动）
  ASSERT_TRUE(NewSstFilesContain(env_, db_path, before, warm_header));
  ASSERT_FALSE(NewSstFilesContain(env_, db_path, before, cold_header));

  std::string got;
  ASSERT_OK(db->Get(ReadOptions(), warm_key, &got));
  ASSERT_EQ(got, warm_value);
  ASSERT_OK(db->Get(ReadOptions(), cold_key, &got));
  ASSERT_EQ(got, cold_value);

  std::unique_ptr<Iterator> iter(db->NewIterator(ReadOptions()));
  iter->Seek(warm_key);
  ASSERT_TRUE(iter->Valid());
  ASSERT_EQ(iter->value().ToString(), warm_value);
  iter->Seek(cold_key);
  ASSERT_TRUE(iter->Valid());
  ASSERT_EQ(iter->value().ToString(), cold_value);
  ASSERT_OK(iter->status());
}

}  // namespace ROCKSDB_NAMESPACE

int main(int argc, char** argv) {
  ROCKSDB_NAMESPACE::port::InstallStackTraceHandler();
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
