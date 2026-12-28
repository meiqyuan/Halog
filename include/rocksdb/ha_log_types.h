//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLog (Hot-Aware Hybrid Log) 存储引擎类型定义。
// Pointer 结构用于 WAL/MemTable 中存储 Key -> 锚点，区分普通 Value 与 vLog 引用。

#pragma once

#include <cstdint>
#include <string>

#include "rocksdb/rocksdb_namespace.h"
#include "rocksdb/slice.h"
#include "rocksdb/status.h"

namespace ROCKSDB_NAMESPACE {

// 用于区分普通 Value 与 Pointer 序列化数据的特殊前缀字节
constexpr unsigned char kHaLogPointerPrefix = 0x7F;

// Pointer flags（位于 prefix 之后 1 字节）
// 1 = Hot，0 = Cold
constexpr unsigned char kHaLogFlagHot = 0x01;
// 数据块/记录经过压缩（保留给格式扩展与 GC 使用；Cold Log 的块压缩
// 信息以 Cold BlockIndex 中的 per-block compression 为准）
constexpr unsigned char kHaLogFlagCompressed = 0x02;

// 编码后长度：1 (prefix) + 1 (flags) + 4 (file_id) + 8 (offset) + 4 (size)
constexpr size_t kHaLogPointerEncodedSize = 18;

// HaLog 指针：指向 vLog 中某段 value 的位置与长度
struct HaLogPointer {
  uint8_t flags = 0;
  uint32_t file_id = 0;
  uint64_t offset = 0;
  uint32_t size = 0;

  bool is_hot() const { return (flags & kHaLogFlagHot) != 0; }
  bool is_compressed() const { return (flags & kHaLogFlagCompressed) != 0; }

  void set_hot(bool hot) {
    if (hot) {
      flags |= kHaLogFlagHot;
    } else {
      flags &= static_cast<uint8_t>(~kHaLogFlagHot);
    }
  }

  void set_compressed(bool compressed) {
    if (compressed) {
      flags |= kHaLogFlagCompressed;
    } else {
      flags &= static_cast<uint8_t>(~kHaLogFlagCompressed);
    }
  }

  // 序列化为 std::string，带前缀字节 kHaLogPointerPrefix，便于与普通 Value 区分
  std::string Encode() const;

  // 从 Slice 反序列化，成功时 input 会前进；失败返回非 OK
  static Status Decode(Slice* input, HaLogPointer* ptr);

  // 从 Slice 反序列化（不修改 input）；要求严格等于编码长度，失败返回非 OK
  static Status Decode(const Slice& input, HaLogPointer* ptr);

  // 判断 value 是否为 Pointer 编码（严格 18 字节且首字节为 prefix）
  static bool IsPointer(const Slice& value);
};

}  // namespace ROCKSDB_NAMESPACE
