//  Copyright (c) 2011-present, Facebook, Inc.  All rights reserved.
//  This source code is licensed under both the GPLv2 (found in the
//  COPYING file in the root directory) and Apache 2.0 License
//  (found in the LICENSE.Apache file in the root directory).
//
// HaLogPointer 序列化/反序列化实现。

#include "rocksdb/ha_log_types.h"

#include "util/coding.h"

namespace ROCKSDB_NAMESPACE {

std::string HaLogPointer::Encode() const {
  std::string s;
  s.reserve(kHaLogPointerEncodedSize);
  s.push_back(static_cast<char>(kHaLogPointerPrefix));
  s.push_back(static_cast<char>(flags));
  PutFixed32(&s, file_id);
  PutFixed64(&s, offset);
  PutFixed32(&s, size);
  return s;
}

Status HaLogPointer::Decode(Slice* input, HaLogPointer* ptr) {
  if (input->size() < kHaLogPointerEncodedSize) {
    return Status::Corruption("HaLogPointer: buffer too short");
  }
  if (static_cast<unsigned char>((*input)[0]) != kHaLogPointerPrefix) {
    return Status::Corruption("HaLogPointer: invalid prefix byte");
  }
  Slice s = *input;
  s.remove_prefix(1);
  const unsigned char flags = static_cast<unsigned char>(s[0]);
  s.remove_prefix(1);
  uint32_t file_id_val;
  uint64_t offset_val;
  uint32_t size_val;
  if (!GetFixed32(&s, &file_id_val) || !GetFixed64(&s, &offset_val) ||
      !GetFixed32(&s, &size_val)) {
    return Status::Corruption("HaLogPointer: decode failed");
  }
  ptr->flags = flags;
  ptr->file_id = file_id_val;
  ptr->offset = offset_val;
  ptr->size = size_val;
  input->remove_prefix(kHaLogPointerEncodedSize);
  return Status::OK();
}

Status HaLogPointer::Decode(const Slice& input, HaLogPointer* ptr) {
  if (input.size() != kHaLogPointerEncodedSize) {
    return Status::Corruption("HaLogPointer: invalid length");
  }
  Slice tmp = input;
  return Decode(&tmp, ptr);
}

bool HaLogPointer::IsPointer(const Slice& value) {
  return value.size() == kHaLogPointerEncodedSize &&
         static_cast<unsigned char>(value[0]) == kHaLogPointerPrefix;
}

}  // namespace ROCKSDB_NAMESPACE
