/* 
 * Copyright © 2012 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 * Author: Benjamin Segovia <benjamin.segovia@intel.com>
 */

/**
 * \file serialize.hpp
 *
 * Writing compiled programs into memory and reading them back. The format is not
 * portable: it is read by the same driver on the same computer.
 */
#ifndef GBE_SERIALIZE_HPP
#define GBE_SERIALIZE_HPP

#include "sys/platform.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace gbe {
class BinaryWriter {
public:
  template <typename T> void write(const T &value) {
    static_assert(std::is_trivially_copyable_v<T>);
    data.append(reinterpret_cast<const char *>(&value), sizeof(T));
  }
  void write(std::string_view text) {
    write(uint32_t(text.size()));
    data.append(text);
  }
  void write(const std::string &text) { write(std::string_view(text)); }
  const std::string &str() const { return data; }

private:
  std::string data;
};

/*! Every read after the end of the data gives zeros, ask good() at the end */
class BinaryReader {
public:
  explicit BinaryReader(std::string_view data) : data(data) {}
  template <typename T> void read(T &value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const std::string_view bytes = take(sizeof(T));
    if (bytes.size() == sizeof(T))
      std::memcpy(&value, bytes.data(), sizeof(T));
    else
      std::memset(&value, 0, sizeof(T));
  }
  void read(std::string &text) { text = take(count()); }
  /*! The number of elements that follow. There can not be more than bytes */
  uint32_t count() {
    uint32_t n = 0;
    read(n);
    if (n > data.size()) valid = false;
    return valid ? n : 0;
  }
  bool good() const { return valid; }
  bool atEnd() const { return valid && data.empty(); }

private:
  std::string_view take(size_t size) {
    if (size > data.size()) valid = false;
    if (!valid) return {};
    const std::string_view bytes = data.substr(0, size);
    data.remove_prefix(size);
    return bytes;
  }
  std::string_view data;
  bool valid = true;
};
} /* namespace gbe */

#endif /* GBE_SERIALIZE_HPP */
