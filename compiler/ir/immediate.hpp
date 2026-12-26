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
 * \file immediate.hpp
 * A constant operand
 *
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_IMMEDIATE_HPP__
#define __GBE_IR_IMMEDIATE_HPP__

#include "ir/type.hpp"
#include "sys/platform.hpp"

#include <bit>
#include <compare>

namespace gbe {
namespace ir {

/*! A scalar value with its type. Floats are stored as their bits */
class Immediate {
public:
  Immediate(Type type, uint64_t bits) : type(type), bits(bits) {}
  explicit Immediate(uint32_t value) : Immediate(TYPE_U32, value) {}
  explicit Immediate(float value) : Immediate(TYPE_FLOAT, std::bit_cast<uint32_t>(value)) {}

  Type getType(void) const { return type; }
  uint64_t getBits(void) const { return bits; }
  int64_t getIntegerValue(void) const {
    switch (type) {
    case TYPE_BOOL: return bits & 1;
    case TYPE_S8: return int8_t(bits);
    case TYPE_U8: return uint8_t(bits);
    case TYPE_S16: return int16_t(bits);
    case TYPE_U16: return uint16_t(bits);
    case TYPE_S32: return int32_t(bits);
    case TYPE_U32: return uint32_t(bits);
    case TYPE_S64:
    case TYPE_U64: return bits;
    default: GBE_ASSERT(0 && "Not an integer"); return 0;
    }
  }
  /*! The bits of an integer may also be used as a float */
  float getFloatValue(void) const {
    GBE_ASSERT(type == TYPE_FLOAT || type == TYPE_U32 || type == TYPE_S32);
    return std::bit_cast<float>(uint32_t(bits));
  }

  /*! Any order, to use values as keys */
  auto operator<=>(const Immediate &) const = default;

private:
  Type type;
  uint64_t bits;
};

/*! A value is stored in a per-function vector. This is the index to it */
TYPE_SAFE(ImmediateIndex, uint32_t)

} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_IMMEDIATE_HPP__ */
