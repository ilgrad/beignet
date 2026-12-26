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
 * \file constant.hpp
 *
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_CONSTANT_HPP__
#define __GBE_IR_CONSTANT_HPP__

#include "sys/serialize.hpp"

namespace gbe {
namespace ir {

/*! Describe one constant (may be a scalar or an array) */
struct Constant {
  std::string name;
  uint32_t size;
  uint32_t alignment;
  uint32_t offset; //!< Offset of the constant in the data segment
};

/*! The data of a compilation unit: its constants, or its variables in global memory */
class ConstantSet {
public:
  /*! Append a new constant in the constant set */
  void append(const std::string &name, uint32_t size, uint32_t alignment);
  const Constant &getConstant(const std::string &name) const;
  size_t getDataSize(void) const { return data.size(); }
  void getData(char *mem) const { std::copy(data.begin(), data.end(), mem); }
  void setData(const char *mem, int offset, int size) { std::copy(mem, mem + size, data.begin() + offset); }
  /*! The number at this place is an offset in the data of the variables, their address must be added */
  void addAddress(uint32_t place) { addresses.push_back(place); }
  const vector<uint32_t> &getAddresses(void) const { return addresses; }
  void write(BinaryWriter &out) const;
  void read(BinaryReader &in);

private:
  vector<char> data;          //!< The constant data serialized in one array
  vector<Constant> constants; //!< Each constant description
  vector<uint32_t> addresses; //!< Where pointers to variables are
};

} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_CONSTANT_HPP__ */
