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
 * \file constant.cpp
 *
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#include "constant.hpp"
#include <algorithm>

namespace gbe {
namespace ir {

void ConstantSet::append(const std::string &name, uint32_t size, uint32_t alignment) {
  const uint32_t offset = alignUp(data.size(), alignment);
  constants.push_back({name, size, alignment, offset});
  data.resize(offset + size);
}

const Constant &ConstantSet::getConstant(const std::string &name) const {
  const auto it =
      std::find_if(constants.begin(), constants.end(), [&](const Constant &constant) { return constant.name == name; });
  GBE_ASSERT(it != constants.end());
  return *it;
}

/* The machine code addresses the data by offset, names are not needed */
void ConstantSet::write(BinaryWriter &out) const {
  out.write(std::string_view(data.data(), data.size()));
  out.write(uint32_t(addresses.size()));
  for (const uint32_t place : addresses) out.write(place);
}

void ConstantSet::read(BinaryReader &in) {
  std::string bytes;
  in.read(bytes);
  data.assign(bytes.begin(), bytes.end());
  addresses.resize(in.count());
  for (uint32_t &place : addresses) in.read(place);
}

} /* namespace ir */
} /* namespace gbe */
