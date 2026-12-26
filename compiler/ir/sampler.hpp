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
 */

/**
 * \file sampler.hpp
 *
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_SAMPLER_HPP__
#define __GBE_IR_SAMPLER_HPP__

#include "ir/register.hpp"
#include "sys/serialize.hpp"

namespace gbe {
namespace ir {

class Function;

/*! The samplers of a kernel: constants of the program and kernel arguments.
   *  Each one gets a slot */
class SamplerSet {
public:
  /*! The slot of a constant sampler */
  uint8_t append(uint32_t clkSamplerValue);
  /*! The slot of a sampler that is a kernel argument */
  uint8_t append(Register samplerArg, const Function &fn);
  size_t getDataSize(void) const { return slots.size(); }
  void getData(uint32_t *samplers) const {
    for (const auto &[sampler, slot] : slots) samplers[slot] = sampler;
  }
  void write(BinaryWriter &out) const;
  void read(BinaryReader &in);

private:
  map<uint32_t, uint32_t> slots;
};
} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_SAMPLER_HPP__ */
