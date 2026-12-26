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
 * \file sampler.cpp
 */
#include "sampler.hpp"
#include "ir/function.hpp"
#include "ocl_common_defines.h"

namespace gbe {
namespace ir {

uint8_t SamplerSet::append(uint32_t samplerValue) {
  return slots.insert({samplerValue, uint32_t(slots.size())}).first->second;
}

uint8_t SamplerSet::append(Register samplerReg, const Function &fn) {
  const FunctionArgument *arg = fn.getArg(samplerReg);
  GBE_ASSERT(arg != nullptr && arg->type == FunctionArgument::SAMPLER);
  const int32_t id = fn.getArgID(arg);
  GBE_ASSERT(id < (1 << __CLK_SAMPLER_ARG_BITS));
  return append((id << __CLK_SAMPLER_ARG_BASE) | __CLK_SAMPLER_ARG_KEY_BIT);
}

void SamplerSet::write(BinaryWriter &out) const {
  out.write(uint32_t(slots.size()));
  for (const auto &[sampler, slot] : slots) {
    out.write(sampler);
    out.write(slot);
  }
}

void SamplerSet::read(BinaryReader &in) {
  for (uint32_t n = in.count(); n > 0; n--) {
    uint32_t sampler, slot;
    in.read(sampler);
    in.read(slot);
    slots.insert({sampler, slot});
  }
}

} /* namespace ir */
} /* namespace gbe */
