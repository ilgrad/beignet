/*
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
 */

/**
 * \file uniform.hpp
 * Find the registers with the same value for all work items of a thread
 */
#ifndef __GBE_IR_UNIFORM_HPP__
#define __GBE_IR_UNIFORM_HPP__
#include "ir/function.hpp"

namespace gbe {
namespace ir {
class Liveness;
/*! Needs Function::recordFlow(). outlivesLoop: registers written in a loop and
 *  read after it. */
void findUniformRegisters(Function &fn, const Liveness &liveness, const set<Register> &outlivesLoop);
} /* namespace ir */
} /* namespace gbe */
#endif /* __GBE_IR_UNIFORM_HPP__ */
