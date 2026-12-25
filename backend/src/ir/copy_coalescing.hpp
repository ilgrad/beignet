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
 * \file copy_coalescing.hpp
 * Remove the register copies that replaced the PHI nodes
 */
#ifndef __GBE_IR_COPY_COALESCING_HPP__
#define __GBE_IR_COPY_COALESCING_HPP__

namespace gbe {
namespace ir {
  class Function;
  /*! Give the source and the destination of a MOV one register wherever their
   *  live ranges allow it and delete the MOV.
   */
  void coalesceCopies(Function &fn);
} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_COPY_COALESCING_HPP__ */
