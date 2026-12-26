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
 * \file unit.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_UNIT_HPP__
#define __GBE_IR_UNIT_HPP__

#include "ir/constant.hpp"
#include "ir/register.hpp"
#include "ir/printf.hpp"
#include <string.h>

namespace gbe {
namespace ir {

// A unit contains a set of functions
class Function;

class Unit : public NonCopyable {
public:
  typedef map<std::string, Function *> FunctionSet;
  /*! Moved from printf pass */
  map<void *, PrintfSet::PrintfFmt *> printfs;
  /*! Create an empty unit */
  Unit(void) = default;
  /*! Release everything (*including* the function pointers) */
  ~Unit(void);
  /*! Get the set of functions defined in the unit */
  const FunctionSet &getFunctionSet(void) const { return functions; }
  /*! Retrieve the function by its name */
  Function *getFunction(const std::string &name) const;
  /*! Return NULL if the function already exists */
  Function *newFunction(const std::string &name);
  /*! Create a new constant in the constant set */
  void newConstant(const std::string &, uint32_t size, uint32_t alignment);
  /*! Apply the given functor on all the functions */
  template <typename T> INLINE void apply(const T &functor) const {
    for (FunctionSet::const_iterator it = functions.begin(); it != functions.end(); ++it) functor(*(it->second));
  }
  /*! Return the constant set */
  ConstantSet &getConstantSet(void) { return constantSet; }
  /*! Return the constant set */
  const ConstantSet &getConstantSet(void) const { return constantSet; }
  /*! The variables in global memory */
  ConstantSet &getVariableSet(void) { return variableSet; }
  const ConstantSet &getVariableSet(void) const { return variableSet; }
  void setValid(bool value) { valid = value; }
  bool getValid() const { return valid; }
  /*! Branches may use the IF/ELSE/WHILE instructions, which only reach 32767
     *  units of 8 bytes. Off: every branch is a jump */
  void setStructurize(bool value) { structurize = value; }
  bool getStructurize() const { return structurize; }

private:
  FunctionSet functions;   //!< All the defined functions
  ConstantSet constantSet; //!< All the constants defined in the unit
  ConstantSet variableSet; //!< All the variables in global memory
  bool valid = true;
  bool structurize = true;
};

/*! Output the unit string in the given stream */
std::ostream &operator<<(std::ostream &out, const Unit &unit);

} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_UNIT_HPP__ */
