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
 * \file profile.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#include "ir/profile.hpp"
#include "ir/function.hpp"
#include "sys/platform.hpp"

namespace gbe {
namespace ir {

namespace ocl {
const char *specialRegMean[] = {
#define X(NAME, TEXT, ...) TEXT,
    SPECIAL_REGISTERS(X)
#undef X
};

static void init(Function &fn) {
#define X(NAME, TEXT, FAMILY, UNIFORM, CURBE) fn.newRegister(FAMILY, UNIFORM, CURBE);
  SPECIAL_REGISTERS(X)
#undef X
}
} /* namespace ocl */

void initProfile(Function &fn) {
  const Profile profile = fn.getProfile();
  switch (profile) {
  case PROFILE_C: GBE_ASSERTM(false, "Unsupported profile"); break;
  case PROFILE_OCL: ocl::init(fn);
  };
}

} /* namespace ir */
} /* namespace gbe */
