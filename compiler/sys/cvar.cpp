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

#include "sys/cvar.hpp"

#include <algorithm>
#include <cstdlib>

namespace gbe {
std::string &foundSettings() {
  static std::string settings;
  return settings;
}

int readSetting(const char *name, int min, int value, int max) {
  const char *text = getenv(name);
  if (text) foundSettings() += std::string(name) + "=" + text + "\n";
  return std::clamp(text ? atoi(text) : value, min, max);
}

const bool OCL_DEBUGINFO = readSetting("OCL_DEBUGINFO", 0, 0, 1);
} /* namespace gbe */
