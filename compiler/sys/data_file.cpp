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

#include "sys/data_file.hpp"

#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>

namespace gbe {
std::string dataFile(const char *variable, const char *name) {
  if (const char *path = getenv(variable)) return path;
  Dl_info library;
  if (!dladdr(reinterpret_cast<void *>(&dataFile), &library)) return name;
  // Follow links: the library may be reached through one
  std::error_code error;
  std::filesystem::path path = std::filesystem::canonical(library.dli_fname, error);
  if (error) path = library.dli_fname;
  return path.replace_filename(name);
}
} /* namespace gbe */
