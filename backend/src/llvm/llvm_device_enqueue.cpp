/*
 * Copyright © 2014 Intel Corporation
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
#include <list>
#include "llvm_includes.hpp"

#include "ir/unit.hpp"
#include "llvm_gen_backend.hpp"
#include "ocl_common_defines.h"

using namespace llvm;

namespace gbe {
  /* Blocks and enqueue_kernel need OpenCL 2.0 (Gen8 and newer). The LLVM 14
   * version matched them through typed pointers and bitcasts, which LLVM 17
   * removed; this port serves OpenCL 1.2 devices and rejects such programs. */
  void collectDeviceEnqueueInfo(Module *mod, ir::Unit &unit)
  {
    if (getModuleOclVersion(mod) >= 200)
      unit.setValid(false);
  }
}
