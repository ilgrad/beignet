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

#ifndef __GBE_POOL_HPP__
#define __GBE_POOL_HPP__

#include "sys/platform.hpp"
#include <memory_resource>

namespace gbe {
/*! Fast allocation of many small objects of one type. The memory is given
   *  back all at once, without calls to the destructors */
template <typename T> class Pool : public NonCopyable {
public:
  template <typename... Args> T *create(Args &&...args) {
    void *place = freeList;
    if (place)
      freeList = *static_cast<void **>(place);
    else
      place = memory.allocate(std::max(sizeof(T), sizeof(void *)), std::max(alignof(T), alignof(void *)));
    return new (place) T(std::forward<Args>(args)...);
  }
  void destroy(T *object) {
    object->~T();
    *reinterpret_cast<void **>(object) = freeList;
    freeList = object;
  }
  /*! Forget all objects */
  void clear() {
    freeList = nullptr;
    memory.release();
  }

private:
  std::pmr::monotonic_buffer_resource memory;
  void *freeList = nullptr;
};
} /* namespace gbe */

#endif /* __GBE_POOL_HPP__ */
