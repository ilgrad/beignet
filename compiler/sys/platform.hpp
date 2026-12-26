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
 * \file platform.hpp
 * Things that all of the compiler uses
 */
#ifndef __GBE_PLATFORM_HPP__
#define __GBE_PLATFORM_HPP__

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#define INLINE inline __attribute__((always_inline))
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

/*! Checks of the debug build */
#if GBE_DEBUG
#define GBE_ASSERTM(EXPR, MSG) \
  (UNLIKELY(!(EXPR)) ? gbe::onFailedAssertion(MSG, __FILE__, __PRETTY_FUNCTION__, __LINE__) : void())
#else
#define GBE_ASSERTM(EXPR, MSG) ((void)sizeof(!(EXPR)))
#endif /* GBE_DEBUG */
#define GBE_ASSERT(EXPR) GBE_ASSERTM(EXPR, #EXPR)
#define NOT_IMPLEMENTED GBE_ASSERTM(false, "Not implemented")
#define NOT_SUPPORTED GBE_ASSERTM(false, "Not supported")

/*! An integer type that does not mix with other ones */
#define TYPE_SAFE(SAFE, UNSAFE)                      \
  class SAFE {                                       \
  public:                                            \
    SAFE() = default;                                \
    explicit SAFE(UNSAFE unsafe) : unsafe(unsafe) {} \
    operator UNSAFE() const { return unsafe; }       \
    UNSAFE value() const { return unsafe; }          \
                                                     \
  private:                                           \
    UNSAFE unsafe;                                   \
  };

namespace gbe {
using std::map;
using std::set;
using std::vector;

/*! Print the message and stop */
[[noreturn]] void onFailedAssertion(const char *msg, const char *file, const char *fn, int line);

constexpr uint32_t KB = 1024;

/*! The next multiple of "alignment" */
constexpr uint32_t alignUp(uint32_t value, uint32_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

class NonCopyable {
protected:
  NonCopyable() = default;
  ~NonCopyable() = default;
  NonCopyable(const NonCopyable &) = delete;
  NonCopyable &operator=(const NonCopyable &) = delete;
};
} /* namespace gbe */

#endif /* __GBE_PLATFORM_HPP__ */
