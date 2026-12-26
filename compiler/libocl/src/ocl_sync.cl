/*
 * Copyright © 2012 - 2014 Intel Corporation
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
#include "ocl_sync.h"

/* A thread sees its own reads and writes in order */
OVERLOADABLE void mem_fence(cl_mem_fence_flags flags) {}
OVERLOADABLE void read_mem_fence(cl_mem_fence_flags flags) {}
OVERLOADABLE void write_mem_fence(cl_mem_fence_flags flags) {}

/* The call that the compiler turns into a barrier. */
void __gen_ocl_barrier(uint flags);

OVERLOADABLE void barrier(cl_mem_fence_flags flags) { __gen_ocl_barrier(flags); }
