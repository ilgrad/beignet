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

/* The calls that the compiler turns into a barrier and into a memory fence */
void __gen_ocl_barrier(uint flags);
void __gen_ocl_fence(uint flags);

OVERLOADABLE void mem_fence(cl_mem_fence_flags flags) { __gen_ocl_fence(flags); }
OVERLOADABLE void read_mem_fence(cl_mem_fence_flags flags) { __gen_ocl_fence(flags); }
OVERLOADABLE void write_mem_fence(cl_mem_fence_flags flags) { __gen_ocl_fence(flags); }

OVERLOADABLE void barrier(cl_mem_fence_flags flags) { __gen_ocl_barrier(flags); }

/* A sub-group is one thread, its work-items always wait for each other */
OVERLOADABLE void sub_group_barrier(cl_mem_fence_flags flags) { __gen_ocl_fence(flags); }
