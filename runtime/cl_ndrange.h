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

#ifndef __CL_NDRANGE_H__
#define __CL_NDRANGE_H__

#include "cl_driver.h"
#include "CL/cl.h"

/* An execution of a kernel. It may need several launches: a global size that is no multiple of the local size has up to 8
 * kinds of work groups, and a launch must not take too long, see cl_enqueue_set_kernel() */
typedef struct cl_ndrange {
  cl_uint work_dim;
  size_t global_off[3]; /* clEnqueueNDRangeKernel(global_work_offset) */
  size_t global_sz[3];  /* of the whole range */
  size_t local_sz[3];   /* of most work groups */
  /* The current part */
  size_t part_group_off[3]; /* its first work group */
  size_t part_global_sz[3];
  size_t part_local_sz[3];
  /* Where the next part begins */
  int kind;       /* a set bit: the smaller groups at the end of this dimension. 8 after the last part */
  size_t next[3]; /* group */
} cl_ndrange;

/* Hardware threads of the whole range */
extern double cl_ndrange_threads(const cl_ndrange *, cl_kernel);
/* Go to the next part, or to the first one. It has at most max_threads, but at least one work group. Returns the number
 * of its threads */
extern size_t cl_ndrange_next(cl_ndrange *, cl_kernel, size_t max_threads);
static inline bool cl_ndrange_at_end(const cl_ndrange *range) { return range->kind == 8; }
/* Prepare the launch of the current part: the memory, the arguments and the commands */
extern cl_gpgpu cl_ndrange_new(cl_command_queue, cl_kernel, const cl_ndrange *, bool with_time, cl_int *err);

#endif /* __CL_NDRANGE_H__ */
