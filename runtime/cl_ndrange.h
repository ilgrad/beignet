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

/* An execution of a kernel, or a part of it: a global size that is no multiple
 * of the local size is split into up to 8 parts with different work groups, and
 * a large part is cut again */
typedef struct cl_ndrange {
  cl_uint work_dim;
  size_t global_off[3];     /* clEnqueueNDRangeKernel(global_work_offset) */
  size_t global_sz[3];      /* of the whole range */
  size_t local_sz[3];       /* of most work groups */
  size_t part_group_off[3]; /* first work group of this part */
  size_t part_global_sz[3];
  size_t part_local_sz[3];
} cl_ndrange;

/* Cut a range into parts. "range" only needs the first members. Returns their number, 0 without memory */
extern size_t cl_ndrange_cut(cl_command_queue, cl_kernel, const cl_ndrange *range, cl_ndrange **parts);
/* Prepare the execution: the memory, the arguments and the commands */
extern cl_gpgpu cl_ndrange_new(cl_command_queue, cl_kernel, const cl_ndrange *, cl_int *err);

#endif /* __CL_NDRANGE_H__ */
