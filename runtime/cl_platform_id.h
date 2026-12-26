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

#ifndef __CL_PLATFORM_ID_H__
#define __CL_PLATFORM_ID_H__

#include "CL/cl.h"
#include "cl_base_object.h"

struct _cl_platform_id {
  _cl_base_object base;
};

#define CL_OBJECT_PLATFORM_MAGIC 0xaacdbb00123ccd85LL
#define CL_OBJECT_IS_PLATFORM(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_PLATFORM_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

/* The only platform */
cl_platform_id cl_get_platform_default(void);

/* The highest version. There are no official patches of a version, 0 is right */
#define LIBCL_NUMERIC_VERSION CL_MAKE_VERSION(3, 1, 0)
#define LIBCL_VERSION_STRING "OpenCL 3.1 beignet " BEIGNET_VERSION

/* Nanoseconds of CLOCK_MONOTONIC */
#define HOST_TIMER_RESOLUTION 1

#endif /* __CL_PLATFORM_ID_H__ */
