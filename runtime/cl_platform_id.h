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

#define LIBCL_VERSION_STRING "OpenCL 1.2 beignet " BEIGNET_VERSION
#define LIBCL_C_VERSION_STRING "OpenCL C 1.2 "

#ifdef HAS_GL_EGL
#define GL_SHARING_EXTENSION " cl_khr_gl_sharing"
#else
#define GL_SHARING_EXTENSION ""
#endif

/* Extensions of all devices */
#define CL_EXTENSIONS                     \
  "cl_khr_global_int32_base_atomics "     \
  "cl_khr_global_int32_extended_atomics " \
  "cl_khr_local_int32_base_atomics "      \
  "cl_khr_local_int32_extended_atomics "  \
  "cl_khr_byte_addressable_store "        \
  "cl_khr_3d_image_writes "               \
  "cl_khr_image2d_from_buffer "           \
  "cl_khr_depth_images "                  \
  "cl_khr_fp64 "                          \
  "cl_khr_spir "                          \
  "cl_khr_icd "                           \
  "cl_intel_accelerator "                 \
  "cl_intel_subgroups "                   \
  "cl_intel_subgroups_short "             \
  "cl_intel_required_subgroup_size "      \
  "cl_intel_media_block_io "              \
  "cl_intel_planar_yuv" GL_SHARING_EXTENSION

#endif /* __CL_PLATFORM_ID_H__ */
