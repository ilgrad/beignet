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
 */

#include "cl_features.h"
#include "cl_platform_id.h"
#include "cl_utils.h"
#include "CL/cl_ext.h"
#include <string.h>

cl_int clGetPlatformInfo(cl_platform_id platform, cl_platform_info param_name, size_t param_value_size,
                         void *param_value, size_t *param_value_size_ret) {
  const cl_version version = LIBCL_NUMERIC_VERSION;
  const cl_ulong timer_resolution = HOST_TIMER_RESOLUTION;
  const char *text;

  if (!CL_OBJECT_IS_PLATFORM(platform)) {
    return CL_INVALID_PLATFORM;
  }

  switch (param_name) {
  case CL_PLATFORM_PROFILE: text = "FULL_PROFILE"; break;
  case CL_PLATFORM_VERSION: text = LIBCL_VERSION_STRING; break;
  case CL_PLATFORM_NAME: text = "Intel Gen OCL Driver"; break;
  case CL_PLATFORM_VENDOR:
  case CL_PLATFORM_ICD_SUFFIX_KHR: text = "Intel"; break;
  case CL_PLATFORM_EXTENSIONS: text = cl_get_extensions(NULL); break;
  case CL_PLATFORM_EXTENSIONS_WITH_VERSION: {
    const struct cl_name_versions extensions = cl_get_extensions_with_version(NULL);
    return cl_get_info_helper(extensions.list, extensions.size, param_value, param_value_size, param_value_size_ret);
  }
  case CL_PLATFORM_NUMERIC_VERSION:
    return cl_get_info_helper(&version, sizeof(version), param_value, param_value_size, param_value_size_ret);
  case CL_PLATFORM_HOST_TIMER_RESOLUTION:
    return cl_get_info_helper(&timer_resolution, sizeof(timer_resolution), param_value, param_value_size,
                              param_value_size_ret);
  default: return CL_INVALID_VALUE;
  }

  return cl_get_info_helper(text, strlen(text) + 1, param_value, param_value_size, param_value_size_ret);
}
