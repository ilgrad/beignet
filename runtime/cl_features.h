/* 
 * Copyright © 2026 ilgrad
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
 */

#ifndef __CL_FEATURES_H__
#define __CL_FEATURES_H__

#include "CL/cl.h"

/* A list that clGetDeviceInfo() returns with version numbers */
struct cl_name_versions {
  const cl_name_version *list;
  size_t size; /* bytes */
};

/* Extensions: device NULL means the platform */
extern const char *cl_get_extensions(cl_device_id);
extern struct cl_name_versions cl_get_extensions_with_version(cl_device_id);

/* Optional parts of OpenCL C 3.0 */
extern struct cl_name_versions cl_get_opencl_c_features(void);

#endif /* __CL_FEATURES_H__ */
