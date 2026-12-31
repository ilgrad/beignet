/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* Clang checks the arguments of the other pipe functions and calls those in ocl_pipe.cl */
#ifndef __OCL_PIPE_H__
#define __OCL_PIPE_H__

#include "ocl_types.h"

#ifdef __opencl_c_pipes
CONST reserve_id_t __gen_ocl_index_to_reserve_id(uint index);
#define CLK_NULL_RESERVE_ID __gen_ocl_index_to_reserve_id(~0u)
OVERLOADABLE bool is_valid_reserve_id(reserve_id_t id);
#endif

#endif /* __OCL_PIPE_H__ */
