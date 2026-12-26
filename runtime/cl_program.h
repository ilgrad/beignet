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

#ifndef __CL_PROGRAM_H__
#define __CL_PROGRAM_H__

#include "cl_base_object.h"
#include "cl_driver.h"
#include "gbe.h"
#include "internal_kernels.h"
#include "CL/cl.h"

#include <stdlib.h>

struct _cl_program {
  _cl_base_object base;
  cl_context ctx;
  char *source;                       /* NULL for programs from a binary */
  char *il;                           /* SPIR-V of clCreateProgramWithIL, otherwise NULL */
  size_t il_sz;
  gbe_spec_constant *spec_constants; /* of il */
  uint32_t spec_constant_n;
  gbe_program opaque;                 /* the compiler has the LLVM IR and the machine code */
  cl_program_binary_type binary_type; /* what opaque is */
  bool has_arg_info;                  /* clGetKernelArgInfo() works: it was built with -cl-kernel-arg-info */
  bool uniform_groups;                /* all work groups must have the same size */
  bool has_ir;                        /* opaque can be built again */
  cl_kernel *ker;                     /* the kernels are copied for the user */
  cl_uint ker_n;
  cl_buffer variables; /* the variables in global memory, NULL if there are none */
  char *binary; /* what clGetProgramInfo() returned the last time */
  size_t binary_sz;
  cl_build_status build_status;
  char *build_opts;
  char *build_log;
};

#define CL_OBJECT_PROGRAM_MAGIC 0x34562ab12789cdefLL
#define CL_OBJECT_IS_PROGRAM(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_PROGRAM_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

extern void cl_program_delete(cl_program);
extern void cl_program_add_ref(cl_program);
/* The numbers at these places of bo are offsets in the variables, they become addresses */
extern cl_int cl_program_add_addresses(cl_program, cl_buffer bo, const uint32_t *places, size_t n);

extern cl_program cl_program_create_from_source(cl_context, cl_uint count, const char **strings, const size_t *lengths,
                                                cl_int *err);
/* From the result of cl_program_get_binary() or SPIR 1.2 */
extern cl_program cl_program_create_from_binary(cl_context, const unsigned char *data, size_t size, cl_int *err);
/* From SPIR-V */
extern cl_program cl_program_create_from_il(cl_context, const void *il, size_t size, cl_int *err);
/* From a file with LLVM IR */
extern cl_program cl_program_create_from_llvm(cl_context, const char *file_name, cl_int *err);
/* From runtime/kernels, ready to use */
extern cl_program cl_program_create_internal(cl_context, enum cl_internal_kernel, cl_int *err);

/* clBuildProgram(), clCompileProgram() and clLinkProgram() */
extern cl_int cl_program_build(cl_program, const char *options);
extern cl_int cl_program_compile(cl_program, cl_uint num_headers, const cl_program *headers, const char **header_names,
                                 const char *options);
extern cl_program cl_program_link(cl_context, cl_uint num_programs, const cl_program *programs, const char *options,
                                  cl_int *err);

/* A new kernel. Without a name it is the first one of the program */
extern cl_kernel cl_program_create_kernel(cl_program, const char *name, cl_int *err);

/* Fill binary and binary_sz */
extern cl_int cl_program_get_binary(cl_program);
/* The names of all kernels with ; between them, for free() */
extern char *cl_program_get_kernel_names(cl_program);

#endif /* __CL_PROGRAM_H__ */
