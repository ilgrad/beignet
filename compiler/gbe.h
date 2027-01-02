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

/**
 * \file gbe.h
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 *
 * The interface between the driver (C) and the compiler (C++).
 *
 * The functions with a "log" set it to a message from malloc(), or to NULL when
 * there is nothing to say. The caller frees it.
 */

#ifndef GBE_H
#define GBE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! A program: LLVM IR, machine code or both */
typedef struct _gbe_program *gbe_program;

/*! A compiled kernel, it belongs to its program */
typedef struct _gbe_kernel *gbe_kernel;

/*! Argument type for each function call */
enum gbe_arg_type {
  GBE_ARG_VALUE = 0,        // int, float and so on
  GBE_ARG_GLOBAL_PTR = 1,   // __global
  GBE_ARG_CONSTANT_PTR = 2, // __constant
  GBE_ARG_LOCAL_PTR = 3,    // __local
  GBE_ARG_IMAGE = 4,        // image2d_t, image3d_t
  GBE_ARG_SAMPLER = 5,      // sampler_t
  GBE_ARG_INVALID = 0xffffffff
};

/*! Get argument info values */
enum gbe_get_arg_info_value {
  GBE_GET_ARG_INFO_ADDRSPACE = 0,
  GBE_GET_ARG_INFO_ACCESS = 1,
  GBE_GET_ARG_INFO_TYPE = 2,
  GBE_GET_ARG_INFO_TYPEQUAL = 3,
  GBE_GET_ARG_INFO_NAME = 4,
  GBE_GET_ARG_INFO_TYPESIZE = 5
};

// BTI magic number
#define BTI_CONSTANT 0
#define BTI_PRIVATE 1
#define BTI_RESERVED_NUM 2
#define BTI_MAX_READ_IMAGE_ARGS 128
#define BTI_MAX_WRITE_IMAGE_ARGS 8
#define BTI_MAX_READ_WRITE_IMAGE_ARGS 64
#define BTI_MAX_ID 253
#define MAX_SURFACE_WIDTH 16384
#define BTI_LOCAL 0xfe

/*! Constant buffer values (ie values to setup in the constant buffer) */
enum gbe_curbe_type {
  GBE_CURBE_LOCAL_ID_X = 0,
  GBE_CURBE_LOCAL_ID_Y,
  GBE_CURBE_LOCAL_ID_Z,
  GBE_CURBE_LOCAL_SIZE_X,
  GBE_CURBE_LOCAL_SIZE_Y,
  GBE_CURBE_LOCAL_SIZE_Z,
  GBE_CURBE_ENQUEUED_LOCAL_SIZE_X,
  GBE_CURBE_ENQUEUED_LOCAL_SIZE_Y,
  GBE_CURBE_ENQUEUED_LOCAL_SIZE_Z,
  GBE_CURBE_GLOBAL_SIZE_X,
  GBE_CURBE_GLOBAL_SIZE_Y,
  GBE_CURBE_GLOBAL_SIZE_Z,
  GBE_CURBE_GLOBAL_OFFSET_X,
  GBE_CURBE_GLOBAL_OFFSET_Y,
  GBE_CURBE_GLOBAL_OFFSET_Z,
  GBE_CURBE_GROUP_NUM_X,
  GBE_CURBE_GROUP_NUM_Y,
  GBE_CURBE_GROUP_NUM_Z,
  GBE_CURBE_GROUP_OFFSET_X,
  GBE_CURBE_GROUP_OFFSET_Y,
  GBE_CURBE_GROUP_OFFSET_Z,
  GBE_CURBE_WORK_DIM,
  GBE_CURBE_VARIABLES,
  GBE_CURBE_IMAGE_INFO,
  GBE_CURBE_KERNEL_ARGUMENT,
  GBE_CURBE_BLOCK_IP,
  GBE_CURBE_DW_BLOCK_IP,
  GBE_CURBE_THREAD_NUM,
  GBE_CURBE_THREAD_ID,
  GBE_GEN_REG,
};

typedef struct ImageInfo {
  int32_t arg_idx;
  int32_t idx;
  int32_t wSlot;
  int32_t hSlot;
  int32_t depthSlot;
  int32_t dataTypeSlot;
  int32_t channelOrderSlot;
  int32_t layers;        /* another surface: the 1D array as a 2D array. 0: not needed */
  int32_t words;         /* two more surfaces: the memory of a read_write image. 0: not needed */
  int32_t more_channels; /* the kernel does not only use the first number of its pixels */
} ImageInfo;

/*! What clGetProgramInfo(CL_PROGRAM_BINARIES) returns for a program */
enum gbe_binary_type {
  GBE_BINARY_EXECUTABLE = 0, /* machine code */
  GBE_BINARY_OBJECT = 1,     /* LLVM bitcode of clCompileProgram */
  GBE_BINARY_LIBRARY = 2,    /* LLVM bitcode of clLinkProgram(-create-library) */
};

/*! Compile OpenCL C into machine code. NULL if the source has errors */
gbe_program gbe_program_new_from_source(uint32_t device_id, const char *source, const char *options, char **log);
/*! Compile OpenCL C into LLVM IR; header_dir (may be NULL) is searched for #include */
gbe_program gbe_program_compile_from_source(uint32_t device_id, const char *source, const char *header_dir,
                                            const char *options, char **log);
/*! Compile a file with LLVM IR into machine code */
gbe_program gbe_program_new_from_llvm_file(uint32_t device_id, const char *path, char **log);
/*! Load the result of gbe_program_serialize(), NULL if it is not for this device */
gbe_program gbe_program_new_from_binary(uint32_t device_id, const char *data, size_t size);
/*! Load LLVM bitcode; the first byte is the gbe_binary_type */
gbe_program gbe_program_new_from_bitcode(uint32_t device_id, const char *data, size_t size);
/*! A constant of a SPIR-V module that the user can change before a build */
typedef struct gbe_spec_constant {
  uint32_t id, size; // size in bytes
  uint64_t value;
  bool is_set;
} gbe_spec_constant;
/*! Is it SPIR-V? The caller frees the constants */
bool gbe_check_spirv(const char *data, size_t size, gbe_spec_constant **constants, uint32_t *constant_num);
/*! Translate SPIR-V into LLVM IR */
gbe_program gbe_program_new_from_spirv(uint32_t device_id, const char *data, size_t size,
                                       const gbe_spec_constant *constants, uint32_t constant_num, char **log);
/*! A program to link others into */
gbe_program gbe_program_new_empty(uint32_t device_id);
/*! Add the LLVM IR of src to dst */
bool gbe_program_link(gbe_program dst, gbe_program src, char **log);
/*! Compile the LLVM IR of the program into machine code */
bool gbe_program_build(gbe_program program, const char *options, char **log);
/*! Are the options valid for clBuildProgram and similar functions? */
bool gbe_check_options(const char *options, char **log);
/*! Write the program into memory from malloc(), returns the size or 0 */
size_t gbe_program_serialize(gbe_program program, enum gbe_binary_type type, char **data);
void gbe_program_delete(gbe_program program);

/*! The __constant data of the whole program */
size_t gbe_program_get_global_constant_size(gbe_program program);
void gbe_program_get_global_constant_data(gbe_program program, char *mem);
/*! The variables of the program in global memory with their first values */
size_t gbe_program_get_variables_size(gbe_program program);
void gbe_program_get_variables_data(gbe_program program, char *mem);
/*! Places in the __constant data and in the variables that point to variables. Each one has the offset in the data of
 *  the variables and needs their address. Returns the number of places */
size_t gbe_program_get_constant_addresses(gbe_program program, const uint32_t **places);
size_t gbe_program_get_variable_addresses(gbe_program program, const uint32_t **places);
uint32_t gbe_program_get_kernel_num(gbe_program program);
gbe_kernel gbe_program_get_kernel(gbe_program program, uint32_t id);

const char *gbe_kernel_get_name(gbe_kernel kernel);
const char *gbe_kernel_get_attributes(gbe_kernel kernel);
const char *gbe_kernel_get_code(gbe_kernel kernel);
size_t gbe_kernel_get_code_size(gbe_kernel kernel);
/*! The same code for buffers of more than GBE_MAX_VIEW_SIZE bytes: all its surfaces must be without a format */
void gbe_kernel_get_code_for_large_buffers(gbe_kernel kernel, char *code);
#define GBE_MAX_VIEW_SIZE (128 << 20)

uint32_t gbe_kernel_get_arg_num(gbe_kernel kernel);
/*! A string or a number, see gbe_get_arg_info_value */
void *gbe_kernel_get_arg_info(gbe_kernel kernel, uint32_t arg_id, uint32_t value);
uint32_t gbe_kernel_get_arg_size(gbe_kernel kernel, uint32_t arg_id);
uint32_t gbe_kernel_get_arg_align(gbe_kernel kernel, uint32_t arg_id);
enum gbe_arg_type gbe_kernel_get_arg_type(gbe_kernel kernel, uint32_t arg_id);
/*! Binding table index of a __global buffer */
uint8_t gbe_kernel_get_arg_bti(gbe_kernel kernel, uint32_t arg_id);
/*! A second surface for the same buffer, with which the sampler reads 4 numbers at any address. 0: not needed */
uint8_t gbe_kernel_get_arg_view(gbe_kernel kernel, uint32_t arg_id);
/*! Does it read or write blocks of buffers? */
bool gbe_kernel_use_blocks(gbe_kernel kernel);

/*! Work items per hardware thread: 8 or 16 */
uint32_t gbe_kernel_get_simd_width(gbe_kernel kernel);
/*! The three dimensions in the order in which the work items of a group should fill the threads */
const uint32_t *gbe_kernel_get_lane_order(gbe_kernel kernel);
/*! Size of the constants that are pushed into the registers of a thread */
int32_t gbe_kernel_get_curbe_size(gbe_kernel kernel);
/*! Where to put a value into them, -1 if the kernel does not need it */
int32_t gbe_kernel_get_curbe_offset(gbe_kernel kernel, enum gbe_curbe_type type, uint32_t sub_type);
/*! Private memory per work item, 0 if none */
int32_t gbe_kernel_get_stack_size(gbe_kernel kernel);
/*! Memory for spilled registers per thread, 0 if none */
int32_t gbe_kernel_get_scratch_size(gbe_kernel kernel);
/*! The surface for pointers without a known buffer, it covers all of the memory. 0 if not needed */
uint32_t gbe_kernel_get_global_memory_bti(gbe_kernel kernel);
/*! The surface for the variables of the program. 0 if not needed */
uint32_t gbe_kernel_get_variables_bti(gbe_kernel kernel);
/*! __local memory */
bool gbe_kernel_use_slm(gbe_kernel kernel);
int32_t gbe_kernel_get_slm_size(gbe_kernel kernel);
/*! __attribute__((reqd_work_group_size)), zeros without it */
void gbe_kernel_get_compile_wg_size(gbe_kernel kernel, size_t wg_size[3]);
/*! All work groups must have the same size: OpenCL C 1.x or -cl-uniform-work-group-size */
bool gbe_kernel_wants_uniform_groups(gbe_kernel kernel);

size_t gbe_kernel_get_sampler_size(gbe_kernel kernel);
void gbe_kernel_get_sampler_data(gbe_kernel kernel, uint32_t *samplers);
size_t gbe_kernel_get_image_size(gbe_kernel kernel);
void gbe_kernel_get_image_data(gbe_kernel kernel, ImageInfo *images);

/*! The formats of the printf() calls. They must live until the output is printed,
 *  which may be after the kernel is gone */
uint32_t gbe_kernel_get_printf_num(gbe_kernel kernel);
/*! Binding table index of the output buffer */
uint8_t gbe_kernel_get_printf_bti(gbe_kernel kernel);
void *gbe_dup_printfset(gbe_kernel kernel);
void gbe_release_printfset(void *info);
void gbe_output_printf(void *info, void *buffer);

#ifdef __cplusplus
}
#endif

#endif /* GBE_H */
