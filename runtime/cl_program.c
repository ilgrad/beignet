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

#include "cl_program.h"
#include "cl_context.h"
#include "cl_device_id.h"
#include "cl_kernel.h"
#include "cl_utils.h"

#include "CL/cl_ext.h"

#include <i915_drm.h>
#include <errno.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

/* Free everything that a build made */
static void release_build(cl_program p, bool keep_ir) {
  for (cl_uint i = 0; i < p->ker_n; ++i) cl_kernel_delete(p->ker[i]);
  free(p->ker);
  p->ker = NULL;
  p->ker_n = 0;
  if (p->variables) drm_intel_bo_unreference(p->variables);
  p->variables = NULL;
  free(p->binary);
  p->binary = NULL;
  free(p->build_log);
  p->build_log = NULL;
  if (!keep_ir) {
    if (p->opaque) gbe_program_delete(p->opaque);
    p->opaque = NULL;
    p->has_ir = false;
  }
}

void cl_program_delete(cl_program p) {
  if (p == NULL || CL_OBJECT_DEC_REF(p) > 1) return;
  release_build(p, false);
  free(p->source);
  free(p->il);
  free(p->spec_constants);
  free(p->build_opts);
  cl_context_delete(p->ctx);
  CL_OBJECT_DESTROY_BASE(p);
  free(p);
}

static cl_program cl_program_new(cl_context ctx) {
  cl_program p = CALLOC(struct _cl_program);
  if (p == NULL) return NULL;
  CL_OBJECT_INIT_BASE(p, CL_OBJECT_PROGRAM_MAGIC);
  p->build_status = CL_BUILD_NONE;
  p->binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
  p->ctx = ctx;
  cl_context_add_ref(ctx);
  return p;
}

void cl_program_add_ref(cl_program p) { CL_OBJECT_INC_REF(p); }

cl_int cl_program_add_addresses(cl_program p, cl_buffer bo, const uint32_t *places, size_t n) {
  if (n == 0) return CL_SUCCESS;
  if (drm_intel_bo_map(bo, true) != 0) return CL_OUT_OF_RESOURCES;
  int failed = 0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t *value = (uint32_t *)((char *)bo->virtual + places[i]);
    failed |=
        drm_intel_bo_emit_reloc(bo, places[i], p->variables, *value, I915_GEM_DOMAIN_RENDER, I915_GEM_DOMAIN_RENDER);
    *value += p->variables->offset64;
  }
  drm_intel_bo_unmap(bo);
  return failed ? CL_OUT_OF_RESOURCES : CL_SUCCESS;
}

/* The variables get their first values once, then they belong to the kernels */
static cl_int load_variables(cl_program p) {
  const size_t size = gbe_program_get_variables_size(p->opaque);
  const uint32_t *places;

  if (size == 0) return CL_SUCCESS;
  p->variables = drm_intel_bo_alloc(p->ctx->drv->bufmgr, "variables", ALIGN(size, 4), 64);
  if (p->variables == NULL || drm_intel_bo_map(p->variables, true) != 0) return CL_OUT_OF_RESOURCES;
  gbe_program_get_variables_data(p->opaque, p->variables->virtual);
  drm_intel_bo_unmap(p->variables);
  const size_t n = gbe_program_get_variable_addresses(p->opaque, &places);
  return cl_program_add_addresses(p, p->variables, places, n);
}

/* Upload the kernels. The program is ready then */
static cl_int load_kernels(cl_program p) {
  const cl_uint n = gbe_program_get_kernel_num(p->opaque);

  p->ker = CALLOC_ARRAY(cl_kernel, n ? n : 1);
  if (p->ker == NULL) return CL_OUT_OF_HOST_MEMORY;
  for (; p->ker_n < n; ++p->ker_n) {
    p->ker[p->ker_n] = cl_kernel_new(p, gbe_program_get_kernel(p->opaque, p->ker_n));
    if (p->ker[p->ker_n] == NULL) return CL_OUT_OF_RESOURCES;
  }
  p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
  return load_variables(p);
}

/* The first bytes of a binary. The number before "BC" is the gbe_binary_type */
static bool starts_with(const unsigned char *data, size_t size, const char *magic, size_t length) {
  return size > length && memcmp(data, magic, length) == 0;
}

cl_program cl_program_create_from_binary(cl_context ctx, const unsigned char *data, size_t size, cl_int *err) {
  const uint32_t device_id = ctx->device->device_id;
  cl_program p = cl_program_new(ctx);

  *err = CL_SUCCESS;
  if (p == NULL) {
    *err = CL_OUT_OF_HOST_MEMORY;
    return NULL;
  }
  if (starts_with(data, size, "BC\xC0\xDE", 4)) {
    /* LLVM bitcode */
    char *typed = malloc(size + 1);
    if (typed) {
      typed[0] = GBE_BINARY_OBJECT;
      memcpy(typed + 1, data, size);
      p->opaque = gbe_program_new_from_bitcode(device_id, typed, size + 1);
      free(typed);
    }
    p->binary_type = CL_PROGRAM_BINARY_TYPE_INTERMEDIATE;
    p->has_ir = true;
  } else if (starts_with(data, size, "\1BC\xC0\xDE", 5) || starts_with(data, size, "\2BC\xC0\xDE", 5)) {
    p->opaque = gbe_program_new_from_bitcode(device_id, (const char *)data, size);
    p->binary_type =
        data[0] == GBE_BINARY_LIBRARY ? CL_PROGRAM_BINARY_TYPE_LIBRARY : CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    p->has_ir = true;
  } else {
    /* This also checks the version of the format and the device */
    p->opaque = gbe_program_new_from_binary(device_id, (const char *)data, size);
    if (p->opaque) *err = load_kernels(p);
  }
  if (p->opaque == NULL) *err = CL_INVALID_BINARY;
  if (*err != CL_SUCCESS) {
    cl_program_delete(p);
    return NULL;
  }
  return p;
}

cl_program cl_program_create_from_il(cl_context ctx, const void *il, size_t size, cl_int *err) {
  cl_program p = cl_program_new(ctx);

  *err = CL_OUT_OF_HOST_MEMORY;
  if (p == NULL || (p->il = malloc(size)) == NULL) goto error;
  memcpy(p->il, il, size);
  p->il_sz = size;
  *err = CL_INVALID_VALUE;
  if (!gbe_check_spirv(p->il, size, &p->spec_constants, &p->spec_constant_n)) goto error;
  *err = CL_SUCCESS;
  return p;
error:
  cl_program_delete(p);
  return NULL;
}

/* The IL becomes LLVM IR at the start of each build, with the constants of that time */
static bool read_il(cl_program p) {
  free(p->build_log);
  p->opaque = gbe_program_new_from_spirv(p->ctx->device->device_id, p->il, p->il_sz, p->spec_constants,
                                         p->spec_constant_n, &p->build_log);
  p->has_ir = p->opaque != NULL;
  return p->has_ir;
}

cl_program cl_program_create_internal(cl_context ctx, enum cl_internal_kernel index, cl_int *err) {
  cl_int result;
  cl_program p =
      cl_program_create_from_binary(ctx, cl_internal_kernels[index].data, cl_internal_kernels[index].size, &result);

  if (p) {
    result = cl_program_build(p, NULL);
    if (result != CL_SUCCESS) {
      cl_program_delete(p);
      p = NULL;
    }
  }
  if (err) *err = result;
  return p;
}

cl_program cl_program_create_from_llvm(cl_context ctx, const char *file_name, cl_int *err) {
  cl_program p = cl_program_new(ctx);

  if (p == NULL) {
    *err = CL_OUT_OF_HOST_MEMORY;
    return NULL;
  }
  p->opaque = gbe_program_new_from_llvm_file(ctx->device->device_id, file_name, &p->build_log);
  p->has_ir = true;
  *err = p->opaque ? load_kernels(p) : CL_INVALID_PROGRAM;
  if (*err != CL_SUCCESS) {
    cl_program_delete(p);
    return NULL;
  }
  p->build_status = CL_BUILD_SUCCESS;
  return p;
}

cl_program cl_program_create_from_source(cl_context ctx, cl_uint count, const char **strings, const size_t *lengths,
                                         cl_int *err) {
  cl_program p = cl_program_new(ctx);
  size_t size = 0;
  FILE *out = p ? open_memstream(&p->source, &size) : NULL;

  for (cl_uint i = 0; out && i < count; ++i)
    fwrite(strings[i], 1, lengths && lengths[i] ? lengths[i] : strlen(strings[i]), out);
  if (out == NULL || fclose(out) != 0) {
    cl_program_delete(p);
    *err = CL_OUT_OF_HOST_MEMORY;
    return NULL;
  }
  *err = CL_SUCCESS;
  return p;
}

/* Work groups of different sizes came with OpenCL C 2.0 */
static bool wants_uniform_groups(cl_program p, const char *options) {
  if (options && strstr(options, "-cl-uniform-work-group-size")) return true;
  const char *standard = options ? strstr(options, "-cl-std=CL") : NULL;
  return p->source && (standard == NULL || standard[10] < '2');
}

/* The beginning of a build: the program must not be in use, the options must be valid */
static cl_int start_build(cl_program p, const char *options, cl_int option_error) {
  char *copy = NULL;

  if (CL_OBJECT_GET_REF(p) > 1) return CL_INVALID_OPERATION;
  release_build(p, p->source == NULL && p->il == NULL);
  if (options && (copy = strdup(options)) == NULL) return CL_OUT_OF_HOST_MEMORY;
  free(p->build_opts);
  p->build_opts = copy;
  p->has_arg_info = copy && strstr(copy, "-cl-kernel-arg-info");
  p->uniform_groups = wants_uniform_groups(p, options);
  p->build_status = CL_BUILD_ERROR;
  return gbe_check_options(options, &p->build_log) ? CL_SUCCESS : option_error;
}

/* LLVM IR to machine code */
static cl_int build_ir(cl_program p, const char *options, cl_int build_error) {
  free(p->build_log);
  p->build_log = NULL;
  return gbe_program_build(p->opaque, options, &p->build_log) ? load_kernels(p) : build_error;
}

cl_int cl_program_build(cl_program p, const char *options) {
  cl_int err;

  /* Nothing to do for machine code */
  if (p->source == NULL && p->il == NULL && !p->has_ir) {
    p->build_status = CL_BUILD_SUCCESS;
    return CL_SUCCESS;
  }
  err = start_build(p, options, CL_INVALID_BUILD_OPTIONS);
  if (err != CL_SUCCESS) return err;
  if (p->source) {
    free(p->build_log);
    p->opaque = gbe_program_new_from_source(p->ctx->device->device_id, p->source, options, &p->build_log);
    err = p->opaque ? load_kernels(p) : CL_BUILD_PROGRAM_FAILURE;
  } else if (p->il && !read_il(p))
    err = CL_BUILD_PROGRAM_FAILURE;
  else
    err = build_ir(p, options, CL_BUILD_PROGRAM_FAILURE);
  if (err == CL_SUCCESS) p->build_status = CL_BUILD_SUCCESS;
  return err;
}

cl_program cl_program_link(cl_context ctx, cl_uint num_programs, const cl_program *programs, const char *options,
                           cl_int *err) {
  cl_program p = NULL;
  cl_uint with_ir = 0;
  bool has_arg_info = true, uniform = false;

  if (!gbe_check_options(options, NULL)) {
    *err = CL_INVALID_LINKER_OPTIONS;
    return NULL;
  }
  for (cl_uint i = 0; i < num_programs; i++) {
    with_ir += programs[i]->has_ir && programs[i]->binary_type != CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
    has_arg_info = has_arg_info && programs[i]->has_arg_info;
    uniform = uniform || programs[i]->uniform_groups;
  }
  /* All of them must be compiled, or none: then there is nothing to link */
  if (with_ir < num_programs) {
    *err = with_ir ? CL_INVALID_OPERATION : CL_SUCCESS;
    return NULL;
  }

  *err = CL_OUT_OF_HOST_MEMORY;
  p = cl_program_new(ctx);
  if (p == NULL) return NULL;
  p->has_arg_info = has_arg_info;
  p->uniform_groups = uniform;
  if (options && (p->build_opts = strdup(options)) == NULL) goto error;
  p->opaque = gbe_program_new_empty(ctx->device->device_id);
  p->has_ir = true;
  *err = CL_LINK_PROGRAM_FAILURE;
  for (cl_uint i = 0; i < num_programs; i++) {
    free(p->build_log);
    p->build_log = NULL;
    if (!gbe_program_link(p->opaque, programs[i]->opaque, &p->build_log)) goto error;
  }
  if (options && strstr(options, "-create-library")) {
    p->binary_type = CL_PROGRAM_BINARY_TYPE_LIBRARY;
    *err = CL_SUCCESS;
  } else
    *err = build_ir(p, options, CL_LINK_PROGRAM_FAILURE);

error: /* the program goes to the user in any case: it has the messages */
  p->build_status = *err == CL_SUCCESS ? CL_BUILD_SUCCESS : CL_BUILD_ERROR;
  return p;
}

static int remove_entry(const char *path, const struct stat *st, int type, struct FTW *ftw) {
  (void)st, (void)type, (void)ftw;
  return remove(path);
}

/* Write one header for clCompileProgram, its name may contain folders. */
static int write_header(const char *dir, const char *name, const char *source) {
  char path[1024];
  FILE *file;

  if (name == NULL || source == NULL || snprintf(path, sizeof(path), "%s/%s", dir, name) >= (int)sizeof(path))
    return -1;
  for (char *slash = strchr(path + strlen(dir) + 1, '/'); slash; slash = strchr(slash + 1, '/')) {
    *slash = 0;
    if (mkdir(path, 0755) != 0 && errno != EEXIST) return -1;
    *slash = '/';
  }
  file = fopen(path, "wb");
  if (file == NULL) return -1;
  const int written = fputs(source, file);
  return fclose(file) != 0 || written < 0 ? -1 : 0;
}

cl_int cl_program_compile(cl_program p, cl_uint num_headers, const cl_program *headers, const char **header_names,
                          const char *options) {
  char dir[] = "/tmp/beignet.XXXXXX";
  cl_int err;

  if (p->il) {
    err = start_build(p, options, CL_INVALID_COMPILER_OPTIONS);
    if (err != CL_SUCCESS) return err;
    if (!read_il(p)) return CL_COMPILE_PROGRAM_FAILURE;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    p->build_status = CL_BUILD_SUCCESS;
    return CL_SUCCESS;
  }
  if (p->source == NULL) {
    /* bitcode is compiled already */
    if (!p->has_ir) return CL_INVALID_OPERATION;
    if (p->binary_type == CL_PROGRAM_BINARY_TYPE_INTERMEDIATE) p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    p->build_status = CL_BUILD_SUCCESS;
    return CL_SUCCESS;
  }

  for (cl_uint i = 0; i < num_headers; i++)
    if (headers[i]->source == NULL || header_names[i] == NULL) return CL_INVALID_VALUE;
  err = start_build(p, options, CL_INVALID_COMPILER_OPTIONS);
  if (err != CL_SUCCESS) return err;
  if (mkdtemp(dir) == NULL) return CL_OUT_OF_RESOURCES;
  for (cl_uint i = 0; i < num_headers && err == CL_SUCCESS; i++)
    if (write_header(dir, header_names[i], headers[i]->source) != 0) err = CL_COMPILE_PROGRAM_FAILURE;
  if (err == CL_SUCCESS) {
    free(p->build_log);
    p->opaque = gbe_program_compile_from_source(p->ctx->device->device_id, p->source, dir, options, &p->build_log);
    p->has_ir = p->opaque != NULL;
    if (p->opaque) {
      p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
      p->build_status = CL_BUILD_SUCCESS;
    } else
      err = CL_COMPILE_PROGRAM_FAILURE;
  }
  nftw(dir, remove_entry, 16, FTW_DEPTH | FTW_PHYS);
  return err;
}

cl_kernel cl_program_create_kernel(cl_program p, const char *name, cl_int *err) {
  cl_int result = CL_INVALID_KERNEL_NAME;
  cl_kernel kernel = NULL;

  for (cl_uint i = 0; i < p->ker_n; ++i)
    if (name == NULL || strcmp(cl_kernel_get_name(p->ker[i]), name) == 0) {
      kernel = cl_kernel_dup(p->ker[i]);
      result = kernel ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
      break;
    }
  if (err) *err = result;
  return kernel;
}

cl_int cl_program_get_binary(cl_program p) {
  enum gbe_binary_type type;

  if (p->binary) return CL_SUCCESS;
  switch (p->binary_type) {
  case CL_PROGRAM_BINARY_TYPE_EXECUTABLE: type = GBE_BINARY_EXECUTABLE; break;
  case CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT:
  case CL_PROGRAM_BINARY_TYPE_INTERMEDIATE: type = GBE_BINARY_OBJECT; break;
  case CL_PROGRAM_BINARY_TYPE_LIBRARY: type = GBE_BINARY_LIBRARY; break;
  default: p->binary_sz = 0; return CL_SUCCESS;
  }
  p->binary_sz = gbe_program_serialize(p->opaque, type, &p->binary);
  return p->binary ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
}

char *cl_program_get_kernel_names(cl_program p) {
  size_t size = 1;
  char *names, *end;

  for (cl_uint i = 0; i < p->ker_n; ++i) size += strlen(cl_kernel_get_name(p->ker[i])) + 1;
  names = end = calloc(size, 1);
  for (cl_uint i = 0; names && i < p->ker_n; ++i)
    end += sprintf(end, "%s%s", i ? ";" : "", cl_kernel_get_name(p->ker[i]));
  return names;
}
