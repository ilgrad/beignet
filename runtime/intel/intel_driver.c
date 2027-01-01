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

/*
 * Copyright 2009 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL PRECISION INSIGHT AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * Authors:
 *    Xiang Haihao <haihao.xiang@intel.com>
 *    Zou Nan hai <nanhai.zou@intel.com>
 *
 */

#include "cl_context.h"
#include "cl_device_id.h"
#include "cl_driver.h"
#include "cl_image.h"
#include "cl_mem.h"
#include "cl_utils.h"
#include "gen_devices.h"

#include <i915_drm.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <xf86drm.h>

#ifdef HAS_GL_EGL
#define EGL_EGLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#endif

/**************************************************************************
 * Device
 **************************************************************************/

/* A kernel needs a relocation for every buffer in every thread of a work group.
 * libdrm allows one per 8 bytes of a batch of this size, except the last two. */
#define MAX_BATCH_SIZE ((64 * 128 + 256) * 8)

/* Is this file a render node of the i915 kernel driver? */
static bool is_i915(int fd) {
  drmVersion *version = drmGetVersion(fd);
  const bool found = version && strcmp(version->name, "i915") == 0;
  drmFreeVersion(version);
  return found;
}

void cl_driver_delete(cl_driver driver) {
  if (driver == NULL) return;
  for (size_t i = 0; i < ELEMENTS(driver->in_flight); i++) drm_intel_bo_unreference(driver->in_flight[i]);
  pthread_mutex_destroy(&driver->submit_lock);
  if (driver->ctx) drm_intel_gem_context_destroy(driver->ctx);
  if (driver->bufmgr) drm_intel_bufmgr_destroy(driver->bufmgr);
  if (driver->fd >= 0) close(driver->fd);
  free(driver);
}

cl_driver cl_driver_new(void) {
  cl_driver driver = CALLOC(struct intel_driver);
  if (driver == NULL) return NULL;
  driver->fd = -1;
  pthread_mutex_init(&driver->submit_lock, NULL);

  for (int minor = 128; minor < 192 && driver->fd < 0; minor++) {
    char name[32];
    snprintf(name, sizeof(name), "/dev/dri/renderD%d", minor);
    const int fd = open(name, O_RDWR | O_CLOEXEC);
    if (fd < 0) continue;
    if (is_i915(fd))
      driver->fd = fd;
    else
      close(fd);
  }

  if (driver->fd >= 0) driver->bufmgr = drm_intel_bufmgr_gem_init(driver->fd, MAX_BATCH_SIZE);
  if (driver->bufmgr) {
    drm_intel_bufmgr_gem_enable_reuse(driver->bufmgr);
    driver->device_id = drm_intel_bufmgr_gem_get_devid(driver->bufmgr);
    driver->gen75 = IS_GEN75(driver->device_id);
    driver->atomics_in_l3 = true;
    driver->ctx = drm_intel_gem_context_create(driver->bufmgr);
  }
  if (driver->ctx == NULL) {
    cl_driver_delete(driver);
    return NULL;
  }
  return driver;
}

int cl_driver_get_device_id(void) {
  cl_driver driver = cl_driver_new();
  const int device_id = driver ? driver->device_id : INVALID_CHIP_ID;
  cl_driver_delete(driver);
  return device_id;
}

/* The highest clock of the GPU in MHz, or 0 */
static unsigned int max_clock(int fd) {
  struct stat info;
  char pattern[96];
  glob_t files;
  unsigned int clock = 0;

  if (fstat(fd, &info) != 0) return 0;
  snprintf(pattern, sizeof(pattern), "/sys/dev/char/%u:%u/device/drm/card*/gt_RP0_freq_mhz", major(info.st_rdev),
           minor(info.st_rdev));
  if (glob(pattern, 0, NULL, &files) == 0) {
    FILE *file = fopen(files.gl_pathv[0], "re");
    if (file) {
      if (fscanf(file, "%u", &clock) != 1) clock = 0;
      fclose(file);
    }
  }
  globfree(&files);
  return clock;
}

void cl_driver_update_device_info(cl_device_id device) {
  cl_driver driver = cl_driver_new();
  if (driver == NULL) return;

  const size_t page = 4096;
  void *host_ptr = aligned_alloc(page, page);
  cl_buffer bo = cl_buffer_alloc_userptr(driver, host_ptr, page);
  if (bo == NULL) device->host_unified_memory = CL_FALSE;
  drm_intel_bo_unreference(bo);
  free(host_ptr);

  unsigned int count;
  if (drm_intel_get_eu_total(driver->fd, &count) == 0) device->max_compute_unit = count;
  if (drm_intel_get_subslice_total(driver->fd, &count) == 0) device->sub_slice_count = count;
  if ((count = max_clock(driver->fd)) > 0) device->max_clock = count;

  size_t mappable, total;
  if (drm_intel_get_aperture_sizes(driver->fd, &mappable, &total) == 0) device->global_mem_size = total;

  cl_driver_delete(driver);
}

/**************************************************************************
 * Buffers
 **************************************************************************/
cl_buffer cl_buffer_alloc_userptr(cl_driver driver, void *data, size_t size) {
  cl_buffer bo = drm_intel_bo_alloc_userptr(driver->bufmgr, "userptr", data, I915_TILING_NONE, 0, size, 0);
  /* A kernel without MMU notifiers only has the unsynchronized kind */
  if (bo == NULL)
    bo = drm_intel_bo_alloc_userptr(driver->bufmgr, "userptr", data, I915_TILING_NONE, 0, size,
                                    I915_USERPTR_UNSYNCHRONIZED);
  if (bo == NULL) return NULL;
  /* The GPU needs pages that it may write. The system looks at them only when they are used, and a launch with constant
     data of a program would fail. This makes it look now */
  struct drm_i915_gem_set_domain domain = {.handle = bo->handle, .read_domains = I915_GEM_DOMAIN_CPU};
  if (drmIoctl(driver->fd, DRM_IOCTL_I915_GEM_SET_DOMAIN, &domain) != 0) {
    drm_intel_bo_unreference(bo);
    return NULL;
  }
  return bo;
}

cl_image_tiling_t cl_buffer_get_tiling(cl_buffer bo) {
  uint32_t tiling = I915_TILING_NONE, swizzle;
  drm_intel_bo_get_tiling(bo, &tiling, &swizzle);
  return tiling == I915_TILING_X ? CL_TILE_X : tiling == I915_TILING_Y ? CL_TILE_Y : CL_NO_TILE;
}

int cl_buffer_set_tiling(cl_buffer bo, cl_image_tiling_t tiling, size_t stride) {
  const uint32_t wanted = tiling == CL_TILE_X ? I915_TILING_X : tiling == CL_TILE_Y ? I915_TILING_Y : I915_TILING_NONE;
  uint32_t got = wanted;
  const int ret = drm_intel_bo_set_tiling(bo, &got, stride);
  return got == wanted ? ret : -1; /* the kernel falls back to linear when it cannot tile */
}

uint32_t cl_buffer_get_tiling_align(cl_image_tiling_t tiling, int dim) {
  switch (tiling) {
  case CL_TILE_X: return dim == 0 ? 512 : dim == 1 ? 8 : 2;
  case CL_TILE_Y: return dim == 0 ? 128 : dim == 1 ? 32 : 2;
  default: return 2;
  }
}

cl_buffer cl_buffer_from_name(cl_driver driver, unsigned int name) {
  cl_buffer bo = drm_intel_bo_gem_create_from_name(driver->bufmgr, "shared from libva", name);
  if (bo == NULL) fprintf(stderr, "beignet: cannot open the shared buffer %u: %s\n", name, strerror(errno));
  return bo;
}

cl_buffer cl_buffer_from_fd(cl_driver driver, int fd, int size) {
  cl_buffer bo = drm_intel_bo_gem_create_from_prime(driver->bufmgr, fd, size);
  if (bo == NULL) fprintf(stderr, "beignet: cannot open the shared buffer with fd %d: %s\n", fd, strerror(errno));
  return bo;
}

#ifdef HAS_GL_EGL
/**************************************************************************
 * OpenGL textures, exported by EGL as a DMA-BUF
 **************************************************************************/
static bool get_format(GLint gl_format, cl_image_format *format) {
  static const struct {
    GLint gl_format;
    cl_image_format format;
  } formats[] = {
      {GL_RGBA8, {CL_RGBA, CL_UNORM_INT8}},        {GL_RGBA, {CL_RGBA, CL_UNORM_INT8}},
      {GL_BGRA, {CL_BGRA, CL_UNORM_INT8}},         {GL_RGBA16, {CL_RGBA, CL_UNORM_INT16}},
      {GL_RGBA8I, {CL_RGBA, CL_SIGNED_INT8}},      {GL_RGBA16I, {CL_RGBA, CL_SIGNED_INT16}},
      {GL_RGBA32I, {CL_RGBA, CL_SIGNED_INT32}},    {GL_RGBA8UI, {CL_RGBA, CL_UNSIGNED_INT8}},
      {GL_RGBA16UI, {CL_RGBA, CL_UNSIGNED_INT16}}, {GL_RGBA32UI, {CL_RGBA, CL_UNSIGNED_INT32}},
      {GL_RGBA16F, {CL_RGBA, CL_HALF_FLOAT}},      {GL_RGBA32F, {CL_RGBA, CL_FLOAT}},
  };
  for (size_t i = 0; i < ELEMENTS(formats); i++)
    if (formats[i].gl_format == gl_format) {
      *format = formats[i].format;
      return true;
    }
  return false;
}

/* The application has loaded EGL already, others can use the driver without it */
static __eglMustCastToProperFunctionPointerType egl_function(const char *name) {
  void *egl = dlopen("libEGL.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (egl == NULL) return NULL;
  typeof(eglGetProcAddress) *get = (typeof(eglGetProcAddress) *)dlsym(egl, "eglGetProcAddress");
  dlclose(egl);
  return get ? get(name) : NULL;
}
#define EGL_FUNCTION(NAME) ((typeof(NAME) *)egl_function(#NAME))

static void destroy_egl_image(cl_context ctx, EGLImage image) {
  typeof(eglDestroyImage) *destroy = EGL_FUNCTION(eglDestroyImage);
  if (destroy) destroy(ctx->egl_display, image);
}

cl_buffer cl_buffer_alloc_from_texture(cl_context ctx, unsigned int target, int miplevel, unsigned int texture,
                                       struct _cl_mem_gl_image *image) {
  /* EGL does not tell the distance between the layers of the other kinds */
  if (ctx->egl_display == NULL || target != GL_TEXTURE_2D) return NULL;
  PFNEGLEXPORTDMABUFIMAGEMESAPROC export_image =
      (PFNEGLEXPORTDMABUFIMAGEMESAPROC)egl_function("eglExportDMABUFImageMESA");
  typeof(eglCreateImage) *create_image = EGL_FUNCTION(eglCreateImage);
  typeof(glGetTexLevelParameteriv) *get_parameter = EGL_FUNCTION(glGetTexLevelParameteriv);
  if (export_image == NULL || create_image == NULL || get_parameter == NULL) {
    fprintf(stderr, "beignet: EGL has no eglExportDMABUFImageMESA, which is needed to share textures\n");
    return NULL;
  }

  const EGLAttrib attributes[] = {EGL_GL_TEXTURE_LEVEL, miplevel, EGL_NONE};
  EGLImage egl_image = create_image(ctx->egl_display, ctx->egl_context, EGL_GL_TEXTURE_2D,
                                    (EGLClientBuffer)(uintptr_t)texture, attributes);
  if (egl_image == EGL_NO_IMAGE) return NULL;

  int fd = -1, stride = 0, offset = 0;
  cl_buffer bo = NULL;
  if (export_image(ctx->egl_display, egl_image, &fd, &stride, &offset)) bo = cl_buffer_from_fd(ctx->drv, fd, 0);
  if (bo) {
    GLint width, height, gl_format;
    cl_image_format format;
    uint32_t bpp;
    get_parameter(target, miplevel, GL_TEXTURE_WIDTH, &width);
    get_parameter(target, miplevel, GL_TEXTURE_HEIGHT, &height);
    get_parameter(target, miplevel, GL_TEXTURE_INTERNAL_FORMAT, &gl_format);
    if (get_format(gl_format, &format) && cl_image_byte_per_pixel(&format, &bpp) == CL_SUCCESS &&
        cl_image_get_intel_format(&format) != INTEL_UNSUPPORTED_FORMAT) {
      cl_mem_image_init(&image->base, width, height, CL_MEM_OBJECT_IMAGE2D, 1, format,
                        cl_image_get_intel_format(&format), bpp, stride, 0, cl_buffer_get_tiling(bo), offset);
      image->fd = fd;
      image->egl_image = egl_image;
      return bo;
    }
  }

  drm_intel_bo_unreference(bo);
  if (fd >= 0) close(fd);
  destroy_egl_image(ctx, egl_image);
  return NULL;
}

void cl_buffer_release_from_texture(cl_context ctx, struct _cl_mem_gl_image *image) {
  close(image->fd);
  destroy_egl_image(ctx, image->egl_image);
}
#endif
