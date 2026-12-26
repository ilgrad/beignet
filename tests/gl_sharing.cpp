/* cl_khr_gl_sharing without a window: OpenCL writes to an OpenGL texture and reads from it */
#include "utest.hpp"

#ifdef HAS_GL_EGL
#include <CL/cl_gl.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>

static void share_texture(EGLDisplay display, EGLContext egl) {
  const int w = 100, h = 60;
  std::vector<cl_uint> pixels(w * h);
  GLuint texture;
  cl_context_properties properties[] = {CL_CONTEXT_PLATFORM,
                                        (cl_context_properties)platform,
                                        CL_EGL_DISPLAY_KHR,
                                        (cl_context_properties)display,
                                        CL_GL_CONTEXT_KHR,
                                        (cl_context_properties)egl,
                                        0};
  cl_context shared;
  cl_command_queue q;
  cl_mem image, buffer;
  cl_int err;
  const char *source = R"(
    kernel void f(write_only image2d_t image) {
      int2 at = (int2)(get_global_id(0), get_global_id(1));
      write_imagef(image, at, (float4)(at.x / 255.f, at.y / 255.f, 51 / 255.f, 1));
    }
    kernel void g(read_only image2d_t image, global uint *o) {
      const sampler_t s = CLK_FILTER_NEAREST | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_NORMALIZED_COORDS_FALSE;
      int2 at = (int2)(get_global_id(0), get_global_id(1));
      uchar4 c = convert_uchar4_rte(read_imagef(image, s, at) * 255);
      o[at.y * get_image_width(image) + at.x] = as_uint(c);
    })";

  glGenTextures(1, &texture);
  glBindTexture(GL_TEXTURE_2D, texture);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
  glFinish();

  OCL_CALL2(clCreateContext, shared, properties, 1, &device, NULL, NULL);
  OCL_CALL2(clCreateCommandQueue, q, shared, device, 0);
  OCL_CALL2(clCreateFromGLTexture, image, shared, CL_MEM_READ_WRITE, GL_TEXTURE_2D, 0, texture);
  OCL_CALL2(clCreateBuffer, buffer, shared, 0, w * h * 4, NULL);
  OCL_CALL2(clCreateProgramWithSource, program, shared, 1, &source, NULL);
  OCL_CALL(clBuildProgram, program, 1, &device, "", NULL, NULL);
  const size_t global[2] = {w, h};

  OCL_CALL2(clCreateKernel, kernel, program, "f");
  OCL_SET_ARG(0, sizeof(image), &image);
  OCL_CALL(clEnqueueAcquireGLObjects, q, 1, &image, 0, NULL, NULL);
  OCL_CALL(clEnqueueNDRangeKernel, q, kernel, 2, NULL, global, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReleaseGLObjects, q, 1, &image, 0, NULL, NULL);
  OCL_CALL(clFinish, q);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
  for (int i = 0; i < w * h; i++)
    OCL_ASSERT(pixels[i] == (cl_uint(i % w) | cl_uint(i / w) << 8 | 51 << 16 | 255u << 24));

  for (int i = 0; i < w * h; i++) pixels[i] = i * 2654435761u;
  glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
  glFinish();
  std::vector<cl_uint> out(w * h);
  clReleaseKernel(kernel);
  OCL_CALL2(clCreateKernel, kernel, program, "g");
  OCL_SET_ARG(0, sizeof(image), &image);
  OCL_SET_ARG(1, sizeof(buffer), &buffer);
  OCL_CALL(clEnqueueAcquireGLObjects, q, 1, &image, 0, NULL, NULL);
  OCL_CALL(clEnqueueNDRangeKernel, q, kernel, 2, NULL, global, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReleaseGLObjects, q, 1, &image, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, q, buffer, CL_TRUE, 0, w * h * 4, out.data(), 0, NULL, NULL);
  OCL_ASSERT(out == pixels);

  OCL_ASSERT(clCreateFromGLBuffer(shared, 0, 1, &err) == NULL && err == CL_INVALID_GL_OBJECT);
  clReleaseMemObject(image);
  clReleaseMemObject(buffer);
  clReleaseCommandQueue(q);
  clReleaseContext(shared);
  glDeleteTextures(1, &texture);
}

static void gl_sharing(void) {
  const EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
  if (display == EGL_NO_DISPLAY || !eglInitialize(display, NULL, NULL) || !eglBindAPI(EGL_OPENGL_API)) {
    printf(" (there is no OpenGL)");
    return;
  }
  const EGLContext egl = eglCreateContext(display, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, NULL);
  if (egl != EGL_NO_CONTEXT && eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, egl) &&
      strstr((const char *)glGetString(GL_VENDOR), "Intel"))
    share_texture(display, egl);
  else
    printf(" (OpenGL does not use this device)");
  eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  eglTerminate(display);
}
MAKE_UTEST_FROM_FUNCTION(gl_sharing)
#endif
