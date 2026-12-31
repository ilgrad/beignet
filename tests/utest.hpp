/*
 * Small test framework: every test is a function that throws when something is
 * wrong. The objects below belong to the running test and are released after it.
 */
#pragma once

#define CL_TARGET_OPENCL_VERSION 310
#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include "CL/cl.h"
#include "CL/cl_ext.h"
#include "CL/cl_intel.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

enum { MAX_BUFFER_N = 16 };
extern cl_platform_id platform;
extern cl_device_id device;
extern cl_context ctx;
extern cl_command_queue queue;
extern cl_program program;
extern cl_kernel kernel;
extern cl_mem buf[MAX_BUFFER_N];
extern void *buf_data[MAX_BUFFER_N];
extern size_t globals[3];
extern size_t locals[3];

/* Registers a test */
struct UTest {
  UTest(std::string name, std::function<void()> run);
};
#define MAKE_UTEST_FROM_FUNCTION(FN) static const UTest utest_##FN(#FN, FN);

[[noreturn]] void utest_fail(const std::string &message, const char *file, int line);
#define OCL_ASSERTM(EXPR, MESSAGE)                        \
  do {                                                    \
    if (!(EXPR)) utest_fail(MESSAGE, __FILE__, __LINE__); \
  } while (0)
#define OCL_ASSERT(EXPR) OCL_ASSERTM(EXPR, #EXPR)

#define OCL_THROW_ERROR(FN, STATUS) utest_fail(#FN " returned " + std::to_string(STATUS), __FILE__, __LINE__)
#define OCL_CALL(FN, ...)                                    \
  do {                                                       \
    int status_ = FN(__VA_ARGS__);                           \
    if (status_ != CL_SUCCESS) OCL_THROW_ERROR(FN, status_); \
  } while (0)
#define OCL_CALL2(FN, RET, ...)                              \
  do {                                                       \
    cl_int status_;                                          \
    RET = FN(__VA_ARGS__, &status_);                         \
    if (status_ != CL_SUCCESS) OCL_THROW_ERROR(FN, status_); \
  } while (0)

/* The text of a file in kernels/ */
std::string read_file(const std::string &name);
/* Build a program and select a kernel. The same program is not built twice in a row */
cl_int cl_kernel_from_source(const std::string &source, const char *kernel_name, const char *options = "");
cl_int cl_kernel_init(const char *file_name, const char *kernel_name, const char *options = "");

#define OCL_CREATE_KERNEL_FROM_FILE(FILE_NAME, KERNEL_NAME) OCL_CALL(cl_kernel_init, FILE_NAME ".cl", KERNEL_NAME)
#define OCL_CREATE_KERNEL(NAME) OCL_CREATE_KERNEL_FROM_FILE(NAME, NAME)

#define OCL_FLUSH() OCL_CALL(clFlush, queue)
#define OCL_FINISH() OCL_CALL(clFinish, queue)
#define OCL_NDRANGE(DIM_N) OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, DIM_N, NULL, globals, locals, 0, NULL, NULL)
#define OCL_SET_ARG(ID, SIZE, ARG) OCL_CALL(clSetKernelArg, kernel, ID, SIZE, ARG)
#define OCL_CREATE_BUFFER(BUFFER, FLAGS, SIZE, DATA) OCL_CALL2(clCreateBuffer, BUFFER, ctx, FLAGS, SIZE, DATA)
#define OCL_CREATE_USER_EVENT(EVENT) OCL_CALL2(clCreateUserEvent, EVENT, ctx)
#define OCL_SET_USER_EVENT_STATUS(EVENT, STATUS) OCL_CALL(clSetUserEventStatus, EVENT, STATUS)
#define OCL_CREATE_IMAGE(IMAGE, FLAGS, FORMAT, DESC, DATA) \
  OCL_CALL2(clCreateImage, IMAGE, ctx, FLAGS, FORMAT, DESC, DATA)
#define OCL_CREATE_SAMPLER(SAMPLER, ADDRESS_MODE, FILTER_MODE) \
  OCL_CALL2(clCreateSampler, SAMPLER, ctx, 0, ADDRESS_MODE, FILTER_MODE)
#define OCL_READ_IMAGE(IMAGE, ORIGIN, REGION, DATA) \
  OCL_CALL(clEnqueueReadImage, queue, IMAGE, CL_TRUE, ORIGIN, REGION, 0, 0, DATA, 0, NULL, NULL)
#define OCL_WRITE_IMAGE(IMAGE, ORIGIN, REGION, DATA) \
  OCL_CALL(clEnqueueWriteImage, queue, IMAGE, CL_TRUE, ORIGIN, REGION, 0, 0, DATA, 0, NULL, NULL)

/* Map buf[ID] to buf_data[ID] */
cl_int map_buffer(int id);
cl_int map_image(int id);
cl_int unmap_buffer(int id);
#define OCL_MAP_BUFFER(ID) OCL_CALL(map_buffer, ID)
#define OCL_MAP_BUFFER_GTT(ID) OCL_CALL(map_image, ID)
#define OCL_UNMAP_BUFFER(ID) OCL_CALL(unmap_buffer, ID)
#define OCL_UNMAP_BUFFER_GTT(ID) OCL_CALL(unmap_buffer, ID)

/* Pictures: malloc()ed ABGR points */
int *cl_read_bmp(const char *file_name, int *width, int *height);
bool cl_check_image(const int *image, int w, int h, const char *file_name);
#define OCL_CHECK_IMAGE(DATA, W, H, FILE_NAME) OCL_ASSERTM(cl_check_image(DATA, W, H, FILE_NAME), "wrong picture")
