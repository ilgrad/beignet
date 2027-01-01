#include "utest.hpp"
#include <vector>

/* The global size is not a multiple of the group size: the last, smaller group
   has to continue after the full ones and not start at zero again. Also check
   the group size the driver chooses for a size without useful divisors. */
static void check(uint32_t n, uint32_t group) {
  const cl_uint4 *dst = (const cl_uint4 *)buf_data[0];
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t *v = dst[i].s;
    if (group == 0) group = v[3];
    OCL_ASSERT(v[0] == i);
    OCL_ASSERT(v[1] == i / group);
    OCL_ASSERT(v[2] == i % group);
    OCL_ASSERT(v[3] == (i / group < n / group ? group : n % group));
  }
}

static void compiler_uneven_group(void) {
  const uint32_t n = 1009;
  OCL_CALL(cl_kernel_init, "compiler_uneven_group.cl", "compiler_uneven_group", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_uint4), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);

  globals[0] = n;
  const size_t sizes[] = {64, 16, 50};
  for (uint32_t i = 0; i < 3; ++i) {
    locals[0] = sizes[i];
    OCL_NDRANGE(1);
    OCL_MAP_BUFFER(0);
    check(n, sizes[i]);
    OCL_UNMAP_BUFFER(0);
  }

  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
  OCL_FINISH();
  OCL_MAP_BUFFER(0);
  check(n, 0);
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_uneven_group)

/* The GPU begins with group 0 again in each new row: no work item may run twice */
static void compiler_uneven_group_3d(void) {
  const size_t global[] = {13, 11, 7}, local[] = {4, 3, 2}, offset[] = {5, 6, 7}, n = 13 * 11 * 7;
  std::vector<cl_uint> count(n);
  std::vector<cl_uint4> group(n);
  OCL_CALL(cl_kernel_init, "compiler_uneven_group.cl", "compiler_uneven_group_3d", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(cl_uint), count.data());
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(cl_uint4), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 3, offset, global, local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, n * sizeof(cl_uint), count.data(), 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, n * sizeof(cl_uint4), group.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; ++i) {
    OCL_ASSERT(count[i] == 1);
    OCL_ASSERT(group[i].s[0] == i % 13 / 4);
    OCL_ASSERT(group[i].s[1] == i / 13 % 11 / 3);
    OCL_ASSERT(group[i].s[2] == i / (13 * 11) / 2);
  }
}

MAKE_UTEST_FROM_FUNCTION(compiler_uneven_group_3d)

/* So many groups are launched in several parts. The program may change the arguments of the kernel before the last one */
static void runtime_large_range(void) {
  const size_t global[] = {1024, 1023, 3}, n = 1024 * 1023 * 3;
  const size_t locals[][3] = {{1, 1, 1}, {1, 1, 1}, {16, 2, 2}, {48, 5, 1}};
  std::vector<cl_uint> count(n);
  OCL_CALL(cl_kernel_from_source,
           "kernel void f(global uint *o) { atomic_inc(&o[(get_global_id(2) * get_global_size(1) + get_global_id(1)) *"
           " get_global_size(0) + get_global_id(0)]); }",
           "f", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n * sizeof(cl_uint), count.data());
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(cl_uint), NULL);
  for (cl_uint i = 0; i < 4; i++) {
    const cl_queue_properties order = i % 2 ? CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE : 0;
    const cl_queue_properties properties[] = {CL_QUEUE_PROPERTIES, order | CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, device, properties, NULL);
    cl_event start, event;
    cl_ulong times[4];
    start = clCreateUserEvent(ctx, NULL);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_CALL(clEnqueueNDRangeKernel, q, kernel, 3, NULL, global, locals[i], i % 2, i % 2 ? &start : NULL, &event);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[1]);
    OCL_CALL(clSetUserEventStatus, start, CL_COMPLETE);
    OCL_CALL(clEnqueueReadBuffer, q, buf[0], CL_TRUE, 0, n * sizeof(cl_uint), count.data(), 1, &event, NULL);
    for (size_t j = 0; j < n; j++) OCL_ASSERT(count[j] == i + 1);
    for (cl_uint j = 0; j < 4; j++)
      OCL_CALL(clGetEventProfilingInfo, event, CL_PROFILING_COMMAND_QUEUED + j, sizeof(cl_ulong), &times[j], NULL);
    for (cl_uint j = 0; j < 3; j++) OCL_ASSERT(times[j] <= times[j + 1]);
    OCL_CALL(clReleaseEvent, start);
    OCL_CALL(clReleaseEvent, event);
    OCL_CALL(clReleaseCommandQueue, q);
  }
}

MAKE_UTEST_FROM_FUNCTION(runtime_large_range)

/* 17 more items make a second, short part. The time of the command must not be the one of this part only */
static void runtime_time_of_parts(void) {
  const cl_queue_properties properties[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
  const size_t local = 64;
  cl_ulong times[2];
  OCL_CALL(cl_kernel_from_source,
           "kernel void f(global uint *o) { uint x = get_global_id(0); for (int i = 0; i < 2000; i++) x = x * 5 + 1;"
           " o[get_global_id(0) & 1023] = x; }",
           "f", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  cl_command_queue q = clCreateCommandQueueWithProperties(ctx, device, properties, NULL);
  for (size_t i = 0; i < 2; i++) {
    const size_t global = 64 * 5000 + i * 17;
    cl_event event;
    cl_ulong start, end;
    OCL_CALL(clEnqueueNDRangeKernel, q, kernel, 1, NULL, &global, &local, 0, NULL, &event);
    OCL_CALL(clWaitForEvents, 1, &event);
    OCL_CALL(clGetEventProfilingInfo, event, CL_PROFILING_COMMAND_START, sizeof(start), &start, NULL);
    OCL_CALL(clGetEventProfilingInfo, event, CL_PROFILING_COMMAND_END, sizeof(end), &end, NULL);
    times[i] = end - start;
    OCL_CALL(clReleaseEvent, event);
  }
  OCL_CALL(clReleaseCommandQueue, q);
  OCL_ASSERT(times[1] > times[0] / 4);
}

MAKE_UTEST_FROM_FUNCTION(runtime_time_of_parts)

/* A kernel that runs for a long time lets others use the GPU, also when its arguments have just made it slow */
static void runtime_long_kernel_shares_gpu(void) {
  const size_t large = 1 << 20, small = 16;
  const cl_int loops[] = {1, 10000};
  cl_event event;
  cl_int status;
  OCL_CALL(
      cl_kernel_from_source,
      "kernel void f(global uint *o, int n) { uint x = get_global_id(0); for (int i = 0; i < n; i++) x = x * 5 + 1;"
      " o[get_global_id(0) & 1023] = x; }",
      "f");
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  cl_command_queue other = clCreateCommandQueueWithProperties(ctx, device, NULL, NULL);
  for (cl_uint i = 0; i < 2; i++) {
    OCL_SET_ARG(1, sizeof(cl_int), &loops[i]);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &large, NULL, 0, NULL, &event);
    if (i == 0) {
      OCL_CALL(clWaitForEvents, 1, &event);
      OCL_CALL(clReleaseEvent, event);
    }
  }
  OCL_SET_ARG(1, sizeof(cl_int), &loops[0]);
  OCL_CALL(clEnqueueNDRangeKernel, other, kernel, 1, NULL, &small, NULL, 0, NULL, NULL);
  OCL_CALL(clFinish, other);
  OCL_CALL(clGetEventInfo, event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL);
  OCL_ASSERT(status > CL_COMPLETE);
  OCL_CALL(clWaitForEvents, 1, &event);
  OCL_CALL(clReleaseEvent, event);
  OCL_CALL(clReleaseCommandQueue, other);
}

MAKE_UTEST_FROM_FUNCTION(runtime_long_kernel_shares_gpu)

/* The thread of the queue writes the buffer after the long kernel. Later kernels must not overtake it */
static void runtime_write_after_long_kernel(void) {
  const size_t large = 1 << 20, one = 1;
  const cl_uint size = 1 << 25, last = size / sizeof(cl_uint) - 1;
  std::vector<cl_uint> data(last + 1), out(100);
  cl_event written;
  OCL_CALL(
      cl_kernel_from_source,
      "kernel void slow(global uint *o) { uint x = get_global_id(0); for (int i = 0; i < 500; i++) x = x * 5 + 1;"
      " o[get_global_id(0) & 1023] = x; }"
      "kernel void copy(global const uint *from, global uint *to, uint last) { to[get_global_id(0)] = from[last]; }",
      "slow");
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, size, data.data());
  OCL_CREATE_BUFFER(buf[2], 0, out.size() * sizeof(cl_uint), NULL);
  cl_kernel copy = clCreateKernel(program, "copy", NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_CALL(clSetKernelArg, copy, 0, sizeof(cl_mem), &buf[1]);
  OCL_CALL(clSetKernelArg, copy, 1, sizeof(cl_mem), &buf[2]);
  OCL_CALL(clSetKernelArg, copy, 2, sizeof(last), &last);
  data[last] = 7;
  /* A command without work for the GPU counted as one that was still to come */
  OCL_CALL(clEnqueueMigrateMemObjects, queue, 1, &buf[2], CL_MIGRATE_MEM_OBJECT_HOST, 0, NULL, NULL);
  OCL_CALL(clFinish, queue);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &large, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueWriteBuffer, queue, buf[1], CL_FALSE, 0, size, data.data(), 0, NULL, &written);
  for (cl_int status = CL_QUEUED; status > CL_SUBMITTED;)
    OCL_CALL(clGetEventInfo, written, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL);
  OCL_CALL(clReleaseEvent, written);
  for (size_t i = 0; i < out.size(); i++)
    OCL_CALL(clEnqueueNDRangeKernel, queue, copy, 1, &i, &one, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[2], CL_TRUE, 0, out.size() * sizeof(cl_uint), out.data(), 0, NULL, NULL);
  for (const cl_uint value : out) OCL_ASSERT(value == 7);
  OCL_CALL(clReleaseKernel, copy);
}

MAKE_UTEST_FROM_FUNCTION(runtime_write_after_long_kernel)

/* To copy an image the driver treats four pixels as one. The launches of a long kernel, which the thread of the queue
 * prepares at the same time, must not see that */
static void runtime_copy_image_of_long_kernel(void) {
  const size_t size[3] = {2048, 1024, 1}, origin[3] = {};
  const cl_image_format format = {CL_R, CL_FLOAT};
  cl_image_desc desc = {};
  std::vector<float> out(size[0] * size[1]);
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = size[0];
  desc.image_height = size[1];
  OCL_CALL(cl_kernel_from_source,
           "kernel void f(write_only image2d_t image, float value) {"
           " write_imagef(image, (int2)(get_global_id(0), get_global_id(1)), value + get_global_id(0)); }",
           "f");
  OCL_CREATE_IMAGE(buf[0], 0, &format, &desc, NULL);
  OCL_CREATE_BUFFER(buf[1], 0, out.size() * sizeof(float), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  for (int i = 1; i <= 50; i++) {
    const float value = i * 0.25f; // a new number: the driver starts with a small launch again
    OCL_SET_ARG(1, sizeof(value), &value);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 2, NULL, size, NULL, 0, NULL, NULL);
    OCL_CALL(clEnqueueCopyImageToBuffer, queue, buf[0], buf[1], origin, size, 0, 0, NULL, NULL);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, out.size() * sizeof(float), out.data(), 0, NULL, NULL);
    for (size_t j = 0; j < out.size(); j++) OCL_ASSERT(out[j] == value + j % size[0]);
  }
}

MAKE_UTEST_FROM_FUNCTION(runtime_copy_image_of_long_kernel)
