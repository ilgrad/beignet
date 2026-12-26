/* Calls that used to block, to return a wrong error code or to be complete too early. */
#include "utest_helper.hpp"
#include <vector>

/* clFlush must not wait for a user event that the program sets afterwards. */
static void runtime_flush_user_event(void)
{
  cl_int err;
  const cl_uint one = 1, two = 2;
  cl_uint result = 0;
  cl_event user = clCreateUserEvent(ctx, &err), done;
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_ASSERT(clEnqueueFillBuffer(queue, buf[0], &one, 4, 0, 4096, 0, NULL, NULL) == CL_SUCCESS);
  OCL_ASSERT(clEnqueueFillBuffer(queue, buf[0], &two, 4, 0, 4096, 1, &user, &done) == CL_SUCCESS);
  OCL_ASSERT(clFlush(queue) == CL_SUCCESS);
  cl_int status;
  OCL_ASSERT(clGetEventInfo(done, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, NULL) == CL_SUCCESS);
  OCL_ASSERT(status > CL_COMPLETE);
  OCL_ASSERT(clSetUserEventStatus(user, CL_COMPLETE) == CL_SUCCESS);
  OCL_ASSERT(clWaitForEvents(1, &done) == CL_SUCCESS);
  OCL_ASSERT(clEnqueueReadBuffer(queue, buf[0], CL_TRUE, 4092, 4, &result, 0, NULL, NULL) == CL_SUCCESS);
  OCL_ASSERT(result == 2);
  clReleaseEvent(done);
  clReleaseEvent(user);
}
MAKE_UTEST_FROM_FUNCTION(runtime_flush_user_event);

/* A size that is no multiple of the group size runs in parts. In a queue without order the
   event has to cover all of them. */
static void runtime_uneven_groups_out_of_order(void)
{
  const size_t n = 4099, local = 16;
  const cl_uint zero = 0;
  cl_int err;
  cl_event filled, done;
  std::vector<cl_uint> r(n);
  OCL_CREATE_KERNEL("runtime_api_edges");
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  cl_command_queue q = clCreateCommandQueue(ctx, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  for (int k = 0; k < 5; k++) {
    OCL_ASSERT(clEnqueueFillBuffer(q, buf[0], &zero, 4, 0, n * 4, 0, NULL, &filled) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueNDRangeKernel(q, kernel, 1, NULL, &n, &local, 1, &filled, &done) == CL_SUCCESS);
    OCL_ASSERT(clWaitForEvents(1, &done) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueReadBuffer(q, buf[0], CL_TRUE, 0, n * 4, &r[0], 0, NULL, NULL) == CL_SUCCESS);
    for (size_t i = 0; i < n; i++)
      OCL_ASSERT(r[i] == i + 1);
    clReleaseEvent(filled);
    clReleaseEvent(done);
  }
  clReleaseCommandQueue(q);
}
MAKE_UTEST_FROM_FUNCTION(runtime_uneven_groups_out_of_order);

static void runtime_error_codes(void)
{
  size_t zero = 0, one = 1, big, size = 0;
  cl_int err;
  OCL_CREATE_KERNEL("runtime_api_edges");
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);

  OCL_ASSERT(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, 0, NULL, &size) == CL_SUCCESS);
  OCL_ASSERT(size == sizeof(size_t));
  OCL_ASSERT(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(big), &big, NULL) == CL_SUCCESS);
  big *= 2;
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &big, &big, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE);
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &zero, NULL, 0, NULL, NULL) == CL_INVALID_GLOBAL_WORK_SIZE);
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &one, &zero, 0, NULL, NULL) == CL_INVALID_WORK_GROUP_SIZE);

  /* overlapping copies, also through parts of the buffer */
  cl_buffer_region part = {1024, 2048};
  cl_mem sub = clCreateSubBuffer(buf[0], 0, CL_BUFFER_CREATE_TYPE_REGION, &part, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_ASSERT(clEnqueueCopyBuffer(queue, buf[0], buf[0], 0, 20, 50, 0, NULL, NULL) == CL_MEM_COPY_OVERLAP);
  OCL_ASSERT(clEnqueueCopyBuffer(queue, buf[0], sub, 1000, 0, 25, 0, NULL, NULL) == CL_MEM_COPY_OVERLAP);
  OCL_ASSERT(clEnqueueCopyBuffer(queue, buf[0], sub, 1000, 0, 24, 0, NULL, NULL) == CL_SUCCESS);
  OCL_ASSERT(clEnqueueCopyBuffer(queue, buf[0], buf[0], 0, 50, 50, 0, NULL, NULL) == CL_SUCCESS);
  OCL_ASSERT(clFinish(queue) == CL_SUCCESS);
  clReleaseMemObject(sub);

  /* a name that is too long for the file system */
  const char *src = "int x;", *text = "\n";
  std::string name(5000, 'a');
  const char *names = name.c_str();
  cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err), h = clCreateProgramWithSource(ctx, 1, &text, NULL, &err);
  OCL_ASSERT(clCompileProgram(p, 1, &device, "", 1, &h, &names, NULL, NULL) == CL_COMPILE_PROGRAM_FAILURE);
  clReleaseProgram(p);
  clReleaseProgram(h);
}
MAKE_UTEST_FROM_FUNCTION(runtime_error_codes);

/* A function that is missing must be an error, and a program must still be there for the log. */
static void runtime_link_missing_function(void)
{
  const char *src = "int missing(int x); kernel void f(global int *x) { x[0] = missing(x[1]); }";
  cl_int err;
  cl_build_status status;
  cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
  OCL_ASSERT(clCompileProgram(p, 1, &device, "", 0, NULL, NULL, NULL, NULL) == CL_SUCCESS);
  cl_program linked = clLinkProgram(ctx, 1, &device, "", 1, &p, NULL, NULL, &err);
  OCL_ASSERT(err == CL_LINK_PROGRAM_FAILURE && linked != NULL);
  OCL_ASSERT(clGetProgramBuildInfo(linked, device, CL_PROGRAM_BUILD_STATUS, sizeof(status), &status, NULL) == CL_SUCCESS);
  OCL_ASSERT(status == CL_BUILD_ERROR);
  OCL_ASSERT(clReleaseProgram(linked) == CL_SUCCESS);
  OCL_ASSERT(clReleaseProgram(p) == CL_SUCCESS);
}
MAKE_UTEST_FROM_FUNCTION(runtime_link_missing_function);
