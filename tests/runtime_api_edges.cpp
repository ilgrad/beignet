/* Calls that used to block, to return a wrong error code or to be complete too early. */
#include "utest.hpp"
#include <vector>

/* clFlush must not wait for a user event that the program sets afterwards. */
static void runtime_flush_user_event(void) {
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
MAKE_UTEST_FROM_FUNCTION(runtime_flush_user_event)

/* A size that is no multiple of the group size runs in parts. In a queue without order the
   event has to cover all of them. */
static void runtime_uneven_groups_out_of_order(void) {
  const size_t n = 4099, local = 16;
  const cl_uint zero = 0;
  cl_int err;
  cl_event filled, done;
  std::vector<cl_uint> r(n);
  OCL_CALL(cl_kernel_init, "runtime_api_edges.cl", "runtime_api_edges", "-cl-std=CL3.0");
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  cl_command_queue q = clCreateCommandQueue(ctx, device, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  for (int k = 0; k < 5; k++) {
    OCL_ASSERT(clEnqueueFillBuffer(q, buf[0], &zero, 4, 0, n * 4, 0, NULL, &filled) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueNDRangeKernel(q, kernel, 1, NULL, &n, &local, 1, &filled, &done) == CL_SUCCESS);
    OCL_ASSERT(clWaitForEvents(1, &done) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueReadBuffer(q, buf[0], CL_TRUE, 0, n * 4, &r[0], 0, NULL, NULL) == CL_SUCCESS);
    for (size_t i = 0; i < n; i++) OCL_ASSERT(r[i] == i + 1);
    clReleaseEvent(filled);
    clReleaseEvent(done);
  }
  clReleaseCommandQueue(q);
}
MAKE_UTEST_FROM_FUNCTION(runtime_uneven_groups_out_of_order)

static void runtime_error_codes(void) {
  size_t zero = 0, one = 1, big, size = 0;
  cl_int err;
  OCL_CREATE_KERNEL("runtime_api_edges");
  OCL_CREATE_BUFFER(buf[0], 0, 4096, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);

  OCL_ASSERT(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, 0, NULL, &size) == CL_SUCCESS);
  OCL_ASSERT(size == sizeof(size_t));
  OCL_ASSERT(clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(big), &big, NULL) ==
             CL_SUCCESS);
  big *= 2;
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &big, &big, 0, NULL, NULL) == CL_INVALID_WORK_ITEM_SIZE);
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &zero, NULL, 0, NULL, NULL) == CL_SUCCESS);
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
  cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err),
             h = clCreateProgramWithSource(ctx, 1, &text, NULL, &err);
  OCL_ASSERT(clCompileProgram(p, 1, &device, "", 1, &h, &names, NULL, NULL) == CL_COMPILE_PROGRAM_FAILURE);
  clReleaseProgram(p);
  clReleaseProgram(h);
}
MAKE_UTEST_FROM_FUNCTION(runtime_error_codes)

/* A function that is missing must be an error, and a program must still be there for the log. */
static void runtime_link_missing_function(void) {
  const char *src = "int missing(int x); kernel void f(global int *x) { x[0] = missing(x[1]); }";
  cl_int err;
  cl_build_status status;
  cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
  OCL_ASSERT(clCompileProgram(p, 1, &device, "", 0, NULL, NULL, NULL, NULL) == CL_SUCCESS);
  cl_program linked = clLinkProgram(ctx, 1, &device, "", 1, &p, NULL, NULL, &err);
  OCL_ASSERT(err == CL_LINK_PROGRAM_FAILURE && linked != NULL);
  OCL_ASSERT(clGetProgramBuildInfo(linked, device, CL_PROGRAM_BUILD_STATUS, sizeof(status), &status, NULL) ==
             CL_SUCCESS);
  OCL_ASSERT(status == CL_BUILD_ERROR);
  OCL_ASSERT(clReleaseProgram(linked) == CL_SUCCESS);
  OCL_ASSERT(clReleaseProgram(p) == CL_SUCCESS);
}
MAKE_UTEST_FROM_FUNCTION(runtime_link_missing_function)

static cl_mem sub_buffer(cl_mem buffer, size_t origin, size_t size) {
  const cl_buffer_region region = {origin, size};
  cl_mem sub;
  OCL_CALL2(clCreateSubBuffer, sub, buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region);
  return sub;
}

static const char constant_sum[] = "kernel void f(constant int *c, global int *o) { o[get_global_id(0)] = "
                                   "c[get_global_id(0)] + c[(get_global_id(0) * 7 + 3) & 63]; }";

/* Constant data may be a part of a buffer, or memory of the program at any address. */
static void runtime_constant_offsets(void) {
  const size_t n = 64;
  std::vector<cl_int> data(1024), out(n);
  alignas(4096) static char memory[8192];
  cl_int *unaligned = (cl_int *)(memory + 68);
  for (size_t i = 0; i < data.size(); i++) {
    data[i] = i * i + 5;
    unaligned[i] = 3 * i + 1;
  }
  OCL_CALL(cl_kernel_from_source, constant_sum, "f");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, data.size() * 4, data.data());
  buf[1] = sub_buffer(buf[0], 1024, n * 4);
  OCL_CREATE_BUFFER(buf[2], CL_MEM_USE_HOST_PTR, n * 4, unaligned);
  OCL_CREATE_BUFFER(buf[3], 0, n * 4, NULL);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[3]);
  for (int i = 0; i < 3; i++) {
    const cl_int *in = i == 0 ? &data[0] : i == 1 ? &data[256] : unaligned;
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[i]);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[3], CL_TRUE, 0, n * 4, out.data(), 0, NULL, NULL);
    for (size_t j = 0; j < n; j++) OCL_ASSERT(out[j] == in[j] + in[(j * 7 + 3) & 63]);
  }
}
MAKE_UTEST_FROM_FUNCTION(runtime_constant_offsets)

/* Constant data that an earlier command writes later, because it waits. */
static void runtime_constant_written_late(void) {
  const size_t n = 64;
  std::vector<cl_int> data(n, 7), out(n);
  const cl_int zero = 0;
  cl_event user;
  OCL_CALL(cl_kernel_from_source, constant_sum, "f");
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * 4, NULL);
  OCL_CALL(clEnqueueFillBuffer, queue, buf[0], &zero, 4, 0, n * 4, 0, NULL, NULL);
  OCL_FINISH();
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_CREATE_USER_EVENT(user);
  OCL_CALL(clEnqueueWriteBuffer, queue, buf[0], CL_FALSE, 0, n * 4, data.data(), 1, &user, NULL);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_SET_USER_EVENT_STATUS(user, CL_COMPLETE);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, n * 4, out.data(), 0, NULL, NULL);
  clReleaseEvent(user);
  for (cl_int x : out) OCL_ASSERT(x == 14);
}
MAKE_UTEST_FROM_FUNCTION(runtime_constant_written_late)

/* As many buffers as a kernel can have at once. */
static void runtime_many_buffers(void) {
  const cl_uint buffers = 100;
  const size_t n = 256;
  std::string source = "kernel void f(global int *o", sum;
  std::vector<cl_mem> in(buffers);
  std::vector<cl_int> out(n);
  for (cl_uint i = 0; i < buffers; i++) {
    source += ", global const int *a" + std::to_string(i);
    sum += " + a" + std::to_string(i) + "[i]";
  }
  source += ") { size_t i = get_global_id(0); o[i] = 0" + sum + "; }";
  OCL_CALL(cl_kernel_from_source, source, "f");
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  for (cl_uint i = 0; i < buffers; i++) {
    const cl_int value = i * i;
    OCL_CREATE_BUFFER(in[i], 0, n * 4, NULL);
    OCL_CALL(clEnqueueFillBuffer, queue, in[i], &value, 4, 0, n * 4, 0, NULL, NULL);
    OCL_SET_ARG(i + 1, sizeof(cl_mem), &in[i]);
  }
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, NULL, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, n * 4, out.data(), 0, NULL, NULL);
  for (cl_mem buffer : in) clReleaseMemObject(buffer);
  for (cl_int x : out) OCL_ASSERT(x == 328350);
}
MAKE_UTEST_FROM_FUNCTION(runtime_many_buffers)

static std::string program_binary(cl_program p) {
  size_t size;
  OCL_CALL(clGetProgramInfo, p, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, NULL);
  std::string binary(size, 0);
  char *data = binary.data();
  OCL_CALL(clGetProgramInfo, p, CL_PROGRAM_BINARIES, sizeof(data), &data, NULL);
  return binary;
}

/* A program that is built again has a new binary. Wrong options are an error. */
static void runtime_build_again(void) {
  const char *source = "kernel void f(global int *o) { o[0] = VALUE; }";
  const cl_int no = CL_INVALID_BUILD_OPTIONS;
  OCL_CALL2(clCreateProgramWithSource, program, ctx, 1, &source, NULL);
  OCL_CALL(clBuildProgram, program, 1, &device, "-DVALUE=12345", NULL, NULL);
  const std::string first = program_binary(program);
  size_t kernels = ~(size_t)0, size; // all bytes are written
  OCL_CALL(clGetProgramInfo, program, CL_PROGRAM_NUM_KERNELS, sizeof(kernels), &kernels, &size);
  OCL_ASSERT(kernels == 1 && size == sizeof(kernels));
  OCL_CALL(clBuildProgram, program, 1, &device, "-DVALUE=54321", NULL, NULL);
  OCL_ASSERT(program_binary(program) != first);
  OCL_CALL(clBuildProgram, program, 1, &device, "-DVALUE=12345", NULL, NULL);
  OCL_ASSERT(program_binary(program) == first); /* the compiler is deterministic */
  OCL_ASSERT(clBuildProgram(program, 1, &device, "-no-such-option", NULL, NULL) == no);
  OCL_ASSERT(clBuildProgram(program, 1, &device, "-cl-std=CL9.9", NULL, NULL) == no);
  OCL_ASSERT(clBuildProgram(program, 1, &device, "-DVALUE=(1, 2)", NULL, NULL) == no); /* "2)" is no option */
  /* CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT is not set */
  OCL_ASSERT(clBuildProgram(program, 1, &device, "-cl-fp32-correctly-rounded-divide-sqrt", NULL, NULL) == no);
  OCL_ASSERT(clBuildProgram(program, 1, &device, "", NULL, NULL) == CL_BUILD_PROGRAM_FAILURE);
}
MAKE_UTEST_FROM_FUNCTION(runtime_build_again)

/* Only kernels forbid to build a program again, other references to it do not. */
static void runtime_build_retained(void) {
  const char *source = "kernel void f(global int *o) { o[0] = 1; } kernel void g(global int *o) { o[0] = 2; }";
  cl_int err;
  cl_kernel both[2];
  const auto build = [] { return clBuildProgram(program, 1, &device, "", NULL, NULL); };
  OCL_CALL2(clCreateProgramWithSource, program, ctx, 1, &source, NULL);
  OCL_CALL(clRetainProgram, program);
  OCL_ASSERT(build() == CL_SUCCESS && build() == CL_SUCCESS);
  OCL_CALL(clReleaseProgram, program);
  OCL_CALL(clCreateKernelsInProgram, program, 2, both, NULL);
  cl_kernel copy = clCloneKernel(both[0], &err);
  OCL_ASSERT(err == CL_SUCCESS);
  for (cl_kernel k : {both[0], copy, both[1]}) {
    OCL_ASSERT(build() == CL_INVALID_OPERATION);
    OCL_ASSERT(clCompileProgram(program, 1, &device, "", 0, NULL, NULL, NULL, NULL) == CL_INVALID_OPERATION);
    OCL_CALL(clReleaseKernel, k);
  }
  OCL_ASSERT(build() == CL_SUCCESS);
}
MAKE_UTEST_FROM_FUNCTION(runtime_build_retained)

/* Groups of different sizes are an error in OpenCL C 1.2, also if the program was a binary in between. */
static void runtime_uniform_groups_in_binary(void) {
  const char *source = "kernel void f(global int *o) { o[get_global_id(0)] = get_local_size(0); }";
  const size_t n = 20, local = 16;
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  const auto run = [&](cl_program p) {
    if (kernel) clReleaseKernel(kernel);
    OCL_CALL2(clCreateKernel, kernel, p, "f");
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    return clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
  };
  const auto copy = [&](cl_program p) {
    const std::string binary = program_binary(p);
    const unsigned char *data = (const unsigned char *)binary.data();
    const size_t size = binary.size();
    cl_program result;
    OCL_CALL2(clCreateProgramWithBinary, result, ctx, 1, &device, &size, &data, NULL);
    clReleaseProgram(p);
    return result;
  };
  for (const auto &[options, expected] : {std::pair("", CL_INVALID_WORK_GROUP_SIZE),
                                          {"-cl-std=CL3.0", CL_SUCCESS},
                                          {"-cl-std=CL3.0 -cl-uniform-work-group-size", CL_INVALID_WORK_GROUP_SIZE}}) {
    cl_program built, object, linked;
    OCL_CALL2(clCreateProgramWithSource, built, ctx, 1, &source, NULL);
    OCL_CALL(clBuildProgram, built, 1, &device, options, NULL, NULL);
    OCL_ASSERT(run(built) == expected);
    built = copy(built);
    OCL_CALL(clBuildProgram, built, 1, &device, "", NULL, NULL);
    OCL_ASSERT(run(built) == expected);
    clReleaseProgram(built);

    OCL_CALL2(clCreateProgramWithSource, object, ctx, 1, &source, NULL);
    OCL_CALL(clCompileProgram, object, 1, &device, options, 0, NULL, NULL, NULL, NULL);
    object = copy(object);
    OCL_CALL2(clLinkProgram, linked, ctx, 1, &device, "", 1, &object, NULL, NULL);
    OCL_ASSERT(run(linked) == expected);
    clReleaseProgram(object);
    clReleaseProgram(linked);
  }
}
MAKE_UTEST_FROM_FUNCTION(runtime_uniform_groups_in_binary)

/* Without optimization the code is another one, its results are the same. */
static void runtime_build_without_optimization(void) {
  const char *source =
      "kernel void f(global int *o) { o[0] = 0; for (int i = 0; i < 10; i++) o[0] += o[1] * i + o[1]; }";
  std::string binary[2];
  OCL_CREATE_BUFFER(buf[0], 0, 8, NULL);
  for (int i = 0; i < 2; i++) {
    cl_int data[2] = {0, 3};
    const size_t one = 1;
    OCL_CALL(cl_kernel_from_source, source, "f", i ? "-cl-opt-disable" : "");
    binary[i] = program_binary(program);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_CALL(clEnqueueWriteBuffer, queue, buf[0], CL_TRUE, 0, 8, data, 0, NULL, NULL);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &one, NULL, 0, NULL, NULL);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, 8, data, 0, NULL, NULL);
    OCL_ASSERT(data[0] == 3 * 55);
  }
  OCL_ASSERT(binary[0] != binary[1]);
}
MAKE_UTEST_FROM_FUNCTION(runtime_build_without_optimization)

/* The argument of a reduction still has its value afterwards. */
static void compiler_group_argument(void) {
  const size_t n = 64, local = 32;
  std::vector<cl_int> out(n);
  OCL_CALL(
      cl_kernel_from_source,
      "kernel void f(global int *o) { int x = get_global_id(0), r = work_group_reduce_add(x) + sub_group_reduce_max(x);"
      " o[get_global_id(0)] = r == 0 ? -1 : x; }",
      "f");
  OCL_CREATE_BUFFER(buf[0], 0, n * 4, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &n, &local, 0, NULL, NULL);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, n * 4, out.data(), 0, NULL, NULL);
  for (size_t i = 0; i < n; i++) OCL_ASSERT(out[i] == cl_int(i));
}
MAKE_UTEST_FROM_FUNCTION(compiler_group_argument)
