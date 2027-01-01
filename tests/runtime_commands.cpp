#include "utest.hpp"
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>

namespace {

struct Args {
  int number;
  int *result;
  int *first, *second;
};

void set_result(void *p) {
  const Args &args = *(const Args *)p;
  *args.result = args.number;
}

void add_numbers(void *p) {
  const Args &args = *(const Args *)p;
  for (int i = 0; i < 16; i++) args.second[i] += args.first[i] + args.number;
}

/* All memory of the GPU that this process holds, in KiB. 0 if Linux does not tell */
long gpu_memory(void) {
  std::map<std::string, long> clients; /* several files can belong to one client */
  for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
    std::ifstream file(entry.path());
    std::string line, client;
    while (std::getline(file, line)) {
      if (line.starts_with("drm-client-id:")) client = line;
      if (!line.starts_with("drm-total-system0:")) continue;
      const long size = atol(line.c_str() + strlen("drm-total-system0:"));
      clients[client] = line.ends_with("MiB") ? size * 1024 : size;
    }
  }
  long sum = 0;
  for (const auto &client : clients) sum += client.second;
  return sum;
}

void CL_CALLBACK set_flag(cl_mem, void *flag) { *(volatile bool *)flag = true; }

} // namespace

/* Events and kernels must not keep the buffers that the program has released */
static void runtime_released_memory(void) {
  const size_t size = 32 << 20;
  cl_event events[10];
  cl_kernel kernels[10];
  const int value = 1;
  cl_int err;

  OCL_CREATE_KERNEL("compiler_event");
  globals[0] = 64;
  const long before = gpu_memory();
  for (int i = 0; i < 10; i++) {
    cl_mem buffer = clCreateBuffer(ctx, 0, size, nullptr, &err);
    OCL_ASSERT(err == CL_SUCCESS);
    kernels[i] = clCreateKernel(program, "compiler_event", &err);
    OCL_ASSERT(err == CL_SUCCESS);
    OCL_CALL(clSetKernelArg, kernels[i], 0, sizeof(buffer), &buffer);
    OCL_CALL(clSetKernelArg, kernels[i], 1, sizeof(value), &value);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernels[i], 1, nullptr, globals, nullptr, 0, nullptr, &events[i]);
    OCL_CALL(clReleaseMemObject, buffer);
    OCL_FINISH();
  }
  const long after = gpu_memory();
  /* The argument is gone */
  OCL_ASSERT(clEnqueueNDRangeKernel(queue, kernels[0], 1, nullptr, globals, nullptr, 0, nullptr, nullptr) ==
             CL_INVALID_KERNEL_ARGS);
  for (cl_event event : events) OCL_CALL(clReleaseEvent, event);
  for (cl_kernel k : kernels) OCL_CALL(clReleaseKernel, k);
  OCL_ASSERTM(after - before < 4 * (long)(size >> 10), "the released buffers still take memory");
}

/* A launch that has to wait keeps the buffer, also if it is memory of the processor */
static void runtime_release_before_launch(void) {
  const int value = 7;
  cl_int err;

  OCL_CREATE_KERNEL("compiler_event");
  OCL_CALL(clSetKernelArg, kernel, 1, sizeof(value), &value);
  globals[0] = 1024;
  for (cl_mem_flags flags : {CL_MEM_USE_HOST_PTR, CL_MEM_ALLOC_HOST_PTR, CL_MEM_READ_WRITE}) {
    alignas(4096) static int numbers[1024];
    volatile bool gone = false;
    cl_event done;
    memset(numbers, 0, sizeof(numbers));
    const bool is_own = flags == CL_MEM_USE_HOST_PTR;
    cl_mem buffer = clCreateBuffer(ctx, flags, sizeof(numbers), is_own ? numbers : nullptr, &err);
    OCL_ASSERT(err == CL_SUCCESS);
    OCL_CALL(clSetMemObjectDestructorCallback, buffer, set_flag, (void *)&gone);
    OCL_CALL(clSetKernelArg, kernel, 0, sizeof(buffer), &buffer);
    cl_event start = clCreateUserEvent(ctx, &err);
    OCL_ASSERT(err == CL_SUCCESS);
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, nullptr, globals, nullptr, 1, &start, &done);
    OCL_CALL(clReleaseMemObject, buffer);
    const bool too_early = gone;
    OCL_CALL(clSetUserEventStatus, start, CL_COMPLETE);
    OCL_CALL(clWaitForEvents, 1, &done);
    clReleaseEvent(start);
    clReleaseEvent(done);
    OCL_ASSERT(!too_early);
    OCL_ASSERT(gone);
    for (int i = 0; is_own && i < 1024; i++) OCL_ASSERT(numbers[i] == value);
  }
}

/* A native kernel with and without buffers. It has to wait for the commands before it */
static void runtime_native_kernel(void) {
  int result = 0, numbers[32], sums[16];
  Args args = {5, &result, nullptr, nullptr};
  cl_int err;

  OCL_ASSERT(clEnqueueNativeKernel(nullptr, set_result, &args, sizeof(args), 0, nullptr, nullptr, 0, nullptr,
                                   nullptr) == CL_INVALID_COMMAND_QUEUE);
  OCL_CALL(clEnqueueNativeKernel, queue, set_result, &args, sizeof(args), 0, nullptr, nullptr, 0, nullptr, nullptr);
  args.number = 6; /* the driver has a copy */
  OCL_FINISH();
  OCL_ASSERT(result == 5);

  for (int i = 0; i < 32; i++) numbers[i] = 100 * i;
  OCL_CREATE_BUFFER(buf[0], 0, sizeof(numbers), nullptr);
  OCL_CREATE_BUFFER(buf[1], 0, 8192, nullptr);
  OCL_CALL(clEnqueueWriteBuffer, queue, buf[1], CL_TRUE, 4096, 64, numbers + 16, 0, nullptr, nullptr);
  const cl_buffer_region part = {4096, 64};
  OCL_CALL2(clCreateSubBuffer, buf[2], buf[1], 0, CL_BUFFER_CREATE_TYPE_REGION, &part);

  cl_event start = clCreateUserEvent(ctx, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CALL(clEnqueueWriteBuffer, queue, buf[0], CL_FALSE, 0, sizeof(numbers), numbers, 1, &start, nullptr);
  const cl_mem list[] = {buf[0], buf[2]}, wrong[] = {buf[0], nullptr};
  const void *places[] = {&args.first, &args.second};
  OCL_ASSERT(clEnqueueNativeKernel(queue, add_numbers, &args, sizeof(args), 2, wrong, places, 0, nullptr, nullptr) ==
             CL_INVALID_MEM_OBJECT);
  OCL_CALL(clEnqueueNativeKernel, queue, add_numbers, &args, sizeof(args), 2, list, places, 0, nullptr, nullptr);
  OCL_CALL(clSetUserEventStatus, start, CL_COMPLETE);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[2], CL_TRUE, 0, sizeof(sums), sums, 0, nullptr, nullptr);
  clReleaseEvent(start);
  for (int i = 0; i < 16; i++) OCL_ASSERT(sums[i] == 100 * (i + 16) + 100 * i + 6);
}

/* A command keeps its buffer, the program may release it at once */
static void runtime_release_before_end(void) {
  int numbers[64], copy[64] = {};
  volatile bool gone = false;
  cl_event done;
  cl_int err;

  for (int i = 0; i < 64; i++) numbers[i] = 3 * i + 1;
  cl_mem buffer = clCreateBuffer(ctx, CL_MEM_COPY_HOST_PTR, sizeof(numbers), numbers, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CALL(clSetMemObjectDestructorCallback, buffer, set_flag, (void *)&gone);
  cl_event start = clCreateUserEvent(ctx, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CALL(clEnqueueReadBuffer, queue, buffer, CL_FALSE, 0, sizeof(copy), copy, 1, &start, &done);
  OCL_CALL(clReleaseMemObject, buffer);
  const bool too_early = gone;
  OCL_CALL(clSetUserEventStatus, start, CL_COMPLETE);
  OCL_CALL(clWaitForEvents, 1, &done);
  clReleaseEvent(start);
  clReleaseEvent(done);
  OCL_ASSERT(!too_early);
  OCL_ASSERT(gone);
  OCL_ASSERT(memcmp(numbers, copy, sizeof(numbers)) == 0);
}

/* The end of a range must not wrap around */
static void runtime_wrong_ranges(void) {
  char host[64] = {};
  const size_t zero[3] = {}, region[3] = {4, 2, 2}, far[3] = {0, 0, SIZE_MAX / 16 + 1};
  const cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
  const size_t pixels[3] = {4, 1, 1}, before[3] = {SIZE_MAX - 1, 0, 0};
  cl_image_desc desc = {};
  cl_int err;

  OCL_CREATE_BUFFER(buf[0], 0, 64, nullptr);
  OCL_CREATE_BUFFER(buf[1], 0, 64, nullptr);
  const size_t offset = SIZE_MAX - 3;
  OCL_ASSERT(clEnqueueReadBuffer(queue, buf[0], CL_TRUE, offset, 8, host, 0, nullptr, nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueWriteBuffer(queue, buf[0], CL_TRUE, offset, 8, host, 0, nullptr, nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueCopyBuffer(queue, buf[0], buf[1], offset, 0, 8, 0, nullptr, nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueFillBuffer(queue, buf[0], host, 4, offset, 8, 0, nullptr, nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueMapBuffer(queue, buf[0], CL_TRUE, CL_MAP_READ, offset, 8, 0, nullptr, nullptr, &err) == nullptr);
  OCL_ASSERT(err == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueReadBufferRect(queue, buf[0], CL_TRUE, far, zero, region, 8, 16, 0, 0, host, 0, nullptr,
                                     nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueReadBufferRect(queue, buf[0], CL_TRUE, zero, nullptr, region, 0, 0, 0, 0, host, 0, nullptr,
                                     nullptr) == CL_INVALID_VALUE);
  OCL_ASSERT(clEnqueueCopyBufferRect(queue, buf[0], buf[1], zero, far, region, 8, 16, 8, 16, 0, nullptr, nullptr) ==
             CL_INVALID_VALUE);

  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = desc.image_height = 8;
  buf[2] = clCreateImage(ctx, 0, &format, &desc, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_ASSERT(clEnqueueReadImage(queue, buf[2], CL_TRUE, before, pixels, 0, 0, host, 0, nullptr, nullptr) ==
             CL_INVALID_VALUE);
}

/* An object that uses the memory of another one */
static void runtime_object_from_object(void) {
  const cl_image_format numbers = {CL_R, CL_UNSIGNED_INT8}, video = {CL_NV12_INTEL, CL_UNORM_INT8},
                        plane = {CL_R, CL_UNORM_INT8};
  const cl_buffer_region part = {0, 128};
  cl_mem_object_type type;
  cl_image_desc desc = {};
  cl_int err;

  OCL_CREATE_BUFFER(buf[0], CL_MEM_HOST_READ_ONLY, 256, nullptr);
  desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
  desc.image_width = 256;
  desc.buffer = buf[0];
  OCL_CREATE_IMAGE(buf[1], 0, &numbers, &desc, nullptr);
  OCL_CALL(clGetMemObjectInfo, buf[1], CL_MEM_TYPE, sizeof(type), &type, nullptr);
  OCL_ASSERT(type == CL_MEM_OBJECT_IMAGE1D_BUFFER);
  OCL_ASSERT(!clCreateSubBuffer(buf[0], CL_MEM_HOST_WRITE_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &part, &err));
  OCL_ASSERT(err == CL_INVALID_VALUE);

  desc = {};
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = desc.image_height = 16;
  OCL_ASSERT(!clCreateImage(ctx, CL_MEM_READ_ONLY | CL_MEM_WRITE_ONLY, &numbers, &desc, nullptr, &err));
  OCL_ASSERT(err == CL_INVALID_VALUE);
  OCL_CREATE_IMAGE(buf[2], CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS, &video, &desc, nullptr);
  desc.image_width = desc.image_height = 0;
  desc.mem_object = buf[2];
  OCL_CREATE_IMAGE(buf[3], CL_MEM_READ_WRITE, &plane, &desc, nullptr);
}

/* A queue that the program released still runs its commands, also one that another thread starts later */
static void runtime_release_queue_before_end(void) {
  int number = 7, copy = 0;
  cl_int err;

  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(number), &number);
  cl_command_queue other = clCreateCommandQueueWithProperties(ctx, device, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  cl_event start = clCreateUserEvent(ctx, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CALL(clEnqueueReadBuffer, other, buf[0], CL_FALSE, 0, sizeof(copy), &copy, 1, &start, nullptr);
  std::thread later([start] {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    clSetUserEventStatus(start, CL_COMPLETE);
  });
  err = clReleaseCommandQueue(other);
  later.join();
  clReleaseEvent(start);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_ASSERT(copy == number);
}

/* Wrong programs in a list. A local argument of size 0 is right since OpenCL 3.1 */
static void runtime_wrong_programs(void) {
  const char *source = "kernel void f(global int *a, local int *b, int n) { a[0] = n ? b[0] : 9; }", *name = "a.h";
  const cl_program none = nullptr;
  cl_int err;

  cl_program good = clCreateProgramWithSource(ctx, 1, &source, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_ASSERT(!clLinkProgram(ctx, 1, &device, nullptr, 1, &none, nullptr, nullptr, &err));
  OCL_ASSERT(err == CL_INVALID_PROGRAM);
  OCL_ASSERT(clCompileProgram(good, 1, &device, nullptr, 1, &none, &name, nullptr, nullptr) == CL_INVALID_PROGRAM);
  OCL_CALL(clBuildProgram, good, 1, &device, nullptr, nullptr, nullptr);
  cl_kernel f = clCreateKernel(good, "f", &err);
  OCL_ASSERT(err == CL_SUCCESS);
  const cl_int zero = 0;
  const size_t one = 1;
  cl_int result = 0;
  OCL_CREATE_BUFFER(buf[0], 0, sizeof(result), nullptr);
  OCL_CALL(clSetKernelArg, f, 0, sizeof(cl_mem), &buf[0]);
  OCL_CALL(clSetKernelArg, f, 1, 0, nullptr);
  OCL_CALL(clSetKernelArg, f, 2, sizeof(zero), &zero);
  OCL_CALL(clEnqueueNDRangeKernel, queue, f, 1, nullptr, &one, nullptr, 0, nullptr, nullptr);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, sizeof(result), &result, 0, nullptr, nullptr);
  OCL_ASSERT(result == 9);
  OCL_CALL(clReleaseKernel, f);
  OCL_CALL(clReleaseProgram, good);
}

/* The programs that the driver needs itself are not references of the application */
static void runtime_context_references(void) {
  cl_uint references = 0;
  cl_int err;

  cl_context own = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  cl_command_queue other = clCreateCommandQueueWithProperties(own, device, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  cl_mem from = clCreateBuffer(own, 0, 256, nullptr, &err), to = clCreateBuffer(own, 0, 256, nullptr, &err);
  OCL_CALL(clEnqueueCopyBuffer, other, from, to, 1, 2, 99, 0, nullptr, nullptr);
  OCL_CALL(clReleaseMemObject, from);
  OCL_CALL(clReleaseMemObject, to);
  OCL_CALL(clReleaseCommandQueue, other);
  OCL_CALL(clGetContextInfo, own, CL_CONTEXT_REFERENCE_COUNT, sizeof(references), &references, nullptr);
  OCL_CALL(clReleaseContext, own);
  OCL_ASSERT(references == 1);
}

/* Threads that share the queue, the program and a buffer, each with its own numbers */
static void runtime_threads(void) {
  const char *source = "kernel void add(global int *a, global const int *b, int n) {"
                       "  size_t i = get_global_id(0); a[i] += b[i & 63] + n; }";
  constexpr int size = 256, threads = 4, rounds = 20;
  int shared[64];
  std::atomic<int> wrong = 0;
  cl_int err;

  for (int i = 0; i < 64; i++) shared[i] = i * i;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(shared), shared);
  cl_program common = clCreateProgramWithSource(ctx, 1, &source, nullptr, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_CALL(clBuildProgram, common, 1, &device, nullptr, nullptr, nullptr);

  const auto work = [&](int thread) {
    cl_int err[4] = {};
    int numbers[size], result[size + 1] = {};
    cl_command_queue own = clCreateCommandQueueWithProperties(ctx, device, nullptr, &err[0]);
    cl_program program = clCreateProgramWithSource(ctx, 1, &source, nullptr, &err[1]);
    if (err[0] || err[1] || clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr)) return (void)wrong++;
    for (int round = 0; round < rounds; round++) {
      cl_command_queue q = round & 1 ? own : queue;
      const size_t global = size;
      const int n = 1000 * thread + round;
      for (int i = 0; i < size; i++) numbers[i] = n - i;
      cl_kernel f = clCreateKernel(round & 2 ? program : common, "add", &err[0]);
      cl_mem a = clCreateBuffer(ctx, 0, sizeof(numbers), nullptr, &err[1]);
      cl_mem b = clCreateBuffer(ctx, 0, sizeof(result), nullptr, &err[2]);
      cl_event start = clCreateUserEvent(ctx, &err[3]), done = nullptr;
      if (err[0] || err[1] || err[2] || err[3]) return (void)wrong++;
      int bad = clEnqueueWriteBuffer(q, a, CL_FALSE, 0, sizeof(numbers), numbers, 0, nullptr, nullptr);
      bad |= clSetKernelArg(f, 0, sizeof(a), &a) | clSetKernelArg(f, 1, sizeof(buf[0]), &buf[0]);
      bad |= clSetKernelArg(f, 2, sizeof(n), &n);
      bad |= clEnqueueNDRangeKernel(q, f, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
      bad |= clFinish(q);
      bad |= clEnqueueCopyBuffer(own, a, b, 0, 1, sizeof(numbers), 1, &start, &done);
      bad |= clFlush(own) | clSetUserEventStatus(start, CL_COMPLETE);
      void *map = clEnqueueMapBuffer(q, buf[0], CL_TRUE, CL_MAP_READ, 0, sizeof(shared), 0, nullptr, nullptr, &err[0]);
      bad |= err[0] || memcmp(map, shared, sizeof(shared));
      bad |= clEnqueueUnmapMemObject(q, buf[0], map, 0, nullptr, nullptr);
      bad |= clEnqueueReadBuffer(q, b, CL_TRUE, 1, sizeof(numbers), result, 1, &done, nullptr);
      for (int i = 0; i < size; i++) bad |= result[i] != numbers[i] + shared[i & 63] + n;
      bad |= clReleaseEvent(start) | clReleaseEvent(done) | clReleaseKernel(f);
      bad |= clReleaseMemObject(a) | clReleaseMemObject(b);
      if (bad) wrong++;
    }
    clReleaseProgram(program);
    clReleaseCommandQueue(own);
  };
  std::vector<std::thread> list;
  for (int i = 0; i < threads; i++) list.emplace_back(work, i);
  for (std::thread &thread : list) thread.join();
  clReleaseProgram(common);
  OCL_ASSERT(wrong == 0);
}

MAKE_UTEST_FROM_FUNCTION(runtime_context_references)
MAKE_UTEST_FROM_FUNCTION(runtime_native_kernel)
MAKE_UTEST_FROM_FUNCTION(runtime_object_from_object)
MAKE_UTEST_FROM_FUNCTION(runtime_release_before_end)
MAKE_UTEST_FROM_FUNCTION(runtime_release_before_launch)
MAKE_UTEST_FROM_FUNCTION(runtime_release_queue_before_end)
MAKE_UTEST_FROM_FUNCTION(runtime_released_memory)
MAKE_UTEST_FROM_FUNCTION(runtime_threads)
MAKE_UTEST_FROM_FUNCTION(runtime_wrong_programs)
MAKE_UTEST_FROM_FUNCTION(runtime_wrong_ranges)
