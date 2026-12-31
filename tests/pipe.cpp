/* Pipes: queues of packets that one kernel writes and another one reads */
#include "utest.hpp"

#include <algorithm>

static cl_kernel make_kernel(const char *name) {
  cl_int status;
  cl_kernel result = clCreateKernel(program, name, &status);
  OCL_ASSERT(status == CL_SUCCESS);
  return result;
}

static cl_mem make_pipe(size_t packet_size, cl_uint packets) {
  cl_int status;
  cl_mem pipe = clCreatePipe(ctx, 0, packet_size, packets, NULL, &status);
  OCL_ASSERT(status == CL_SUCCESS);
  return pipe;
}

static void run(cl_kernel k, size_t n, size_t local, cl_mem first, cl_mem second) {
  OCL_CALL(clSetKernelArg, k, 0, sizeof(cl_mem), &first);
  OCL_CALL(clSetKernelArg, k, 1, sizeof(cl_mem), &second);
  OCL_CALL(clEnqueueNDRangeKernel, queue, k, 1, NULL, &n, &local, 0, NULL, NULL);
}

static std::vector<cl_uint> content(cl_mem mem, size_t n) {
  std::vector<cl_uint> result(n);
  OCL_CALL(clEnqueueReadBuffer, queue, mem, CL_TRUE, 0, n * sizeof(cl_uint), result.data(), 0, NULL, NULL);
  return result;
}

/* Each packet comes out once and complete, also when the pipe is full, is empty or begins at its start again */
static void test_packets(const char *type, size_t size, const char *access) {
  const std::string options =
      std::string("-cl-std=CL3.0 -DT=") + type + " -DWRITE=" + access + "_write -DREAD=" + access + "_read";
  const cl_uint packets = 1000;
  const size_t n = 768, local = 64;
  OCL_CALL(cl_kernel_from_source, R"(
#define SINGLE(ACTION, P, VALUE) \
  int one_##ACTION(ACTION##_only pipe T p, private T *value) { return ACTION##_pipe(p, value); } \
  int item_##ACTION(ACTION##_only pipe T p, private T *value) { \
    reserve_id_t id = reserve_##ACTION##_pipe(p, 1); \
    if (!is_valid_reserve_id(id)) return -1; \
    int result = ACTION##_pipe(p, id, 0, value); \
    commit_##ACTION##_pipe(p, id); \
    return result; \
  } \
  int sub_##ACTION(ACTION##_only pipe T p, private T *value) { \
    reserve_id_t id = sub_group_reserve_##ACTION##_pipe(p, get_sub_group_size()); \
    if (!is_valid_reserve_id(id)) return -1; \
    int result = ACTION##_pipe(p, id, get_sub_group_local_id(), value); \
    sub_group_commit_##ACTION##_pipe(p, id); \
    return result; \
  } \
  int group_##ACTION(ACTION##_only pipe T p, private T *value) { \
    reserve_id_t id = work_group_reserve_##ACTION##_pipe(p, get_local_size(0)); \
    if (!is_valid_reserve_id(id)) return -1; \
    int result = ACTION##_pipe(p, id, get_local_size(0) - 1 - get_local_id(0), value); \
    work_group_commit_##ACTION##_pipe(p, id); \
    return result; \
  }
SINGLE(read, p, value)
SINGLE(write, p, value)

/* A packet holds its number and bytes that follow from it */
#define BYTES (sizeof(T) < 4 ? sizeof(T) : 4)
void fill(T *packet, uint number) {
  uchar *bytes = (uchar *)packet;
  for (uint i = 0; i < sizeof(T); i++) bytes[i] = i < 4 ? number >> (8 * i) : number * 7 + i;
}
kernel void put(write_only pipe T p, global uint *result) {
  uint i = get_global_id(0);
  T packet;
  fill(&packet, i + 1);
  result[i] = WRITE(p, &packet) == 0;
}
kernel void get(read_only pipe T p, global uint *result) {
  T packet, expected;
  uint number = 0;
  if (READ(p, &packet) == 0) {
    uchar *bytes = (uchar *)&packet, *wanted = (uchar *)&expected;
    for (uint i = 0; i < BYTES; i++) number |= (uint)bytes[i] << (8 * i);
    fill(&expected, number);
    for (uint i = 0; i < sizeof(T); i++)
      if (bytes[i] != wanted[i]) number = 0xbad;
  }
  result[get_global_id(0)] = number;
}
kernel void count(read_only pipe T p, global uint *result) {
  result[0] = get_pipe_num_packets(p);
  result[1] = get_pipe_max_packets(p);
}
)",
           "put", options.c_str());
  cl_mem pipe = make_pipe(size, packets);
  cl_kernel get = make_kernel("get"), count = make_kernel("count");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_uint), NULL);

  const bool in_groups = access[0] == 's' || access[0] == 'g';
  const cl_uint mask = size == 1 ? 0xff : size == 2 ? 0xffff : ~0u;
  std::vector<cl_uint> inside; /* all numbers in the pipe */
  for (int round = 0; round < 7; round++) {
    /* Two writes for one read or the other way round, so the pipe gets full and empty */
    for (int i = 0; i < (round % 4 < 2 ? 2 : 1); i++) {
      const size_t space = packets - inside.size();
      run(kernel, n, local, pipe, buf[0]);
      const std::vector<cl_uint> done = content(buf[0], n);
      const size_t successes = std::count(done.begin(), done.end(), 1u);
      OCL_ASSERT(in_groups ? successes <= space && successes + 64 > std::min(n, space)
                           : successes == std::min(n, space));
      for (cl_uint j = 0; j < n; j++)
        if (done[j]) inside.push_back((j + 1) & mask);
    }
    run(count, 1, 1, pipe, buf[0]);
    OCL_ASSERT(content(buf[0], 2) == (std::vector<cl_uint>{cl_uint(inside.size()), packets}));
    for (int i = 0; i < (round % 4 < 2 ? 1 : 2); i++) {
      const size_t filled = inside.size();
      run(get, n, local, pipe, buf[0]);
      size_t successes = 0;
      for (const cl_uint number : content(buf[0], n))
        if (number || size == 1) { /* the number 256 is 0 in one byte */
          const auto place = std::find(inside.begin(), inside.end(), number);
          if (size == 1 && place == inside.end()) continue;
          OCL_ASSERT(place != inside.end());
          inside.erase(place);
          successes++;
        }
      if (size != 1)
        OCL_ASSERT(in_groups ? successes <= filled && successes + 64 > std::min(n, filled)
                             : successes == std::min(n, filled));
      else {
        run(count, 1, 1, pipe, buf[0]);
        OCL_ASSERT(content(buf[0], 1)[0] == filled - std::min(n, filled));
        inside.resize(filled - std::min(n, filled));
        break;
      }
    }
    if (size == 1) break;
  }
  clReleaseKernel(get);
  clReleaseKernel(count);
  clReleaseMemObject(pipe);
}

[[maybe_unused]] static const bool added = [] {
  for (const char *access : {"one", "item", "sub", "group"})
    UTest(std::string("pipe_") + access, [=] { test_packets("uint", 4, access); });
  UTest("pipe_uchar", [] { test_packets("uchar", 1, "one"); });
  UTest("pipe_ushort3", [] { test_packets("ushort3", 8, "one"); });
  UTest("pipe_ulong4", [] { test_packets("ulong4", 32, "item"); });
  return true;
}();

static void pipe_api(void) {
  cl_int status;
  cl_uint value;
  cl_mem_object_type type;
  cl_bool supported;
  size_t size;

  OCL_CALL(clGetDeviceInfo, device, CL_DEVICE_PIPE_SUPPORT, sizeof(supported), &supported, NULL);
  OCL_CALL(clGetDeviceInfo, device, CL_DEVICE_PIPE_MAX_PACKET_SIZE, sizeof(value), &value, NULL);
  OCL_ASSERT(supported && value >= 1024);
  OCL_ASSERT(clCreatePipe(ctx, 0, 0, 1, NULL, &status) == NULL && status == CL_INVALID_PIPE_SIZE);
  OCL_ASSERT(clCreatePipe(ctx, 0, 4, 0, NULL, &status) == NULL && status == CL_INVALID_PIPE_SIZE);
  OCL_ASSERT(clCreatePipe(ctx, 0, value + 1, 1, NULL, &status) == NULL && status == CL_INVALID_PIPE_SIZE);
  OCL_ASSERT(clCreatePipe(ctx, 0, value, ~0u, NULL, &status) == NULL && status == CL_MEM_OBJECT_ALLOCATION_FAILURE);
  OCL_ASSERT(clCreatePipe(ctx, CL_MEM_READ_ONLY, 4, 1, NULL, &status) == NULL && status == CL_INVALID_VALUE);

  cl_mem pipe = make_pipe(12, 34);
  OCL_CALL(clGetPipeInfo, pipe, CL_PIPE_PACKET_SIZE, sizeof(value), &value, NULL);
  OCL_ASSERT(value == 12);
  OCL_CALL(clGetPipeInfo, pipe, CL_PIPE_MAX_PACKETS, sizeof(value), &value, NULL);
  OCL_ASSERT(value == 34);
  OCL_CALL(clGetPipeInfo, pipe, CL_PIPE_PROPERTIES, sizeof(value), &value, &size);
  OCL_ASSERT(size == 0);
  OCL_CALL(clGetMemObjectInfo, pipe, CL_MEM_TYPE, sizeof(type), &type, NULL);
  OCL_ASSERT(type == CL_MEM_OBJECT_PIPE);

  /* The host cannot see the packets, and a pipe is no buffer */
  OCL_ASSERT(clEnqueueReadBuffer(queue, pipe, CL_TRUE, 0, 4, &value, 0, NULL, NULL) == CL_INVALID_MEM_OBJECT);
  OCL_CREATE_BUFFER(buf[0], 0, 64, NULL);
  OCL_ASSERT(clGetPipeInfo(buf[0], CL_PIPE_PACKET_SIZE, sizeof(value), &value, NULL) == CL_INVALID_MEM_OBJECT);
  OCL_CALL(cl_kernel_from_source,
           "kernel void f(read_only pipe int p, global int *q) { int x = 0; read_pipe(p, &x); *q = x; }", "f",
           "-cl-std=CL3.0 -cl-kernel-arg-info");
  OCL_ASSERT(clSetKernelArg(kernel, 0, sizeof(cl_mem), &buf[0]) == CL_INVALID_MEM_OBJECT);
  OCL_ASSERT(clSetKernelArg(kernel, 1, sizeof(cl_mem), &pipe) == CL_INVALID_MEM_OBJECT);
  OCL_CALL(clSetKernelArg, kernel, 0, sizeof(cl_mem), &pipe);
  cl_kernel_arg_type_qualifier qualifier;
  OCL_CALL(clGetKernelArgInfo, kernel, 0, CL_KERNEL_ARG_TYPE_QUALIFIER, sizeof(qualifier), &qualifier, NULL);
  OCL_ASSERT(qualifier == CL_KERNEL_ARG_TYPE_PIPE);
  OCL_CALL(clEnqueueMigrateMemObjects, queue, 1, &pipe, CL_MIGRATE_MEM_OBJECT_HOST, 0, NULL, NULL);
  clReleaseMemObject(pipe);
}
MAKE_UTEST_FROM_FUNCTION(pipe_api);

/* What spirv-as makes of a kernel get(read_only pipe uint p, global uint *out):
 *   %value = OpPtrCastToGeneric %generic %out
 *   %result = OpReadPipe %uint %p %value %four %four     ; read_pipe(p, out)
 *   %max = OpGetMaxPipePackets %uint %p %four %four      ; out[1] = get_pipe_max_packets(p)
 */
static const cl_uint words[] = {
    0x7230203, 0x10400, 0x70000, 0x11,    0,       0x20011, 4,       0x20011,  6,       0x20011, 0x11,    0x20011,
    0x26,      0x3000e, 1,       2,       0x4000f, 6,       1,       0x746567, 0x20013, 2,       0x40015, 3,
    0x20,      0,       0x30026, 4,       0,       0x40020, 5,       5,        3,       0x40020, 6,       8,
    3,         0x50021, 7,       2,       4,       5,       0x4002b, 3,        8,       1,       0x4002b, 3,
    9,         4,       0x50036, 2,       1,       0,       7,       0x30037,  4,       0xa,     0x30037, 5,
    0xb,       0x200f8, 0xc,     0x40079, 6,       0xd,     0xb,     0x70112,  3,       0xe,     0xa,     0xd,
    9,         9,       0x6011c, 3,       0xf,     0xa,     9,       9,        0x50046, 5,       0x10,    0xb,
    8,         0x5003e, 0x10,    0xf,     2,       4,       0x100fd, 0x10038};

static void pipe_spirv(void) {
  OCL_CALL(cl_kernel_from_source, "kernel void put(write_only pipe uint p) { uint x = 42; write_pipe(p, &x); }", "put",
           "-cl-std=CL3.0");
  cl_mem pipe = make_pipe(4, 7);
  const size_t one = 1;
  OCL_CALL(clSetKernelArg, kernel, 0, sizeof(cl_mem), &pipe);
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, &one, NULL, 0, NULL, NULL);

  clReleaseKernel(kernel);
  clReleaseProgram(program);
  OCL_CALL2(clCreateProgramWithIL, program, ctx, words, sizeof(words));
  OCL_CALL(clBuildProgram, program, 1, &device, NULL, NULL, NULL);
  kernel = make_kernel("get");
  OCL_CREATE_BUFFER(buf[0], 0, 2 * sizeof(cl_uint), NULL);
  run(kernel, 1, 1, pipe, buf[0]);
  OCL_ASSERT((content(buf[0], 2) == std::vector<cl_uint>{42, 7}));
  clReleaseMemObject(pipe);
}
MAKE_UTEST_FROM_FUNCTION(pipe_spirv);
