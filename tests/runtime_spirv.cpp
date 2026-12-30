#include "utest.hpp"

/* What spirv-as makes of these instructions (constants and types are left out):
 *   %twice = OpFunction %uint DontInline %function      ; x + x
 *   %main = OpFunction %void None %kernel               ; kernel void spirv(global int *a, global int *b)
 *   %difference = OpPtrDiff %uint %b %a                 ; a[0] = b - a
 *   %two = OpFunctionCall %uint %twice %in              ; a[1] = twice(*b)
 *   %result = OpExtInst %uint %cl printf %format %in    ; a[2] = printf("%d\n", *b)
 */
static const cl_uint words[] = {
    0x7230203,  0x10400, 0x70000, 0x24,       0,          0x20011, 4,       0x20011, 5,       0x20011, 6,       0x20011,
    0x27,       0x5000b, 1,       0x6e65704f, 0x732e4c43, 0x6474,  0x3000e, 1,       2,       0x6000f, 6,       2,
    0x72697073, 0x76,    3,       0x20013,    4,          0x40015, 5,       8,       0,       0x40015, 6,       0x20,
    0,          0x4002b, 6,       7,          1,          0x4002b, 6,       8,       2,       0x4002b, 6,       9,
    4,          0x4002b, 5,       0xa,        0x25,       0x4002b, 5,       0xb,     0x64,    0x4002b, 5,       0xc,
    0xa,        0x4002b, 5,       0xd,        0,          0x4001c, 0xe,     5,       9,       0x40020, 0xf,     0,
    0xe,        0x40020, 0x10,    0,          5,          0x7002c, 0xe,     0x11,    0xa,     0xb,     0xc,     0xd,
    0x5003b,    0xf,     3,       0,          0x11,       0x40020, 0x12,    5,       6,       0x50021, 0x13,    4,
    0x12,       0x12,    0x40021, 0x14,       6,          6,       0x4002b, 6,       0x15,    0,       0x50036, 6,
    0x16,       2,       0x14,    0x30037,    6,          0x17,    0x200f8, 0x18,    0x50080, 6,       0x19,    0x17,
    0x17,       0x200fe, 0x19,    0x10038,    0x50036,    4,       2,       0,       0x13,    0x30037, 0x12,    0x1a,
    0x30037,    0x12,    0x1b,    0x200f8,    0x1c,       0x50193, 6,       0x1d,    0x1b,    0x1a,    0x6003d, 6,
    0x1e,       0x1b,    2,       4,          0x50039,    6,       0x1f,    0x16,    0x1e,    0x50046, 0x12,    0x20,
    0x1a,       7,       0x50046, 0x12,       0x21,       0x1a,    8,       0x60046, 0x10,    0x22,    3,       0x15,
    0x15,       0x7000c, 6,       0x23,       1,          0xb8,    0x22,    0x1e,    0x5003e, 0x1a,    0x1d,    2,
    4,          0x5003e, 0x20,    0x1f,       2,          4,       0x5003e, 0x21,    0x23,    2,       4,       0x100fd,
    0x10038,
};

static void runtime_spirv(void) {
  cl_uint align;
  OCL_CALL(clGetDeviceInfo, device, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(align), &align, NULL);
  const cl_buffer_region part = {align / 8, sizeof(cl_int)};
  const int distance = part.origin / sizeof(cl_int);
  std::vector<cl_int> data(distance + 1, 21);
  if (program) clReleaseProgram(program);
  OCL_CALL2(clCreateProgramWithILKHR, program, ctx, words, sizeof(words));
  OCL_CALL(clBuildProgram, program, 1, &device, NULL, NULL, NULL);
  if (kernel) clReleaseKernel(kernel);
  OCL_CALL2(clCreateKernel, kernel, program, "spirv");
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, data.size() * sizeof(cl_int), data.data());
  OCL_CALL2(clCreateSubBuffer, buf[1], buf[0], 0, CL_BUFFER_CREATE_TYPE_REGION, &part);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = locals[0] = 1;
  OCL_NDRANGE(1);
  OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, 3 * sizeof(cl_int), data.data(), 0, NULL, NULL);
  OCL_ASSERT(data[0] == distance);
  OCL_ASSERT(data[1] == 42);
  OCL_ASSERT(data[2] == 0);
}

MAKE_UTEST_FROM_FUNCTION(runtime_spirv)
