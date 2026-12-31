#include "utest.hpp"

/* Images with one channel that the kernel reads and writes as a float */
static void image_depth(void) {
  enum { N = 16, LAYERS = 3 };
  const cl_image_format format = {CL_DEPTH, CL_FLOAT}, wrong_type = {CL_DEPTH, CL_UNORM_INT8};
  cl_image_desc desc = {};
  const size_t origin[3] = {}, region[3] = {N, N, 1}, corner[3] = {4, 5, 1}, block[3] = {3, 2, 1};
  float host[N * N];
  cl_int status;

  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = desc.image_height = N;
  OCL_CREATE_IMAGE(buf[0], 0, &format, &desc, nullptr);
  OCL_ASSERT(clCreateImage(ctx, 0, &wrong_type, &desc, nullptr, &status) == nullptr);
  OCL_ASSERT(status == CL_INVALID_IMAGE_FORMAT_DESCRIPTOR);
  desc.image_type = CL_MEM_OBJECT_IMAGE2D_ARRAY;
  desc.image_array_size = LAYERS;
  OCL_CREATE_IMAGE(buf[1], 0, &format, &desc, nullptr);
  desc.image_type = CL_MEM_OBJECT_IMAGE3D;
  desc.image_depth = LAYERS;
  OCL_ASSERT(clCreateImage(ctx, 0, &format, &desc, nullptr, &status) == nullptr);
  OCL_ASSERT(status == CL_IMAGE_FORMAT_NOT_SUPPORTED);

  globals[0] = globals[1] = N;
  globals[2] = LAYERS;
  locals[0] = N;
  locals[1] = locals[2] = 1;
  OCL_CREATE_KERNEL_FROM_FILE("image_depth", "write_depth");
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_NDRANGE(3);
  OCL_READ_IMAGE(buf[0], origin, region, host);
  for (int i = 0; i < N * N; i++) OCL_ASSERT(host[i] == i / 256.f);

  /* The colour is one number. A sanitizer sees if the driver reads more */
  float *colour = new float(0.75f);
  OCL_CALL(clEnqueueFillImage, queue, buf[1], colour, corner, block, 0, nullptr, nullptr);
  delete colour;

  OCL_CREATE_KERNEL_FROM_FILE("image_depth", "read_depth");
  OCL_CREATE_BUFFER(buf[2], 0, 4 * N * N * LAYERS * sizeof(float), nullptr);
  OCL_CREATE_BUFFER(buf[3], 0, 4 * sizeof(int), nullptr);
  cl_sampler sampler;
  OCL_CREATE_SAMPLER(sampler, CL_ADDRESS_CLAMP_TO_EDGE, CL_FILTER_NEAREST);
  for (int i = 0; i < 3; i++) OCL_SET_ARG(i, sizeof(cl_mem), &buf[i]);
  OCL_SET_ARG(3, sizeof(sampler), &sampler);
  OCL_SET_ARG(4, sizeof(cl_mem), &buf[3]);
  OCL_NDRANGE(3);
  clReleaseSampler(sampler);

  OCL_MAP_BUFFER(2);
  OCL_MAP_BUFFER(3);
  const float *out = (const float *)buf_data[2];
  for (int layer = 0; layer < LAYERS; layer++)
    for (int y = 0; y < N; y++)
      for (int x = 0; x < N; x++, out += 4) {
        const bool filled = layer == 1 && x >= 4 && x < 7 && y >= 5 && y < 7;
        const float value = (x + 16 * y) / 256.f, layered = filled ? 0.75f : value + layer / 256.f;
        OCL_ASSERT(out[0] == value && out[1] == layered && out[2] == layered);
        OCL_ASSERT(std::abs(out[3] - (x ? value - 0.5f / 256 : value / 2)) < 1e-3f);
      }
  const int *info = (const int *)buf_data[3];
  OCL_ASSERT(info[0] == 1 && info[1] == 1 && info[2] == 3 * N && info[3] == LAYERS);
}
MAKE_UTEST_FROM_FUNCTION(image_depth);
