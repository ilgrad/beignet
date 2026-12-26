#include <string.h>
#include "utest.hpp"

static cl_mem new_image(cl_mem_object_type type, cl_channel_order order, cl_channel_type data, size_t w, size_t h,
                        size_t n, cl_mem buffer = NULL) {
  cl_image_format format;
  cl_image_desc desc;
  cl_int err;
  memset(&desc, 0, sizeof(desc));
  format.image_channel_order = order;
  format.image_channel_data_type = data;
  desc.image_type = type;
  desc.image_width = w;
  desc.image_height = h;
  desc.image_depth = type == CL_MEM_OBJECT_IMAGE3D ? n : 1;
  desc.image_array_size = n;
  desc.buffer = buffer;
  cl_mem im = clCreateImage(ctx, CL_MEM_READ_WRITE, &format, &desc, NULL, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  return im;
}

static void image_const_sampler_clamp(void) {
  const size_t w = 11, h = 7, W = w + 2, H = h + 2;
  const size_t origin[3] = {0, 0, 0}, region[3] = {w, h, 1};
  int32_t src[h][w];
  for (size_t y = 0; y < h; ++y)
    for (size_t x = 0; x < w; ++x) src[y][x] = 1000 * y + x + 1;

  OCL_CREATE_KERNEL_FROM_FILE("image_edge_cases", "image_const_sampler");
  buf[0] = new_image(CL_MEM_OBJECT_IMAGE2D, CL_R, CL_SIGNED_INT32, w, h, 1);
  OCL_CREATE_BUFFER(buf[1], 0, W * H * 2 * sizeof(int32_t), NULL);
  OCL_ASSERT(clEnqueueWriteImage(queue, buf[0], CL_TRUE, origin, region, 0, 0, src, 0, NULL, NULL) == CL_SUCCESS);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = W;
  globals[1] = H;
  locals[0] = locals[1] = 1;
  OCL_NDRANGE(2);
  OCL_MAP_BUFFER(1);
  for (size_t y = 0; y < H; ++y)
    for (size_t x = 0; x < W; ++x) {
      const int32_t expected = x && y && x <= w && y <= h ? src[y - 1][x - 1] : 0;
      OCL_ASSERT(((int32_t *)buf_data[1])[2 * (y * W + x)] == expected);
      OCL_ASSERT(((int32_t *)buf_data[1])[2 * (y * W + x) + 1] == expected);
    }
  OCL_UNMAP_BUFFER(1);
}

static void image_clamp_below_zero(void) {
  const size_t origin[3] = {0, 0, 0}, region[3] = {4, 1, 1};
  const float src[4] = {1, 2, 3, 4};
  cl_int err;

  OCL_CREATE_KERNEL_FROM_FILE("image_edge_cases", "image_below_zero");
  buf[0] = new_image(CL_MEM_OBJECT_IMAGE2D, CL_R, CL_FLOAT, 4, 1, 1);
  OCL_CREATE_BUFFER(buf[1], 0, 32 * sizeof(float), NULL);
  OCL_ASSERT(clEnqueueWriteImage(queue, buf[0], CL_TRUE, origin, region, 0, 0, src, 0, NULL, NULL) == CL_SUCCESS);
  cl_sampler sampler = clCreateSampler(ctx, CL_FALSE, CL_ADDRESS_CLAMP, CL_FILTER_NEAREST, &err);
  OCL_ASSERT(err == CL_SUCCESS);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_sampler), &sampler);
  OCL_SET_ARG(2, sizeof(cl_mem), &buf[1]);
  globals[0] = 32;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(1);
  for (int i = 0; i < 32; ++i) OCL_ASSERT(((float *)buf_data[1])[i] == 0.f);
  OCL_UNMAP_BUFFER(1);
  clReleaseSampler(sampler);
}

/* The image has an odd size, or it is a small part of a big buffer. */
static void image_1D_buffer_width(void) {
  const size_t sizes[3][2] = {{37, 37}, {5, 200000}, {60007, 200000}};
  OCL_CREATE_KERNEL_FROM_FILE("image_edge_cases", "image_buffer_width");
  for (int t = 0; t < 3; ++t) {
    const size_t w = sizes[t][0], n = sizes[t][1];
    std::vector<int8_t> src(n);
    for (size_t i = 0; i < n; ++i) src[i] = i * 7;
    OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, n, &src[0]);
    OCL_CREATE_BUFFER(buf[1], 0, 2 * sizeof(int32_t), NULL);
    cl_mem im = new_image(CL_MEM_OBJECT_IMAGE1D_BUFFER, CL_R, CL_SIGNED_INT8, w, 0, 0, buf[0]);
    size_t width = 0;
    OCL_ASSERT(clGetImageInfo(im, CL_IMAGE_WIDTH, sizeof(width), &width, NULL) == CL_SUCCESS);
    OCL_ASSERT(width == w);
    OCL_SET_ARG(0, sizeof(cl_mem), &im);
    OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
    globals[0] = locals[0] = 1;
    OCL_NDRANGE(1);
    OCL_MAP_BUFFER(1);
    OCL_ASSERT(((int32_t *)buf_data[1])[0] == (int32_t)w);
    OCL_ASSERT(((int32_t *)buf_data[1])[1] == src[w - 1]);
    OCL_UNMAP_BUFFER(1);
    clReleaseMemObject(im);
    clReleaseMemObject(buf[0]);
    clReleaseMemObject(buf[1]);
    buf[0] = buf[1] = NULL;
  }
}

/* Image -> buffer -> another image for all types of images */
static void image_copy_all_types(void) {
  const cl_mem_object_type types[] = {CL_MEM_OBJECT_IMAGE1D, CL_MEM_OBJECT_IMAGE1D_ARRAY, CL_MEM_OBJECT_IMAGE2D,
                                      CL_MEM_OBJECT_IMAGE2D_ARRAY, CL_MEM_OBJECT_IMAGE3D};
  const size_t w = 13, h = 5, n = 3, origin[3] = {0, 0, 0};
  for (cl_mem_object_type type : types) {
    size_t region[3] = {w, 1, 1}, part[3] = {w, 1, 1}, from[3] = {0, 0, 0};
    if (type == CL_MEM_OBJECT_IMAGE1D_ARRAY)
      region[1] = n;
    else if (type != CL_MEM_OBJECT_IMAGE1D)
      region[1] = h, part[1] = h;
    if (type == CL_MEM_OBJECT_IMAGE2D_ARRAY || type == CL_MEM_OBJECT_IMAGE3D) region[2] = n;
    const size_t size = region[0] * region[1] * region[2];
    std::vector<uint32_t> src(size), dst(size, 0);
    for (size_t i = 0; i < size; ++i) src[i] = i * 0x01020305u + 7;
    cl_mem a = new_image(type, CL_RGBA, CL_UNORM_INT8, w, h, n), b = new_image(type, CL_RGBA, CL_UNORM_INT8, w, h, n);
    cl_int err;
    cl_mem tmp = clCreateBuffer(ctx, 0, size * 4 + 4, NULL, &err);
    OCL_ASSERT(err == CL_SUCCESS);
    OCL_ASSERT(clEnqueueWriteImage(queue, a, CL_TRUE, origin, region, 0, 0, &src[0], 0, NULL, NULL) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueCopyImageToBuffer(queue, a, tmp, origin, region, 4, 0, NULL, NULL) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueCopyBufferToImage(queue, tmp, b, 4, origin, region, 0, NULL, NULL) == CL_SUCCESS);
    OCL_ASSERT(clEnqueueReadImage(queue, b, CL_TRUE, origin, region, 0, 0, &dst[0], 0, NULL, NULL) == CL_SUCCESS);
    OCL_ASSERT(src == dst);
    /* the last row, layer or slice as an image without layers */
    if (type != CL_MEM_OBJECT_IMAGE1D && type != CL_MEM_OBJECT_IMAGE2D) {
      cl_mem c = new_image(type == CL_MEM_OBJECT_IMAGE1D_ARRAY ? CL_MEM_OBJECT_IMAGE1D : CL_MEM_OBJECT_IMAGE2D, CL_RGBA,
                           CL_UNORM_INT8, w, h, 1);
      const size_t count = part[0] * part[1];
      from[type == CL_MEM_OBJECT_IMAGE1D_ARRAY ? 1 : 2] = n - 1;
      std::vector<uint32_t> layer(count, 0);
      OCL_ASSERT(clEnqueueCopyImage(queue, a, c, from, origin, part, 0, NULL, NULL) == CL_SUCCESS);
      OCL_ASSERT(clEnqueueReadImage(queue, c, CL_TRUE, origin, part, 0, 0, &layer[0], 0, NULL, NULL) == CL_SUCCESS);
      OCL_ASSERT(layer == std::vector<uint32_t>(src.end() - count, src.end()));
      clReleaseMemObject(c);
    }
    clReleaseMemObject(a);
    clReleaseMemObject(b);
    clReleaseMemObject(tmp);
  }
}

MAKE_UTEST_FROM_FUNCTION(image_const_sampler_clamp)
MAKE_UTEST_FROM_FUNCTION(image_clamp_below_zero)
MAKE_UTEST_FROM_FUNCTION(image_1D_buffer_width)
MAKE_UTEST_FROM_FUNCTION(image_copy_all_types)
