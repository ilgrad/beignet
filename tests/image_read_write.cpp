/* Images that a kernel reads and writes. A read sees the writes before a fence or a barrier */
#include "utest.hpp"
#include <cmath>

static const char *source = R"(
#define FENCE atomic_work_item_fence(CLK_IMAGE_MEM_FENCE, memory_order_acq_rel, memory_scope_work_item)
kernel void test(read_write IMAGE image, global int *out) {
  int x = get_global_id(0), y = get_global_id(1), next = (x + 1) % (int)get_global_size(0);
  int right = get_image_width(image) == WIDTH;
  uint4 mask = (uint4)(255, CHANNELS == 4 ? 255 : 0, CHANNELS == 4 ? 255 : 0, 0), pixel;

  /* the pixel of this work-item */
  for (int i = 0; i < 9; i++) {
    write_imageui(image, AT(x, y), (uint4)(x + i, y + i, i, 1));
    FENCE;
    pixel = read_imageui(image, AT(x, y));
    write_imageui(image, AT(x, y), (uint4)(77, 78, 79, 1)); // must not overtake the read
    FENCE;
    right &= all(pixel.xyz == ((uint4)(x + i, y + i, i, 1) & mask).xyz);
  }

  /* the pixels of the others: they go from one work-item to the next */
  write_imageui(image, AT(x, y), (uint4)(x, y, 0, 1));
  barrier(CLK_IMAGE_MEM_FENCE);
  for (int i = 0; i < 9; i++) {
    pixel = read_imageui(image, AT(next, y));
    right &= all(pixel.xyz == ((uint4)((next + i) % WIDTH, y, i, 1) & mask).xyz);
    barrier(CLK_IMAGE_MEM_FENCE);
    write_imageui(image, AT(x, y), pixel + (uint4)(0, 0, 1, 0));
    work_group_barrier(CLK_IMAGE_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
  }
  out[y * WIDTH + x] = right;
})";

static void test(const char *type, cl_mem_object_type object, cl_channel_order order, cl_channel_type channel) {
  enum { WIDTH = 64, ROWS = 4 };
  const bool line = object == CL_MEM_OBJECT_IMAGE1D || object == CL_MEM_OBJECT_IMAGE1D_BUFFER;
  const bool has_rows = object == CL_MEM_OBJECT_IMAGE2D, layers = !line && !has_rows;
  const int rows = line ? 1 : ROWS, channels = order == CL_RGBA ? 4 : 1;
  const cl_image_format format = {order, channel};
  cl_image_desc desc = {};
  desc.image_type = object;
  desc.image_width = WIDTH;
  desc.image_height = has_rows ? ROWS : layers ? 2 : 1;
  desc.image_depth = desc.image_array_size = layers ? ROWS : 1;
  OCL_CREATE_BUFFER(buf[0], 0, WIDTH * 16, NULL);
  if (object == CL_MEM_OBJECT_IMAGE1D_BUFFER) desc.mem_object = buf[0];
  OCL_CREATE_IMAGE(buf[1], 0, &format, &desc, NULL);
  OCL_CREATE_BUFFER(buf[2], 0, WIDTH * ROWS * sizeof(int), NULL);

  const char *at = line                                    ? "x"
                   : has_rows                              ? "(int2)(x,y)"
                   : object == CL_MEM_OBJECT_IMAGE1D_ARRAY ? "(int2)(x,y)"
                                                           : "(int4)(x,1,y,0)";
  const std::string options = std::string("-cl-std=CL3.0 -DWIDTH=64 -DIMAGE=") + type + " -DAT(x,y)=" + at +
                              " -DCHANNELS=" + std::to_string(channels);
  OCL_CALL(cl_kernel_from_source, source, "test", options.c_str());
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[2]);
  globals[0] = locals[0] = WIDTH;
  globals[1] = rows;
  locals[1] = 1;
  OCL_NDRANGE(2);
  OCL_MAP_BUFFER(2);
  for (int i = 0; i < WIDTH * rows; i++) OCL_ASSERT(((int *)buf_data[2])[i] == 1);
  OCL_UNMAP_BUFFER(2);
}

[[maybe_unused]] static const bool added = [] {
  static const struct {
    const char *name;
    cl_mem_object_type type;
  } types[] = {{"image1d_t", CL_MEM_OBJECT_IMAGE1D},
               {"image1d_buffer_t", CL_MEM_OBJECT_IMAGE1D_BUFFER},
               {"image1d_array_t", CL_MEM_OBJECT_IMAGE1D_ARRAY},
               {"image2d_t", CL_MEM_OBJECT_IMAGE2D},
               {"image2d_array_t", CL_MEM_OBJECT_IMAGE2D_ARRAY},
               {"image3d_t", CL_MEM_OBJECT_IMAGE3D}};
  for (const auto &type : types) {
    UTest(std::string("read_write_") + type.name, [=] { test(type.name, type.type, CL_RGBA, CL_UNSIGNED_INT32); });
    UTest(std::string("read_write_r8_") + type.name, [=] { test(type.name, type.type, CL_R, CL_UNSIGNED_INT8); });
  }
  return true;
}();

static uint16_t half(double value) { /* exact, no small numbers */
  int exponent;
  const double part = frexp(fabs(value), &exponent);
  return value == 0 ? 0 : (value < 0) << 15 | (exponent + 14) << 10 | (int)((part * 2 - 1) * 1024);
}

/* The bits of all formats become the right numbers, also in the pixels at the end of the longest row */
static void read_write_formats(void) {
  enum { WIDTH = 8192 };
  static const char *copy = R"(
kernel void test(read_write image2d_t image, global VECTOR *out) {
  int x = get_global_id(0);
  out[x] = READ(image, (int2)(x, 0));
  WRITE(image, (int2)(x, 0), out[x].yxwz);
  atomic_work_item_fence(CLK_IMAGE_MEM_FENCE, memory_order_acq_rel, memory_scope_work_item);
  out[x + get_global_size(0)] = READ(image, (int2)(x, 0));
})";
  cl_uint count;
  OCL_CALL(clGetSupportedImageFormats, ctx, CL_MEM_KERNEL_READ_AND_WRITE, CL_MEM_OBJECT_IMAGE2D, 0, NULL, &count);
  std::vector<cl_image_format> formats(count);
  OCL_CALL(clGetSupportedImageFormats, ctx, CL_MEM_KERNEL_READ_AND_WRITE, CL_MEM_OBJECT_IMAGE2D, count, formats.data(),
           NULL);
  OCL_ASSERT(count >= 18);
  for (const cl_image_format &format : formats) {
    const cl_channel_type type = format.image_channel_data_type;
    const cl_channel_order order = format.image_channel_order;
    if (order == CL_DEPTH) continue;
    const int channels = order == CL_R ? 1 : order == CL_RG ? 2 : 4;
    const bool is_int = type >= CL_SIGNED_INT8 && type <= CL_SIGNED_INT32;
    const bool is_uint = type >= CL_UNSIGNED_INT8 && type <= CL_UNSIGNED_INT32;
    const int size =
        type == CL_SIGNED_INT8 || type == CL_UNSIGNED_INT8 || type == CL_UNORM_INT8 || type == CL_SNORM_INT8 ? 1
        : type == CL_SIGNED_INT32 || type == CL_UNSIGNED_INT32 || type == CL_FLOAT                           ? 4
                                                                                                             : 2;
    std::vector<uint8_t> data(WIDTH * channels * size);
    const auto number = [&](size_t i) -> double { /* a value that every format has */
                                                  const int value = (i * 37 + i / 256) % 128;
                                                  return is_int    ? value - 64
                                                         : is_uint ? value
                                                         : type == CL_FLOAT || type == CL_HALF_FLOAT
                                                             ? (value - 64) / 8.0
                                                             : 0;
    };
    const bool normalized = !is_int && !is_uint && type != CL_FLOAT && type != CL_HALF_FLOAT;
    const double top = type == CL_UNORM_INT8    ? 255
                       : type == CL_UNORM_INT16 ? 65535
                       : type == CL_SNORM_INT8  ? 127
                                                : 32767;
    std::vector<double> expected(WIDTH * channels);
    for (size_t i = 0; i < expected.size(); i++) {
      expected[i] = number(i);
      if (normalized) {
        const int value = (i * 37 + i / 256) % (int)(top + 1);
        expected[i] = value / top;
        memcpy(&data[i * size], &value, size);
      } else if (type == CL_FLOAT) {
        const float value = expected[i];
        memcpy(&data[i * size], &value, size);
      } else if (type == CL_HALF_FLOAT) {
        const uint16_t value = half(expected[i]);
        memcpy(&data[i * size], &value, size);
      } else {
        const int value = expected[i];
        memcpy(&data[i * size], &value, size);
      }
    }
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE2D;
    desc.image_width = WIDTH;
    desc.image_height = 1;
    OCL_CREATE_IMAGE(buf[0], CL_MEM_COPY_HOST_PTR, &format, &desc, data.data());
    OCL_CREATE_BUFFER(buf[1], 0, WIDTH * 32, NULL);
    const std::string suffix = is_int ? "i" : is_uint ? "ui" : "f";
    const std::string options = std::string("-cl-std=CL3.0 -DVECTOR=") +
                                (is_int    ? "int4"
                                 : is_uint ? "uint4"
                                           : "float4") +
                                " -DREAD=read_image" + suffix + " -DWRITE=write_image" + suffix;
    OCL_CALL(cl_kernel_from_source, copy, "test", options.c_str());
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
    globals[0] = WIDTH;
    locals[0] = 16;
    OCL_NDRANGE(1);
    OCL_MAP_BUFFER(1);
    const auto result = [&](size_t i) -> double {
      return is_int ? ((int *)buf_data[1])[i] : is_uint ? ((uint32_t *)buf_data[1])[i] : ((float *)buf_data[1])[i];
    };
    static const int swapped[] = {1, 0, 3, 2}; /* yxwz */
    for (int x = 0; x < WIDTH; x++) {
      double pixel[4] = {0, 0, 0, 1};
      for (int c = 0; c < channels; c++) pixel[order == CL_BGRA && c < 3 ? 2 - c : c] = expected[x * channels + c];
      for (int c = 0; c < 4; c++) {
        const double again = c < channels ? pixel[swapped[c]] : c == 3;
        OCL_ASSERT(fabs(result(x * 4 + c) - pixel[c]) <= 2e-7);
        OCL_ASSERT(fabs(result((WIDTH + x) * 4 + c) - again) <= 2e-7);
      }
    }
    OCL_UNMAP_BUFFER(1);
    clReleaseMemObject(buf[0]);
    clReleaseMemObject(buf[1]);
    buf[0] = buf[1] = NULL;
  }
}
MAKE_UTEST_FROM_FUNCTION(read_write_formats);

/* As many images as a kernel can have */
static void many_images(void) {
  enum { COUNT = 127 };
  std::string code = "kernel void test(global uint *sum", body;
  for (int i = 0; i < COUNT; i++) {
    code += ", read_only image2d_t i" + std::to_string(i);
    body += "x += (uint)(read_imagef(i" + std::to_string(i) + ", (int2)(0)).x * 255 + 0.5f) * " +
            std::to_string(i + 1) + ";";
  }
  code += ") { uint x = 0; " + body + " sum[get_global_id(0)] = x; }";
  OCL_CALL(cl_kernel_from_source, code, "test");
  const cl_image_format format = {CL_R, CL_UNORM_INT8};
  cl_image_desc desc = {};
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = desc.image_height = 1;
  OCL_CREATE_BUFFER(buf[0], 0, 64, NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  std::vector<cl_mem> images(COUNT);
  uint32_t sum = 0;
  for (int i = 0; i < COUNT; i++) {
    uint8_t value = i * 7;
    sum += value * (i + 1);
    OCL_CREATE_IMAGE(images[i], CL_MEM_COPY_HOST_PTR, &format, &desc, &value);
    OCL_SET_ARG(i + 1, sizeof(cl_mem), &images[i]);
  }
  globals[0] = locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (int i = 0; i < 16; i++) OCL_ASSERT(((uint32_t *)buf_data[0])[i] == sum);
  OCL_UNMAP_BUFFER(0);
  for (cl_mem image : images) clReleaseMemObject(image);
}
MAKE_UTEST_FROM_FUNCTION(many_images);

/* A barrier without a fence is a barrier too */
static void barrier_without_flags(void) {
  enum { N = 64 };
  OCL_CALL(cl_kernel_from_source, R"(
kernel void test(global int *out) {
  local int numbers[64];
  int i = get_local_id(0), sum = 0;
  numbers[i] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (volatile int wait = 0; wait < i * 16; wait++);
  numbers[i] = 1;
  barrier(0);
  for (int j = 0; j < 64; j++) sum += numbers[j];
  out[i] = sum;
})",
           "test");
  OCL_CREATE_BUFFER(buf[0], 0, N * sizeof(int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  globals[0] = locals[0] = N;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (int i = 0; i < N; i++) OCL_ASSERT(((int *)buf_data[0])[i] == N);
  OCL_UNMAP_BUFFER(0);
}
MAKE_UTEST_FROM_FUNCTION(barrier_without_flags);
