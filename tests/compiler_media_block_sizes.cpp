#include "utest.hpp"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Size {
  uint32_t rowBytes, height, num;
};
/* Rows that fill 4, 8, 16 and 32 bytes and rows with a gap behind them. Blocks as large as the vectors of all lanes,
 * smaller and larger ones */
const Size sizes[] = {{4, 2, 1},  {4, 16, 4}, {8, 4, 2},  {12, 3, 4}, {12, 9, 8}, {16, 4, 4},
                      {20, 8, 8}, {24, 2, 2}, {28, 5, 8}, {32, 1, 1}, {32, 8, 8}, {64, 8, 8}};
constexpr uint32_t rowSize = 128, rowNum = 64, x = 8, y = 5;

using Bytes = std::vector<uint8_t>;

void check(const char *type, const char *access, uint32_t typeSize, const Size &size, uint32_t lanes) {
  const uint32_t width = size.rowBytes / typeSize, elements = lanes * size.num;
  const std::string options = std::string("-DTYPE=") + type + " -DACCESS=" + access +
                              (size.num == 1 ? "" : std::to_string(size.num)) + " -DNUM=" + std::to_string(size.num) +
                              " -DWIDTH=" + std::to_string(width) + " -DHEIGHT=" + std::to_string(size.height) +
                              " -DLANES=" + std::to_string(lanes);
  const cl_image_format format = {CL_R, CL_UNSIGNED_INT8};
  const size_t zero[3] = {}, all[3] = {rowSize, rowNum, 1}, dataSize = elements * typeSize;
  const cl_int2 offset = {{int(x), int(y)}};
  cl_image_desc desc = {};
  Bytes image(rowSize * rowNum), data(dataSize), result(rowSize * rowNum);

  for (size_t i = 0; i < image.size(); i++) image[i] = i * 37 + i / 251;
  for (size_t i = 0; i < data.size(); i++) data[i] = 255 - i * 91 - i / 241;
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = rowSize;
  desc.image_height = rowNum;
  OCL_CREATE_IMAGE(buf[0], CL_MEM_COPY_HOST_PTR, &format, &desc, image.data());
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, dataSize, data.data());
  globals[0] = locals[0] = lanes;

  /* What a block of rows before the end of the data holds: the lanes of the first component, then of the second one */
  const auto inBlock = [&](uint32_t element) -> size_t {
    return (y + element / width) * rowSize + x + element % width * typeSize;
  };

  for (const char *name : {"block_write", "block_write_same", "block_read"}) {
    OCL_CALL(cl_kernel_init, "compiler_media_block_sizes.cl", name, options.c_str());
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    OCL_SET_ARG(1, sizeof(offset), &offset);
    OCL_SET_ARG(2, sizeof(cl_mem), &buf[1]);
    OCL_NDRANGE(1);

    if (!strcmp(name, "block_read")) {
      const uint32_t known = std::min(width * size.height, width > elements ? elements : elements / width * width);
      OCL_CALL(clEnqueueReadBuffer, queue, buf[1], CL_TRUE, 0, dataSize, data.data(), 0, nullptr, nullptr);
      for (uint32_t i = 0; i < known; i++)
        OCL_ASSERTM(!memcmp(&data[i * typeSize], &image[inBlock(i)], typeSize), options + " read " + std::to_string(i));
    } else {
      const bool same = !strcmp(name, "block_write_same");
      const uint32_t written = std::min(width * size.height, width > elements ? elements : elements / width * width);
      for (uint32_t i = 0; i < written; i++) memcpy(&image[inBlock(i)], &data[same ? 0 : i * typeSize], typeSize);
      OCL_CALL(clEnqueueReadImage, queue, buf[0], CL_TRUE, zero, all, 0, 0, result.data(), 0, nullptr, nullptr);
      const auto wrong = std::mismatch(image.begin(), image.end(), result.begin()).first - image.begin();
      OCL_ASSERTM(size_t(wrong) == image.size(), options + " " + name + " at " + std::to_string(wrong));
    }
  }
  for (int i = 0; i < 2; i++) {
    clReleaseMemObject(buf[i]);
    buf[i] = nullptr;
  }
}

void checkType(const char *type, const char *access, uint32_t typeSize) {
  for (const Size &size : sizes)
    if (size.rowBytes <= 32 || typeSize == 4)
      for (uint32_t lanes : {8, 16}) check(type, access, typeSize, size, lanes);
}

} // namespace

static void compiler_media_block_sizes_uc(void) { checkType("uchar", "uc", 1); }
static void compiler_media_block_sizes_us(void) { checkType("ushort", "us", 2); }
static void compiler_media_block_sizes_ui(void) { checkType("uint", "ui", 4); }
MAKE_UTEST_FROM_FUNCTION(compiler_media_block_sizes_uc)
MAKE_UTEST_FROM_FUNCTION(compiler_media_block_sizes_us)
MAKE_UTEST_FROM_FUNCTION(compiler_media_block_sizes_ui)
