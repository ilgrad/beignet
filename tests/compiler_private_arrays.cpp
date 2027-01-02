#include "utest.hpp"
#include <array>

namespace {
constexpr int size = 1000;

/* The same as in compiler_private_arrays.cl, int wraps around as unsigned */
int expected(const int *in, int id) {
  struct Item {
    int number;
    short small;
    signed char letter;
  };
  std::array<unsigned, 32> numbers;
  std::array<std::array<float, 3>, 7> points;
  std::array<int64_t, 9> longs;
  std::array<uint8_t, 24> bytes;
  std::array<Item, 5> items;
  std::array<unsigned, 16> plain;
  for (int i = 0; i < 32; i++) numbers[i] = in[i] + id;
  for (int i = 0; i < 7; i++) points[i] = {float(i), float(id), float(i * id)};
  for (int i = 0; i < 9; i++) longs[i] = (int64_t(id) << 32) + i;
  for (int i = 0; i < 24; i++) bytes[i] = uint8_t(id + i);
  for (int i = 0; i < 5; i++) items[i] = {i * id, short(i - id), static_cast<signed char>(i)};
  for (int i = 0; i < 16; i++) plain[i] = i + id;
  for (int i = 0; i < 20; i++) {
    const int at = in[(i + id) & 31];
    std::array<unsigned, 4> four;
    for (int j = 0; j < 4; j++) four[j] = numbers[4 * (at & 7) + j] + 1;
    for (int j = 0; j < 4; j++) numbers[4 * ((at + i) & 7) + j] = four[j];
    numbers[(at + id) & 31] += i;
    points[(at + id) % 7][1] += float(int(numbers[at & 31]));
    longs[(i + id) % 9] += (int64_t(at) << 30) + bytes[(at + id) % 24];
    bytes[at % 24] ^= i;
    items[at % 5].small = short(items[at % 5].small + numbers[i]);
    if ((at ^ id) & 1) items[(at + id) % 5].number -= i;
    plain[at & 15] += plain[(at + id) & 15];
  }
  unsigned sum = 0;
  for (const unsigned number : numbers) sum = sum * 31 + number;
  for (const auto &point : points) sum = sum * 31 + int(point[0]) + 3 * int(point[1]) + 5 * int(point[2]);
  for (const int64_t number : longs) sum = sum * 31 + unsigned(number) + 7 * unsigned(number >> 32);
  for (const uint8_t byte : bytes) sum = sum * 31 + byte;
  for (const Item &item : items) sum = sum * 31 + item.number + 3 * item.small + 5 * item.letter;
  for (const unsigned number : plain) sum = sum * 31 + number;
  return int(sum);
}

void check(const char *name) {
  OCL_CREATE_KERNEL_FROM_FILE("compiler_private_arrays", name);
  std::array<int, 32> in;
  for (int i = 0; i < 32; i++) in[i] = (i * 37 + 11) % 101;
  OCL_CREATE_BUFFER(buf[0], CL_MEM_COPY_HOST_PTR, sizeof(in), in.data());
  OCL_CREATE_BUFFER(buf[1], 0, size * sizeof(int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = size;
  OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, NULL, globals, NULL, 0, NULL, NULL);
  OCL_MAP_BUFFER(1);
  for (int id = 0; id < size; id++) OCL_ASSERT(((int *)buf_data[1])[id] == expected(in.data(), id));
  OCL_UNMAP_BUFFER(1);
}
} // namespace

static void compiler_private_arrays(void) { check("compiler_private_arrays"); }
MAKE_UTEST_FROM_FUNCTION(compiler_private_arrays)

static void compiler_private_arrays_simd8(void) { check("private_arrays_8"); }
MAKE_UTEST_FROM_FUNCTION(compiler_private_arrays_simd8)
