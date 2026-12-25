#include "utest_helper.hpp"

static void compiler_int64_division(void)
{
  std::vector<uint64_t> edge;
  for (int k = 0; k < 64; k += (k < 20 || k > 44 ? 6 : 1))
    for (int d = -1; d <= 1; ++d)
      edge.push_back((1ull << k) + d);
  for (uint64_t x : {3ull, 7ull, 10ull, 0xffffffff00000000ull, 0x8000000000000001ull, 0x7fffffffffffffffull, 0xfffffffffffffffeull,
                     0x123456789abcdefull, 0xfedcba9876543210ull, 0x00000001fffffffeull, 0xaaaaaaaaaaaaaaaaull, 1000000007ull})
    edge.push_back(x);
  std::vector<uint64_t> src;
  for (uint64_t a : edge)
    for (uint64_t b : edge)
      if (b != 0 && !(a == 1ull << 63 && b == ~0ull)) {
        src.push_back(a);
        src.push_back(b);
      }
  while (src.size() % 32)
    src.push_back(src.size());
  const size_t n = src.size() / 2;

  OCL_CREATE_KERNEL("compiler_int64_division");
  OCL_CREATE_BUFFER(buf[0], 0, 12 * n * sizeof(uint64_t), NULL);
  OCL_CREATE_BUFFER(buf[1], CL_MEM_COPY_HOST_PTR, 2 * n * sizeof(uint64_t), &src[0]);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = n;
  locals[0] = 16;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t a = src[2 * i], b = src[2 * i + 1];
    const int64_t sa = a, sb = b;
    const uint64_t *d = (uint64_t *)buf_data[0] + 12 * i;
    OCL_ASSERT(d[0] == a / b);
    OCL_ASSERT(d[1] == a % b);
    OCL_ASSERT(d[2] == (uint64_t)(sa / sb));
    OCL_ASSERT(d[3] == (uint64_t)(sa % sb));
    OCL_ASSERT(d[4] == a / 1000000007ull);
    OCL_ASSERT(d[5] == (uint64_t)(sa % 1000));
    OCL_ASSERT(d[6] == (a >> 32) / ((b & 0xffff) + 1));
    OCL_ASSERT(d[7] == (a & 0xffffffffull) * (b & 0xffffffffull));
    OCL_ASSERT(d[8] == (uint64_t)((int64_t)(int32_t)a * (int32_t)b));
    OCL_ASSERT(d[9] == ((a << 7) ^ (a >> 33) ^ (uint64_t)(sa >> 40)));
    OCL_ASSERT(d[10] == (a << 32) + (b >> 32) - (a >> 5));
    OCL_ASSERT(d[11] == a * b);
  }
  OCL_UNMAP_BUFFER(0);
}

MAKE_UTEST_FROM_FUNCTION(compiler_int64_division);
