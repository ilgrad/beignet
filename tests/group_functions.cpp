/* work_group_*() and sub_group_*(): broadcasts, reductions and scans */
#include "utest.hpp"

#include <algorithm>
#include <limits>

/* Every work item writes its place and the results of ten functions */
template <typename T> struct Result {
  cl_int group, local_id;
  T broadcast, reduce[3], inclusive[3], exclusive[3];
};

static const char *source = R"(
#define ALL(op) FN(reduce_##op)(x), FN(scan_inclusive_##op)(x), FN(scan_exclusive_##op)(x)
typedef struct {
  int group, local_id;
  T broadcast, reduce[3], inclusive[3], exclusive[3];
} result;
kernel void other(global int *out) {
  local int number;
  if (get_local_linear_id() == 3) number = 5;
  out[get_global_linear_id()] = work_group_reduce_add(1);
  out[get_global_linear_id()] += number;
}
kernel void test(global const T *in, global result *out, uint from) {
  local int numbers[3]; // must not share its place with the functions
  size_t me = get_local_linear_id();
  if (me < 3) numbers[me] = me + 10;
  barrier(CLK_LOCAL_MEM_FENCE);
  size_t i = get_global_id(1) * get_global_size(0) + get_global_id(0);
  T x = in[i];
  T add[3] = {ALL(add)}, min[3] = {ALL(min)}, max[3] = {ALL(max)};
  out[i].group = get_group_id(1) * get_num_groups(0) + get_group_id(0);
#ifdef SUB_GROUP
  out[i].group = out[i].group * 64 + get_sub_group_id();
  out[i].local_id = get_sub_group_local_id();
  out[i].broadcast = FN(broadcast)(x, from);
#else
  out[i].local_id = get_local_linear_id();
  out[i].broadcast = work_group_broadcast(x, from, (size_t)1);
#endif
  if (numbers[0] != 10 || numbers[1] != 11 || numbers[2] != 12) out[i].local_id = -1;
  out[i].reduce[0] = add[0]; out[i].inclusive[0] = add[1]; out[i].exclusive[0] = add[2];
  out[i].reduce[1] = min[0]; out[i].inclusive[1] = min[1]; out[i].exclusive[1] = min[2];
  out[i].reduce[2] = max[0]; out[i].inclusive[2] = max[1]; out[i].exclusive[2] = max[2];
})";

template <typename T> static T combine(int op, T a, T b) {
  return op == 0 ? T(a + b) : op == 1 ? std::min(a, b) : std::max(a, b);
}

template <typename T>
static void test(const std::string &type, bool sub_group, const std::string &function, size_t width, size_t height) {
  const size_t n = 2 * width * 2 * height;
  const std::string options = "-DT=" + type + " -DFN(x)=" + function + "##x" + (sub_group ? " -DSUB_GROUP" : "");
  using Limits = std::numeric_limits<T>;
  const T low = Limits::has_infinity ? -Limits::infinity() : Limits::lowest();
  const T high = Limits::has_infinity ? Limits::infinity() : Limits::max();

  OCL_CALL(cl_kernel_from_source, source, "test", options.c_str());
  globals[0] = 2 * width;
  globals[1] = 2 * height;
  locals[0] = width;
  locals[1] = height;
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(T), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(Result<T>), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);

  for (cl_uint from = 0; from < std::min<size_t>(width, 8); from++) {
    std::vector<T> in(n);
    for (T &x : in) /* whole numbers: the order of the additions does not matter for float */
      x = T(rand() % 20000 - (Limits::is_signed ? 10000 : 0)) * T(sizeof(T) == 8 ? 0x100000001 : 1);
    OCL_CALL(clEnqueueWriteBuffer, queue, buf[0], CL_TRUE, 0, n * sizeof(T), in.data(), 0, NULL, NULL);
    OCL_SET_ARG(2, sizeof(from), &from);
    OCL_NDRANGE(2);
    OCL_MAP_BUFFER(1);
    const Result<T> *out = (const Result<T> *)buf_data[1];

    for (size_t i = 0; i < n; i++) {
      T reduce[3] = {0, high, low}, exclusive[3] = {0, high, low};
      const cl_int source_id = sub_group ? from : width + from;
      for (size_t j = 0; j < n; j++) {
        if (out[j].group != out[i].group) continue;
        for (int op = 0; op < 3; op++) {
          reduce[op] = combine(op, reduce[op], in[j]);
          if (out[j].local_id < out[i].local_id) exclusive[op] = combine(op, exclusive[op], in[j]);
        }
        if (out[j].local_id == source_id) OCL_ASSERT(out[i].broadcast == in[j]);
      }
      for (int op = 0; op < 3; op++) {
        OCL_ASSERT(out[i].local_id >= 0);
        OCL_ASSERT(out[i].reduce[op] == reduce[op]);
        OCL_ASSERT(out[i].inclusive[op] == combine(op, exclusive[op], in[i]));
        OCL_ASSERT(out[i].exclusive[op] == exclusive[op]);
      }
    }
    OCL_UNMAP_BUFFER(1);
  }
}

template <typename T> static void add(const std::string &type, const std::string &sub_group = "sub_group_") {
  UTest("sub_group_" + type, [=] { test<T>(type, true, sub_group, 8, 4); });
}

template <typename T> static void add_both(const std::string &type) {
  add<T>(type);
  UTest("work_group_" + type, [=] { test<T>(type, false, "work_group_", 8, 4); });
  UTest("work_group_large_" + type, [=] { test<T>(type, false, "work_group_", 32, 16); });
  UTest("work_group_odd_" + type, [=] { test<T>(type, false, "work_group_", 5, 7); });
}

[[maybe_unused]] static const bool added = [] {
  add_both<cl_int>("int");
  add_both<cl_uint>("uint");
  add_both<cl_long>("long");
  add_both<cl_ulong>("ulong");
  add_both<cl_float>("float");
  add_both<cl_double>("double");
  add<cl_short>("short", "intel_sub_group_");
  add<cl_ushort>("ushort", "intel_sub_group_");
  return true;
}();

/* Equal arguments do not give equal results, and lanes that do not take part keep their values. A broadcast and a
 * shuffle of equal values give this value */
static void sub_group_some_lanes(void) {
  const size_t n = 64;
  OCL_CALL(cl_kernel_from_source, R"(
kernel void test(global int4 *out, int one) {
  int i = get_global_id(0), lane = get_sub_group_local_id();
  bool equal = sub_group_broadcast(one, 3) == one && sub_group_broadcast(one, one) == one &&
               sub_group_broadcast((long)one, 3) == one && sub_group_shuffle(one, lane ^ 1) == one;
  int4 r = (int4)(sub_group_scan_inclusive_add(1), i, i, i);
  if (lane & 1) {
    r.y = sub_group_reduce_add(one);
    r.z = sub_group_scan_exclusive_add(one);
    r.w = sub_group_scan_inclusive_max(i);
  }
  out[i] = equal ? r : -1;
})",
           "test");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(cl_int4), NULL);
  const int one = 1;
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(one), &one);
  globals[0] = locals[0] = n;
  size_t lanes;
  OCL_CALL(clGetKernelSubGroupInfoKHR, kernel, device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE_KHR, sizeof(size_t),
           locals, sizeof(lanes), &lanes, NULL);
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(0);
  for (int i = 0; i < int(n); i++) {
    const int *r = (const int *)buf_data[0] + 4 * i, lane = i % int(lanes);
    const bool in = lane & 1;
    OCL_ASSERT(r[0] == lane + 1);
    OCL_ASSERT(r[1] == (in ? int(lanes) / 2 : i));
    OCL_ASSERT(r[2] == (in ? lane / 2 : i));
    OCL_ASSERT(r[3] == i);
  }
  OCL_UNMAP_BUFFER(0);
}
MAKE_UTEST_FROM_FUNCTION(sub_group_some_lanes);

/* The two answers about a condition, true in no, in some and in all work items */
static void work_group_conditions(void) {
  const size_t n = 64;
  OCL_CALL(cl_kernel_from_source, R"(
kernel void test(global int *out, int first, int last) {
  int i = get_local_id(0);
  int condition = i >= first && i <= last;
  out[i] = work_group_any(condition) * 2 + work_group_all(condition);
})",
           "test");
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(int), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  globals[0] = locals[0] = n;
  const int ranges[][3] = {{1, 0, 0}, {40, 40, 2}, {0, 62, 2}, {1, 63, 2}, {0, 63, 3}};
  for (const auto &[first, last, expected] : ranges) {
    OCL_SET_ARG(1, sizeof(int), &first);
    OCL_SET_ARG(2, sizeof(int), &last);
    OCL_NDRANGE(1);
    OCL_MAP_BUFFER(0);
    for (size_t i = 0; i < n; i++) OCL_ASSERT(((int *)buf_data[0])[i] == expected);
    OCL_UNMAP_BUFFER(0);
  }
}
MAKE_UTEST_FROM_FUNCTION(work_group_conditions);
