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
kernel void test(global const T *in, global result *out, uint from) {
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
  out[i].reduce[0] = add[0]; out[i].inclusive[0] = add[1]; out[i].exclusive[0] = add[2];
  out[i].reduce[1] = min[0]; out[i].inclusive[1] = min[1]; out[i].exclusive[1] = min[2];
  out[i].reduce[2] = max[0]; out[i].inclusive[2] = max[1]; out[i].exclusive[2] = max[2];
})";

template <typename T> static T combine(int op, T a, T b) {
  return op == 0 ? T(a + b) : op == 1 ? std::min(a, b) : std::max(a, b);
}

template <typename T> static void test(const std::string &type, bool sub_group, const std::string &function) {
  const size_t n = 16 * 8;
  const std::string options = "-DT=" + type + " -DFN(x)=" + function + "##x" + (sub_group ? " -DSUB_GROUP" : "");
  using Limits = std::numeric_limits<T>;
  const T low = Limits::has_infinity ? -Limits::infinity() : Limits::lowest();
  const T high = Limits::has_infinity ? Limits::infinity() : Limits::max();

  OCL_CALL(cl_kernel_from_source, source, "test", options.c_str());
  globals[0] = 16;
  globals[1] = 8;
  locals[0] = 8;
  locals[1] = 4;
  OCL_CREATE_BUFFER(buf[0], 0, n * sizeof(T), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, n * sizeof(Result<T>), NULL);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);

  for (cl_uint from = 0; from < 8; from++) {
    std::vector<T> in(n);
    for (T &x : in) /* whole numbers: the order of the additions does not matter for float */
      x = T(rand() % 20000 - (Limits::is_signed ? 10000 : 0));
    OCL_CALL(clEnqueueWriteBuffer, queue, buf[0], CL_TRUE, 0, n * sizeof(T), in.data(), 0, NULL, NULL);
    OCL_SET_ARG(2, sizeof(from), &from);
    OCL_NDRANGE(2);
    OCL_MAP_BUFFER(1);
    const Result<T> *out = (const Result<T> *)buf_data[1];

    for (size_t i = 0; i < n; i++) {
      T reduce[3] = {0, high, low}, exclusive[3] = {0, high, low};
      const cl_int source_id = sub_group ? from : 8 + from;
      for (size_t j = 0; j < n; j++) {
        if (out[j].group != out[i].group) continue;
        for (int op = 0; op < 3; op++) {
          reduce[op] = combine(op, reduce[op], in[j]);
          if (out[j].local_id < out[i].local_id) exclusive[op] = combine(op, exclusive[op], in[j]);
        }
        if (out[j].local_id == source_id) OCL_ASSERT(out[i].broadcast == in[j]);
      }
      for (int op = 0; op < 3; op++) {
        OCL_ASSERT(out[i].reduce[op] == reduce[op]);
        OCL_ASSERT(out[i].inclusive[op] == combine(op, exclusive[op], in[i]));
        OCL_ASSERT(out[i].exclusive[op] == exclusive[op]);
      }
    }
    OCL_UNMAP_BUFFER(1);
  }
}

template <typename T>
static void add(const std::string &type, bool work_group, const std::string &sub_group = "sub_group_") {
  if (work_group) UTest("work_group_" + type, [=] { test<T>(type, false, "work_group_"); });
  UTest("sub_group_" + type, [=] { test<T>(type, true, sub_group); });
}

[[maybe_unused]] static const bool added = [] {
  add<cl_int>("int", true);
  add<cl_uint>("uint", true);
  add<cl_float>("float", true);
  add<cl_short>("short", false, "intel_sub_group_");
  add<cl_ushort>("ushort", false, "intel_sub_group_");
  return true;
}();
