#include "utest.hpp"
#include <filesystem>
#include <fstream>
#include <map>
#include <sys/stat.h>
#include <thread>

namespace fs = std::filesystem;

namespace {

/* An empty cache for one test */
class Cache {
public:
  Cache() {
    char name[] = "/tmp/utest.XXXXXX";
    OCL_ASSERT(mkdtemp(name) != nullptr);
    root = name;
    use(root / "cache");
  }
  ~Cache() {
    setenv("OCL_CACHE_DIR", old.c_str(), 1);
    fs::remove_all(root);
  }
  void use(const fs::path &directory) {
    path = directory;
    setenv("OCL_CACHE_DIR", path.c_str(), 1);
  }
  /* The programs. Another inode is another file, also with the same name */
  std::map<fs::path, ino_t> files() const {
    std::map<fs::path, ino_t> result;
    if (fs::exists(path))
      for (const auto &entry : fs::directory_iterator(path)) {
        struct stat state;
        OCL_ASSERT(entry.path().extension() != ".tmp" && stat(entry.path().c_str(), &state) == 0);
        if (entry.path().extension().empty()) result[entry.path()] = state.st_ino;
      }
    return result;
  }
  fs::path root;

private:
  fs::path path;
  std::string old = getenv("OCL_CACHE_DIR");
};

const char *const source = R"(
#warning a message
global int counter = 40;
global int *global place = &counter;
kernel __attribute__((reqd_work_group_size(1, 1, 1))) void add(global int *out, const int number, sampler_t unused) {
  constant int table[4] = {1, 2, 3, 4};
  *place += number;
  *out = counter + table[number & 3] * SCALE;
}
kernel void other(read_only image2d_t in, local float *memory) {}
)";

struct Result {
  std::string log, binary, names;
  std::vector<std::string> arguments;
  size_t group[3];
  int number;
  bool operator==(const Result &) const = default;
};

template <typename F> std::string text(F get) {
  size_t size = 0;
  OCL_ASSERT(get(0, nullptr, &size) == CL_SUCCESS);
  std::string value(size, 0);
  OCL_ASSERT(get(size, value.data(), nullptr) == CL_SUCCESS);
  return value;
}

cl_program build(const char *source, const std::string &options, cl_int expected = CL_SUCCESS) {
  cl_program built;
  OCL_CALL2(clCreateProgramWithSource, built, ctx, 1, &source, nullptr);
  OCL_ASSERT(clBuildProgram(built, 1, &device, options.c_str(), nullptr, nullptr) == expected);
  return built;
}

/* All that can be asked about the program, and what its kernel does */
Result build_and_run(const std::string &options) {
  Result result;
  cl_program built = build(source, options);
  const auto info = [&](cl_program_info name) {
    return text([&](size_t n, void *p, size_t *size) { return clGetProgramInfo(built, name, n, p, size); });
  };
  result.log = text([&](size_t n, void *p, size_t *size) {
    return clGetProgramBuildInfo(built, device, CL_PROGRAM_BUILD_LOG, n, p, size);
  });
  result.names = info(CL_PROGRAM_KERNEL_NAMES);
  result.binary.resize(*(const size_t *)info(CL_PROGRAM_BINARY_SIZES).data());
  unsigned char *binary = (unsigned char *)result.binary.data();
  OCL_CALL(clGetProgramInfo, built, CL_PROGRAM_BINARIES, sizeof(binary), &binary, nullptr);

  cl_kernel add;
  cl_mem out;
  cl_sampler sampler;
  const int number = 2;
  OCL_CALL2(clCreateKernel, add, built, "add");
  for (cl_uint i = 0; i < 3; i++)
    for (cl_kernel_arg_info name : {CL_KERNEL_ARG_NAME, CL_KERNEL_ARG_TYPE_NAME, CL_KERNEL_ARG_TYPE_QUALIFIER,
                                    CL_KERNEL_ARG_ADDRESS_QUALIFIER, CL_KERNEL_ARG_ACCESS_QUALIFIER})
      result.arguments.push_back(
          text([&](size_t n, void *p, size_t *size) { return clGetKernelArgInfo(add, i, name, n, p, size); }));
  OCL_CALL(clGetKernelWorkGroupInfo, add, device, CL_KERNEL_COMPILE_WORK_GROUP_SIZE, sizeof(result.group), result.group,
           nullptr);
  OCL_CALL2(clCreateBuffer, out, ctx, 0, sizeof(int), nullptr);
  OCL_CALL2(clCreateSampler, sampler, ctx, CL_FALSE, CL_ADDRESS_NONE, CL_FILTER_NEAREST);
  OCL_CALL(clSetKernelArg, add, 0, sizeof(out), &out);
  OCL_CALL(clSetKernelArg, add, 1, sizeof(number), &number);
  OCL_CALL(clSetKernelArg, add, 2, sizeof(sampler), &sampler);
  const size_t one = 1;
  for (int i = 0; i < 2; i++) OCL_CALL(clEnqueueNDRangeKernel, queue, add, 1, nullptr, &one, &one, 0, nullptr, nullptr);
  OCL_CALL(clEnqueueReadBuffer, queue, out, CL_TRUE, 0, sizeof(int), &result.number, 0, nullptr, nullptr);
  clReleaseSampler(sampler);
  clReleaseMemObject(out);
  clReleaseKernel(add);
  clReleaseProgram(built);
  return result;
}

/* A program from the cache is the same as a new one */
void runtime_program_cache() {
  Cache cache;
  const std::string options = "-cl-std=CL3.0 -cl-kernel-arg-info -D SCALE=10";
  const Result first = build_and_run(options);
  OCL_ASSERT(first.number == 44 + 30 && first.log.find("a message") != std::string::npos);
  const auto files = cache.files();
  OCL_ASSERT(files.size() == 1);
  OCL_ASSERT(build_and_run(options) == first);
  OCL_ASSERT(cache.files() == files);

  OCL_ASSERT(build_and_run("-cl-std=CL3.0 -cl-kernel-arg-info -D SCALE=100").number == 44 + 300);
  OCL_ASSERT(cache.files().size() == 2);
  build_and_run(options + " -cl-fast-relaxed-math");
  OCL_ASSERT(cache.files().size() == 3);
  clReleaseProgram(build("kernel void f() { error; }", "", CL_BUILD_PROGRAM_FAILURE));
  clReleaseProgram(build("#error no", "", CL_BUILD_PROGRAM_FAILURE));
  OCL_ASSERT(cache.files().size() == 3);
}

/* Damaged files are replaced, a cache that cannot be written is not used */
void runtime_program_cache_damaged() {
  Cache cache;
  const std::string options = "-cl-std=CL3.0 -cl-kernel-arg-info -D SCALE=10";
  const Result first = build_and_run(options);
  const auto [file, inode] = *cache.files().begin();
  const size_t size = fs::file_size(file);

  for (size_t position : {size_t(0), size / 2, size - 1}) {
    const auto before = cache.files();
    std::fstream data(file, std::ios::in | std::ios::out | std::ios::binary);
    data.seekg(position);
    const char byte = data.get();
    data.seekp(position);
    data.put(byte ^ 1);
    data.close();
    OCL_ASSERT(build_and_run(options) == first);
    OCL_ASSERT(cache.files().size() == 1 && cache.files() != before);
  }
  for (size_t length : {size_t(0), size_t(10), size / 2, size - 1}) {
    fs::resize_file(file, length);
    OCL_ASSERT(build_and_run(options) == first);
    OCL_ASSERT(fs::file_size(file) == size);
  }

  cache.use("/proc/no/such/place");
  OCL_ASSERT(build_and_run(options) == first);
  std::ofstream(cache.root / "file") << "text";
  cache.use(cache.root / "file" / "cache");
  OCL_ASSERT(build_and_run(options) == first);
  cache.use("");
  OCL_ASSERT(build_and_run(options) == first);
}

/* The files of #include belong to the program */
void runtime_program_cache_include() {
  Cache cache;
  const char *const main = R"(
#if __has_include("second.h")
#include "second.h"
#elif defined(USE_FIRST)
#include "first.h"
#endif
kernel void f(global int *out) { *out = VALUE; }
)";
  const auto value = [&](const std::string &options) {
    int number;
    if (kernel) clReleaseKernel(kernel);
    if (buf[0]) clReleaseMemObject(buf[0]);
    cl_program built = build(main, "-I " + cache.root.string() + " " + options);
    OCL_CALL2(clCreateKernel, kernel, built, "f");
    clReleaseProgram(built);
    OCL_CREATE_BUFFER(buf[0], 0, sizeof(int), nullptr);
    OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
    globals[0] = 1;
    OCL_CALL(clEnqueueNDRangeKernel, queue, kernel, 1, nullptr, globals, nullptr, 0, nullptr, nullptr);
    OCL_CALL(clEnqueueReadBuffer, queue, buf[0], CL_TRUE, 0, sizeof(int), &number, 0, nullptr, nullptr);
    return number;
  };
  const auto write = [&](const char *name, const char *text) { std::ofstream(cache.root / name) << text; };

  OCL_ASSERT(value("-DVALUE=1") == 1);
  write("first.h", "#define VALUE 2\n");
  OCL_ASSERT(value("-DUSE_FIRST") == 2);
  write("first.h", "#define VALUE 3\n");
  OCL_ASSERT(value("-DUSE_FIRST") == 3);
  OCL_ASSERT(cache.files().size() == 3);
  write("first.h", "#define VALUE 2\n");
  OCL_ASSERT(value("-DUSE_FIRST") == 2);
  OCL_ASSERT(cache.files().size() == 3);
  write("second.h", "#define VALUE 4\n");
  OCL_ASSERT(value("-DUSE_FIRST") == 4);
  OCL_ASSERT(cache.files().size() == 4);
}

/* Several threads want the same program */
void runtime_program_cache_threads() {
  Cache cache;
  std::vector<std::thread> threads;
  std::vector<cl_int> results(8, 1);
  for (cl_int &result : results)
    threads.emplace_back([&result] {
      const char *text = "kernel void f(global float *a) { *a = sin(*a); }";
      cl_program built = clCreateProgramWithSource(ctx, 1, &text, nullptr, nullptr);
      result = clBuildProgram(built, 1, &device, "", nullptr, nullptr);
      clReleaseProgram(built);
    });
  for (std::thread &thread : threads) thread.join();
  for (cl_int result : results) OCL_ASSERT(result == CL_SUCCESS);
  OCL_ASSERT(cache.files().size() == 1);
}

} // namespace

MAKE_UTEST_FROM_FUNCTION(runtime_program_cache)
MAKE_UTEST_FROM_FUNCTION(runtime_program_cache_damaged)
MAKE_UTEST_FROM_FUNCTION(runtime_program_cache_include)
MAKE_UTEST_FROM_FUNCTION(runtime_program_cache_threads)
