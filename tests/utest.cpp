/*
 * Runs the tests:
 *   utest [-l] [-s PART/PARTS] [NAME...]
 * -l prints the names, -s runs one of several equal parts
 */
#include "utest.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>

cl_platform_id platform;
cl_device_id device;
cl_context ctx;
cl_command_queue queue;
cl_program program;
cl_kernel kernel;
cl_mem buf[MAX_BUFFER_N];
void *buf_data[MAX_BUFFER_N];
size_t globals[3];
size_t locals[3];

struct Test {
  std::string name;
  std::function<void()> run;
};
static std::vector<Test> &tests() {
  static std::vector<Test> list;
  return list;
}

UTest::UTest(std::string name, std::function<void()> run) { tests().push_back({std::move(name), std::move(run)}); }

void utest_fail(const std::string &message, const char *file, int line) {
  throw std::runtime_error(std::filesystem::path(file).filename().string() + ":" + std::to_string(line) + ": " +
                           message);
}

static std::string kernel_path(const std::string &name) {
  const char *directory = getenv("BEIGNET_TEST_KERNELS");
  return std::string(directory ? directory : TEST_KERNELS) + "/" + name;
}

std::string read_file(const std::string &name) {
  std::ifstream file(kernel_path(name), std::ios::binary);
  OCL_ASSERTM(file, "cannot read " + kernel_path(name));
  return {std::istreambuf_iterator<char>(file), {}};
}

cl_int cl_kernel_from_source(const std::string &source, const char *kernel_name, const char *options) {
  static std::string last;
  static cl_program last_program;
  const std::string id = source + '\0' + options;
  const char *text = source.c_str();
  cl_int status = CL_SUCCESS;

  if (last_program == nullptr || id != last) {
    if (last_program) clReleaseProgram(last_program);
    last_program = clCreateProgramWithSource(ctx, 1, &text, nullptr, &status);
    if (status == CL_SUCCESS) status = clBuildProgram(last_program, 1, &device, options, nullptr, nullptr);
    if (status != CL_SUCCESS) {
      std::vector<char> log(1 << 16);
      clGetProgramBuildInfo(last_program, device, CL_PROGRAM_BUILD_LOG, log.size(), log.data(), nullptr);
      printf("%s\n", log.data());
      clReleaseProgram(last_program);
      last_program = nullptr;
      return status;
    }
    last = id;
  }
  if (program) clReleaseProgram(program);
  program = last_program;
  clRetainProgram(program);
  if (kernel) clReleaseKernel(kernel);
  kernel = clCreateKernel(program, kernel_name, &status);
  return status;
}

cl_int cl_kernel_init(const char *file_name, const char *kernel_name, const char *options) {
  return cl_kernel_from_source(read_file(file_name), kernel_name, options);
}

cl_int map_buffer(int id) {
  size_t size = 0;
  cl_int status = clGetMemObjectInfo(buf[id], CL_MEM_SIZE, sizeof(size), &size, nullptr);
  if (status == CL_SUCCESS)
    buf_data[id] =
        clEnqueueMapBuffer(queue, buf[id], CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, size, 0, nullptr, nullptr, &status);
  return status;
}

cl_int map_image(int id) {
  size_t region[3], row_pitch, slice_pitch, origin[3] = {};
  const cl_image_info names[3] = {CL_IMAGE_WIDTH, CL_IMAGE_HEIGHT, CL_IMAGE_DEPTH};
  cl_int status;

  for (int i = 0; i < 3; i++) {
    if ((status = clGetImageInfo(buf[id], names[i], sizeof(size_t), &region[i], nullptr)) != CL_SUCCESS) return status;
    region[i] = std::max<size_t>(region[i], 1);
  }
  buf_data[id] = clEnqueueMapImage(queue, buf[id], CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, origin, region, &row_pitch,
                                   &slice_pitch, 0, nullptr, nullptr, &status);
  return status;
}

cl_int unmap_buffer(int id) {
  if (buf[id] == nullptr) return CL_SUCCESS;
  void *data = buf_data[id];
  buf_data[id] = nullptr;
  return clEnqueueUnmapMemObject(queue, buf[id], data, 0, nullptr, nullptr);
}

int *cl_read_bmp(const char *file_name, int *width, int *height) {
  const std::string file = read_file(file_name);
  const auto number = [&](size_t at) {
    int n;
    OCL_ASSERT(at + 4 <= file.size());
    memcpy(&n, &file[at], 4);
    return n;
  };
  const int w = number(18), h = number(22), row = (3 * w + 3) & ~3; /* 24 bits per point */
  size_t at = number(10);
  OCL_ASSERT(file.starts_with("BM") && w > 0 && h > 0 && at + size_t(row) * h <= file.size());

  int *image = (int *)malloc(sizeof(int) * w * h);
  for (int y = 0; y < h; y++, at += row)
    for (int x = 0; x < w; x++) {
      const unsigned char *bgr = (const unsigned char *)&file[at + 3 * x];
      image[y * w + x] = bgr[0] | bgr[1] << 8 | bgr[2] << 16 | 0xff000000;
    }
  *width = w;
  *height = h;
  return image;
}

/* At most one point of a thousand differs by more than 5 % */
bool cl_check_image(const int *image, int w, int h, const char *file_name) {
  int ref_w, ref_h, different = 0;
  int *ref = cl_read_bmp(file_name, &ref_w, &ref_h);
  if (ref_w == w && ref_h == h)
    for (int i = 0; i < w * h; i++) {
      float sum = 0;
      for (int shift = 0; shift < 24; shift += 8) {
        const float a = image[i] >> shift & 0xff, b = ref[i] >> shift & 0xff;
        const float d = (a - b) / (1.f / 255 + std::max(a, b));
        sum += d * d;
      }
      different += std::sqrt(sum) > .05f;
    }
  free(ref);
  return ref_w == w && ref_h == h && different <= w * h / 1000;
}

static bool init() {
  cl_int status;
  if (clGetPlatformIDs(1, &platform, nullptr) != CL_SUCCESS ||
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, nullptr) != CL_SUCCESS)
    return false;
  ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
  if (status == CL_SUCCESS) queue = clCreateCommandQueue(ctx, device, 0, &status);
  if (status != CL_SUCCESS) return false;
  char name[256], version[256];
  clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
  clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(version), version, nullptr);
  printf("%s, %s\n", name, version);
  return true;
}

static void clean_up() {
  for (int i = 0; i < MAX_BUFFER_N; ++i) {
    if (buf[i] && buf_data[i]) clEnqueueUnmapMemObject(queue, buf[i], buf_data[i], 0, nullptr, nullptr);
    if (buf[i]) clReleaseMemObject(buf[i]);
    buf_data[i] = nullptr;
    buf[i] = nullptr;
  }
  if (kernel) clReleaseKernel(kernel);
  if (program) clReleaseProgram(program);
  kernel = nullptr;
  program = nullptr;
  clFinish(queue);
}

int main(int argc, char **argv) {
  size_t part = 0, parts = 1, passed = 0, failed = 0;
  bool all = true;
  std::set<std::string> names;

  std::ranges::sort(tests(), {}, &Test::name);
  for (int i = 1; i < argc; i++)
    if (!strcmp(argv[i], "-l")) {
      for (const Test &test : tests()) puts(test.name.c_str());
      return 0;
    } else if (!strcmp(argv[i], "-s") && i + 1 < argc && sscanf(argv[++i], "%zu/%zu", &part, &parts) == 2 && part &&
               part <= parts)
      part--;
    else if (argv[i][0] != '-')
      names.insert(argv[i]), all = false;
    else {
      fprintf(stderr, "utest [-l] [-s PART/PARTS] [NAME...]\n");
      return 2;
    }

  setenv("OCL_CACHE_DIR", "", 0); /* always compile */
  if (!init()) {
    printf("There is no device to test\n");
    return 77; /* CTest: skipped */
  }
  for (size_t i = 0; i < tests().size(); i++) {
    const Test &test = tests()[i];
    if (all ? i % parts != part : !names.erase(test.name)) continue;
    printf("%s", test.name.c_str());
    fflush(stdout); /* the name is visible even after a crash */
    const auto start = std::chrono::steady_clock::now();
    try {
      test.run();
      clean_up();
      printf(": ok, %.0f ms\n",
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
      passed++;
    } catch (const std::exception &error) {
      clean_up();
      printf(": FAILED %s\n", error.what());
      failed++;
    }
  }
  for (const std::string &name : names) {
    printf("%s: there is no such test\n", name.c_str());
    failed++;
  }
  printf("%zu passed, %zu failed\n", passed, failed);
  clReleaseCommandQueue(queue);
  clReleaseContext(ctx);
  return failed != 0;
}
