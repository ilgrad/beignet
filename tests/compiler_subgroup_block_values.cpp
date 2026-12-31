#include "utest.hpp"

enum { ITEMS = 32 };

/* The vector comes from other instructions, not from memory */
static void compiler_subgroup_block_write_computed(void) {
  const cl_image_format format = {CL_R, CL_UNSIGNED_INT32};
  cl_image_desc desc = {};
  desc.image_type = CL_MEM_OBJECT_IMAGE2D;
  desc.image_width = ITEMS;
  desc.image_height = 4;
  const cl_uint factor = 3;

  OCL_CREATE_KERNEL_FROM_FILE("compiler_subgroup_block_values", "compiler_subgroup_block_write_computed");
  OCL_CREATE_IMAGE(buf[0], 0, &format, &desc, NULL);
  OCL_CREATE_BUFFER(buf[1], 0, ITEMS * 4 * sizeof(cl_uint), NULL);
  OCL_MAP_BUFFER(1);
  for (cl_uint i = 0; i < ITEMS * 4; ++i) ((cl_uint *)buf_data[1])[i] = i * i;
  OCL_UNMAP_BUFFER(1);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  OCL_SET_ARG(2, sizeof(cl_uint), &factor);
  globals[0] = locals[0] = ITEMS;
  OCL_NDRANGE(1);

  cl_uint result[4][ITEMS];
  const size_t origin[3] = {0, 0, 0}, region[3] = {ITEMS, 4, 1};
  OCL_CALL(clEnqueueReadImage, queue, buf[0], CL_TRUE, origin, region, 0, 0, result, 0, NULL, NULL);
  for (cl_uint i = 0; i < ITEMS; ++i)
    for (cl_uint row = 0; row < 4; ++row)
      OCL_ASSERT(result[row][i] == (i * 4 + row) * (i * 4 + row) * factor + row + 1);
}
MAKE_UTEST_FROM_FUNCTION(compiler_subgroup_block_write_computed);

/* The second read sees what the work-items wrote after the first one */
static void compiler_subgroup_block_read_again(void) {
  OCL_CREATE_KERNEL_FROM_FILE("compiler_subgroup_block_values", "compiler_subgroup_block_read_again");
  OCL_CREATE_BUFFER(buf[0], 0, ITEMS * sizeof(cl_uint), NULL);
  OCL_CREATE_BUFFER(buf[1], 0, ITEMS * sizeof(cl_uint), NULL);
  OCL_MAP_BUFFER(0);
  for (cl_uint i = 0; i < ITEMS; ++i) ((cl_uint *)buf_data[0])[i] = i + 5;
  OCL_UNMAP_BUFFER(0);
  OCL_SET_ARG(0, sizeof(cl_mem), &buf[0]);
  OCL_SET_ARG(1, sizeof(cl_mem), &buf[1]);
  globals[0] = locals[0] = ITEMS;
  OCL_NDRANGE(1);
  OCL_MAP_BUFFER(1);
  for (cl_uint i = 0; i < ITEMS; ++i) OCL_ASSERT(((cl_uint *)buf_data[1])[i] == (i + 6) * 1000 + i + 5);
  OCL_UNMAP_BUFFER(1);
}
MAKE_UTEST_FROM_FUNCTION(compiler_subgroup_block_read_again);
