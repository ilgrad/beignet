#include "cl_accelerator_intel.h"
#include "cl_context.h"
#include "cl_utils.h"

#include <stdlib.h>

cl_accelerator_intel cl_accelerator_intel_new(cl_context ctx, cl_accelerator_type_intel type, size_t desc_size,
                                              const void *desc, cl_int *err) {
  cl_accelerator_intel accel;

  if (type != CL_ACCELERATOR_TYPE_MOTION_ESTIMATION_INTEL)
    *err = CL_INVALID_ACCELERATOR_TYPE_INTEL;
  else if (desc == NULL || desc_size != sizeof(cl_motion_estimation_desc_intel))
    *err = CL_INVALID_ACCELERATOR_DESCRIPTOR_INTEL;
  else if ((accel = CALLOC(struct _cl_accelerator_intel)) == NULL)
    *err = CL_OUT_OF_HOST_MEMORY;
  else {
    CL_OBJECT_INIT_BASE(accel, CL_OBJECT_ACCELERATOR_INTEL_MAGIC);
    accel->type = type;
    accel->desc.me = *(const cl_motion_estimation_desc_intel *)desc;
    accel->ctx = ctx;
    cl_context_add_ref(ctx);
    *err = CL_SUCCESS;
    return accel;
  }
  return NULL;
}

void cl_accelerator_intel_delete(cl_accelerator_intel accel) {
  if (accel == NULL || CL_OBJECT_DEC_REF(accel) > 1) return;
  cl_context_delete(accel->ctx);
  CL_OBJECT_DESTROY_BASE(accel);
  free(accel);
}
