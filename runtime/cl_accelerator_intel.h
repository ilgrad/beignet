#ifndef __CL_ACCELERATOR_INTEL_H__
#define __CL_ACCELERATOR_INTEL_H__

#include "cl_base_object.h"
#include "CL/cl.h"
#include "CL/cl_ext.h"
#include "CL/cl_intel.h"

/* The hardware for motion estimation */
struct _cl_accelerator_intel {
  _cl_base_object base;
  cl_context ctx;
  cl_accelerator_type_intel type;
  union {
    cl_motion_estimation_desc_intel me;
  } desc;
};

#define CL_OBJECT_ACCELERATOR_INTEL_MAGIC 0x7e6a08c9a7ac3e3fLL
#define CL_OBJECT_IS_ACCELERATOR_INTEL(obj) \
  ((obj && ((cl_base_object)obj)->magic == CL_OBJECT_ACCELERATOR_INTEL_MAGIC && CL_OBJECT_GET_REF(obj) >= 1))

extern cl_accelerator_intel cl_accelerator_intel_new(cl_context ctx, cl_accelerator_type_intel type, size_t desc_size,
                                                     const void *desc, cl_int *err);
extern void cl_accelerator_intel_delete(cl_accelerator_intel accel);

#endif
