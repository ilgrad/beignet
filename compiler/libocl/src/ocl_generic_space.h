/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* Which memory does a pointer mean? See llvm_generic.cpp */
#include "ocl_types.h"
#define SPACE_PRIVATE 0
#define SPACE_GLOBAL 1
#define SPACE_LOCAL 3
__attribute__((const)) int __gen_ocl_space(const volatile __generic void *p);
