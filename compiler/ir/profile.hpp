/* 
 * Copyright © 2012 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 * Author: Benjamin Segovia <benjamin.segovia@intel.com>
 */

/**
 * \file profile.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 */
#ifndef __GBE_IR_PROFILE_HPP__
#define __GBE_IR_PROFILE_HPP__

#include "ir/register.hpp"

namespace gbe {
namespace ir {

/*! Profile is defined *per-function* and mostly predefined registers */
enum Profile : uint32_t {
  PROFILE_C = 0, // Not used now
  PROFILE_OCL = 1
};

// Will be pre-initialized based on its profile
class Function;

/*! Registers with a fixed meaning: name, name for output, family, the same in
   *  all lanes?, what the driver writes to them (GBE_GEN_REG: nothing) */
#define SPECIAL_REGISTERS(X)                                                                 \
  X(lid0, "local_id_0", FAMILY_DWORD, false, GBE_CURBE_LOCAL_ID_X)                           \
  X(lid1, "local_id_1", FAMILY_DWORD, false, GBE_CURBE_LOCAL_ID_Y)                           \
  X(lid2, "local_id_2", FAMILY_DWORD, false, GBE_CURBE_LOCAL_ID_Z)                           \
  X(groupid0, "group_id_0", FAMILY_DWORD, true, GBE_GEN_REG)                                 \
  X(groupid1, "group_id_1", FAMILY_DWORD, true, GBE_GEN_REG)                                 \
  X(groupid2, "group_id_2", FAMILY_DWORD, true, GBE_GEN_REG)                                 \
  X(numgroup0, "num_groups_0", FAMILY_DWORD, true, GBE_CURBE_GROUP_NUM_X)                    \
  X(numgroup1, "num_groups_1", FAMILY_DWORD, true, GBE_CURBE_GROUP_NUM_Y)                    \
  X(numgroup2, "num_groups_2", FAMILY_DWORD, true, GBE_CURBE_GROUP_NUM_Z)                    \
  X(groupoffset0, "group_offset_0", FAMILY_DWORD, true, GBE_CURBE_GROUP_OFFSET_X)            \
  X(groupoffset1, "group_offset_1", FAMILY_DWORD, true, GBE_CURBE_GROUP_OFFSET_Y)            \
  X(groupoffset2, "group_offset_2", FAMILY_DWORD, true, GBE_CURBE_GROUP_OFFSET_Z)            \
  X(lsize0, "local_size_0", FAMILY_DWORD, true, GBE_CURBE_LOCAL_SIZE_X)                      \
  X(lsize1, "local_size_1", FAMILY_DWORD, true, GBE_CURBE_LOCAL_SIZE_Y)                      \
  X(lsize2, "local_size_2", FAMILY_DWORD, true, GBE_CURBE_LOCAL_SIZE_Z)                      \
  X(enqlsize0, "enqueued_local_size_0", FAMILY_DWORD, true, GBE_CURBE_ENQUEUED_LOCAL_SIZE_X) \
  X(enqlsize1, "enqueued_local_size_1", FAMILY_DWORD, true, GBE_CURBE_ENQUEUED_LOCAL_SIZE_Y) \
  X(enqlsize2, "enqueued_local_size_2", FAMILY_DWORD, true, GBE_CURBE_ENQUEUED_LOCAL_SIZE_Z) \
  X(gsize0, "global_size_0", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_SIZE_X)                    \
  X(gsize1, "global_size_1", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_SIZE_Y)                    \
  X(gsize2, "global_size_2", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_SIZE_Z)                    \
  X(goffset0, "global_offset_0", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_OFFSET_X)              \
  X(goffset1, "global_offset_1", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_OFFSET_Y)              \
  X(goffset2, "global_offset_2", FAMILY_DWORD, true, GBE_CURBE_GLOBAL_OFFSET_Z)              \
  X(stackptr, "stack_pointer", FAMILY_DWORD, false, GBE_GEN_REG)                             \
  X(blockip, "block_ip", FAMILY_WORD, false, GBE_CURBE_BLOCK_IP)                             \
  X(barrierid, "barrier_id", FAMILY_DWORD, true, GBE_GEN_REG)                                \
  X(threadn, "thread_number", FAMILY_DWORD, true, GBE_CURBE_THREAD_NUM)                      \
  X(workdim, "work_dimension", FAMILY_DWORD, true, GBE_CURBE_WORK_DIM)                       \
  X(variables, "variables", FAMILY_DWORD, true, GBE_CURBE_VARIABLES)                         \
  X(zero, "zero", FAMILY_DWORD, true, GBE_GEN_REG)                                           \
  X(one, "one", FAMILY_DWORD, true, GBE_GEN_REG)                                             \
  X(retVal, "retVal", FAMILY_WORD, true, GBE_GEN_REG)                                        \
  X(dwblockip, "dwblockip", FAMILY_DWORD, false, GBE_CURBE_DW_BLOCK_IP)                      \
  X(threadid, "threadid", FAMILY_DWORD, true, GBE_CURBE_THREAD_ID)

namespace ocl {
enum SpecialRegister : uint32_t {
#define X(NAME, ...) ID_##NAME,
  SPECIAL_REGISTERS(X)
#undef X
      regNum
};
#define X(NAME, ...) inline const Register NAME{ID_##NAME};
SPECIAL_REGISTERS(X)
#undef X
extern const char *specialRegMean[]; //!< Their names
} /* namespace ocl */

/*! Initialize the profile of the given function */
void initProfile(Function &fn);

} /* namespace ir */
} /* namespace gbe */

#endif /* __GBE_IR_PROFILE_HPP__ */
