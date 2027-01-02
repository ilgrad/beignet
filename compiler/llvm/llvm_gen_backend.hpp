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
 * \file llvm_gen_backend.hpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 *
 * Pass generation functions
 */
#ifndef __GBE_LLVM_GEN_BACKEND_HPP__
#define __GBE_LLVM_GEN_BACKEND_HPP__

#include "llvm/Config/llvm-config.h"
#include "llvm/Pass.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Analysis/LoopPass.h"
#include "llvm/IR/Instructions.h"
#include "sys/platform.hpp"
#include <algorithm>
#include <array>

// LLVM Type
namespace llvm {
class Type;
/* Imported from pNaCl */
llvm::Instruction *PhiSafeInsertPt(llvm::Use *U);

void PhiSafeReplaceUses(llvm::Use *U, llvm::Value *NewVal);

FunctionPass *createExpandConstantExprPass();
FunctionPass *createSplitVectorCastsPass();
FunctionPass *createExpandLargeIntegersPass();
FunctionPass *createPromoteIntegersPass();
FunctionPass *createStripAttributesPass(bool lastTime);
// Copy debug information from Original to New, and return New.
template <typename T> T *CopyDebug(T *New, llvm::Instruction *Original) {
  New->setDebugLoc(Original->getDebugLoc());
  return New;
}
} // namespace llvm

namespace gbe {
// Final target of the Gen backend
namespace ir {
class Unit;
}

/*! All intrinsic Gen functions */
enum OCLInstrinsic {
#define DECL_LLVM_GEN_FUNCTION(ID, NAME) GEN_OCL_##ID,
#define DECL_LLVM_GEN_OVERLOAD(ID, NAME)
#include "llvm_gen_ocl_function.hxx"
#undef DECL_LLVM_GEN_OVERLOAD
#undef DECL_LLVM_GEN_FUNCTION
  GEN_OCL_NOT_FOUND
};

/*! Which of these functions has this (C or mangled C++) name? */
OCLInstrinsic findIntrinsic(llvm::StringRef name);

/*! Alignment of a type in memory */
uint32_t getAlignmentByte(const llvm::DataLayout &DL, llvm::Type *type);

/*! Distance between two array elements of this type in memory */
uint32_t getTypeByteSize(const llvm::DataLayout &DL, llvm::Type *type);

/*! Get element type for a type.*/
llvm::Type *getEltType(llvm::Type *eltTy, uint32_t index = 0);

/*! In which order of the dimensions should the work items fill the threads? */
std::array<uint32_t, 3> findLaneOrder(llvm::Function &function, const llvm::LoopInfo &loops);

/*! Tells whether an address of neighbouring lanes is the same or 4 bytes apart */
std::function<bool(const llvm::Value *)> findDenseAddresses(llvm::Function &function, const llvm::LoopInfo &loops);

/*! All work groups of this kernel have the same size */
bool hasUniformGroups(const llvm::Function &kernel);

/*! whether this is a kernel function */
bool isKernelFunction(const llvm::Function &f);

/*! Create a Gen-IR unit */
llvm::FunctionPass *createGenPass(ir::Unit &unit);

/*! Make a row of comparisons from each small switch */
void lowerSwitches(llvm::Function &function);

/*! Give conditions with several ways to the same block the form of "if" and "else" */
void joinChoices(llvm::Function &function);

/*! Give the variables of loops their new values as late as possible */
void sinkLoopUpdates(llvm::Function &function);

/*! Put the same elements of the private arrays of a thread next to each other */
void sharePrivateArrays(llvm::Function &function);
/*! Marks the variable that the work items of a thread share */
constexpr const char *threadAreaName = "gen.thread_area";

/*! Remove the GEP instructions */
llvm::FunctionPass *createRemoveGEPPass(void);

/*! Merge load/store if possible */
llvm::FunctionPass *createLoadStoreOptimizationPass();

/*! Scalarize all vector op instructions */
llvm::FunctionPass *createScalarizePass();

/*! Lower instructions newer than the Gen writer (fneg, freeze) */
llvm::FunctionPass *createLowerUnaryOpsPass();

/*! 64-bit integer division with float estimates */
llvm::FunctionPass *createLowerInt64DivPass();
/*! Conversions of double that take more than one instruction */
llvm::FunctionPass *createLowerDoubleCastsPass();
/*! Calculate with float instead of half */
llvm::FunctionPass *createLowerHalfPass();
/*! Calls library functions for the operations with double that the hardware does not have */
void callDoubleLibrary(llvm::Function &F);

/*! Mark the 32-bit factors of 64-bit multiplications */
llvm::FunctionPass *createNarrowInt64MulPass();
/*! Remove/add NoDuplicate function attribute for barrier functions. */

/*! Gives the variables in global memory their places. The code gets their address when the kernel starts */
void placeVariables(llvm::Module &module, ir::Unit &unit);
/*! The optimizations can find them again in constants that point to them */
void replaceVariables(llvm::Module &module, const ir::Unit &unit);
/*! Splits structures into their elements, expands copies through generic pointers */
llvm::Pass *createPreparePass();
/*! Decides at run time what generic pointers mean. Finds pointers without a known buffer */
llvm::FunctionPass *createLowerPointersPass();
bool usesGenericPointers(const llvm::Module &module);

/*! Convert the Intrinsic call to gen function */
llvm::FunctionPass *createIntrinsicLoweringPass();

/*! Passer the printf function call. */
llvm::FunctionPass *createPrintfParserPass(ir::Unit &unit);

/* customized loop unrolling pass. */
void addCustomLoopUnrollPass(llvm::FunctionPassManager &FPM);

/*! The kernels of a module together with all library functions they need.
   *  nullptr and a text in the log if a function does not exist */
std::unique_ptr<llvm::Module> linkLibrary(const llvm::Module &mod, bool strictMath, std::string &log);

void *getPrintfInfo(llvm::CallInst *inst);
} /* namespace gbe */

#endif /* __GBE_LLVM_GEN_BACKEND_HPP__ */
