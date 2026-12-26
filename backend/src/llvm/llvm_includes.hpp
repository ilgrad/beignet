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
 * Author: Yang Rong <rong.r.yang@intel.com>
 */

/**
 * \file llvm_includes.hpp
 * \author Yang Rong <rong.r.yang@intel.com>
 */
#ifndef __GBE_IR_LLVM_INCLUDES_HPP__
#define __GBE_IR_LLVM_INCLUDES_HPP__

#ifdef GBE_COMPILER_AVAILABLE
#include "llvm/Config/llvm-config.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/CallingConv.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/LLVMContext.h"

#include "llvm_includes.hpp"

#include "llvm/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/SmallString.h"

#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/CFGPrinter.h"
#include "llvm/Analysis/LoopPass.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/Passes.h"

#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormattedStream.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ToolOutputFile.h"

#include "llvm-c/Linker.h"
#include "llvm/IRReader/IRReader.h"
#include <llvm/Bitcode/BitcodeWriter.h>
//#include <llvm/Bitcode/BitcodeReader.h>
#include "llvm/Transforms/IPO.h"
#include "llvm/Transforms/Utils/Cloning.h"


#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Utils.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCObjectFileInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCSymbol.h"

#include "llvm/IR/Mangler.h"
#include "llvm/IR/AbstractCallSite.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/InstVisitor.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Dominators.h"

#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/TargetParser/Triple.h"

#include <clang/CodeGen/CodeGenAction.h>

#include "llvm/Analysis/BasicAliasAnalysis.h"
#include "llvm/Analysis/TypeBasedAliasAnalysis.h"

#include "llvm/Transforms/IPO/FunctionAttrs.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/IR/PassManager.h"
#include "llvm/InitializePasses.h"

#include "llvm/Support/Error.h"

/* LLVM 11 removed llvm::CallSite. Provide the small subset of its interface
 * beignet uses, as a thin wrapper over llvm::CallBase. */
namespace gbe_compat {
class CallSite {
  llvm::CallBase *CB;
public:
  typedef llvm::User::op_iterator arg_iterator;
  CallSite(llvm::Value *V) : CB(llvm::dyn_cast_or_null<llvm::CallBase>(V)) {}
  explicit operator bool() const { return CB != nullptr; }
  llvm::Instruction *getInstruction() const { return CB; }
  arg_iterator arg_begin() const { return CB->arg_begin(); }
  arg_iterator arg_end() const { return CB->arg_end(); }
  unsigned arg_size() const { return CB->arg_size(); }
  llvm::Value *getArgument(unsigned i) const { return CB->getArgOperand(i); }
  llvm::Value *getCalledValue() const { return CB->getCalledOperand(); }
  llvm::Value *getCalledOperand() const { return CB->getCalledOperand(); }
  llvm::Function *getCalledFunction() const { return CB->getCalledFunction(); }
  void setCallingConv(llvm::CallingConv::ID CC) { CB->setCallingConv(CC); }
};
}
using gbe_compat::CallSite;

#endif /*GBE_COMPILER_AVAILABLE */

#endif /* __GBE_IR_LLVM_INCLUDES_HPP__ */
