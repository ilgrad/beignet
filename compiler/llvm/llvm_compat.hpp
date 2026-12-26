/* What differs between the LLVM versions that we support. Remove the old part
 * when BEIGNET_LLVM_MIN grows. */
#pragma once

#include <llvm/Analysis/InlineCost.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Config/llvm-config.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

namespace gbe {
#if LLVM_VERSION_MAJOR < 24
template <typename Pass> using OptionalPassInfoMixin = llvm::PassInfoMixin<Pass>;
inline unsigned computeNumSignBits(const llvm::Value *value, const llvm::DataLayout &layout) {
  return llvm::ComputeNumSignBits(value, layout);
}
inline llvm::PassBuilder makePassBuilder(llvm::LLVMContext &) { return llvm::PassBuilder(); }
inline llvm::InlineParams getInlineParams(llvm::LLVMContext &, int threshold) {
  return llvm::getInlineParams(threshold);
}
#else
using llvm::computeNumSignBits;
using llvm::getInlineParams;
using llvm::OptionalPassInfoMixin;
inline llvm::PassBuilder makePassBuilder(llvm::LLVMContext &context) { return llvm::PassBuilder(context); }
#endif
} // namespace gbe
