/*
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
 */

/**
 * \file llvm_double.cpp
 *
 * Operations with double. The hardware adds, multiplies, compares and converts
 * from and to 32-bit numbers. The rest is made of that:
 *  - the library has functions for division, square root and rounding,
 *    callDoubleLibrary() puts calls to them into the program
 *  - LowerDoubleCasts turns the other conversions into two steps
 */
#include "llvm_includes.hpp"
#include "llvm/IR/PatternMatch.h"
#include "llvm_gen_backend.hpp"
#include "llvm/llvm_compat.hpp"

using namespace llvm;

namespace gbe {

/*! The library function for an instruction, nullptr if there is no need */
static const char *libraryFunction(const Instruction &I) {
  if (!I.getType()->getScalarType()->isDoubleTy()) return nullptr;
  if (I.getOpcode() == Instruction::FDiv) return "__gen_ocl_div_f64";
  if (I.getOpcode() == Instruction::FRem) return "__gen_ocl_rem_f64";
  if (const auto *II = dyn_cast<IntrinsicInst>(&I)) switch (II->getIntrinsicID()) {
    case Intrinsic::sqrt: return "__gen_ocl_sqrt_f64";
    case Intrinsic::floor: return "__gen_ocl_floor_f64";
    case Intrinsic::ceil: return "__gen_ocl_ceil_f64";
    case Intrinsic::trunc: return "__gen_ocl_trunc_f64";
    case Intrinsic::rint:
    case Intrinsic::nearbyint:
    case Intrinsic::roundeven: return "__gen_ocl_rint_f64";
    case Intrinsic::round: return "__gen_ocl_round_f64";
    default: break;
    }
  return nullptr;
}

/*! x / c as x * (1 / c) if that is exact */
static bool divideByPowerOf2(Instruction &I) {
  const APFloat *c;
  if (I.getOpcode() != Instruction::FDiv || !match(I.getOperand(1), PatternMatch::m_APFloat(c))) return false;
  APFloat inverse(0.0);
  if (!c->getExactInverse(&inverse)) return false;
  IRBuilder<> B(&I);
  I.replaceAllUsesWith(B.CreateFMul(I.getOperand(0), ConstantFP::get(I.getType(), inverse)));
  return true;
}

void callDoubleLibrary(Function &F) {
  std::vector<Instruction *> list;
  for (Instruction &I : instructions(F))
    if (libraryFunction(I)) list.push_back(&I);
  for (Instruction *I : list) {
    if (!divideByPowerOf2(*I)) {
      IRBuilder<> B(I);
      const uint32_t count = isa<CallBase>(I) ? cast<CallBase>(I)->arg_size() : I->getNumOperands();
      Type *Double = B.getDoubleTy();
      FunctionCallee callee = F.getParent()->getOrInsertFunction(
          libraryFunction(*I), FunctionType::get(Double, std::vector<Type *>(count, Double), false));
      if (auto *callee_ = dyn_cast<Function>(callee.getCallee()); callee_ && callee_->isDeclaration())
        callee_->setCallingConv(CallingConv::SPIR_FUNC);
      const auto call = [&](function_ref<Value *(Value *)> element) {
        std::vector<Value *> args;
        for (uint32_t i = 0; i < count; ++i) args.push_back(element(I->getOperand(i)));
        CallInst *result = B.CreateCall(callee, args);
        result->setCallingConv(CallingConv::SPIR_FUNC);
        return result;
      };
      Value *result;
      if (const auto *vector = dyn_cast<FixedVectorType>(I->getType())) {
        result = PoisonValue::get(I->getType());
        for (uint32_t i = 0; i < vector->getNumElements(); ++i)
          result = B.CreateInsertElement(result, call([&](Value *v) { return B.CreateExtractElement(v, i); }), i);
      } else
        result = call([](Value *v) { return v; });
      I->replaceAllUsesWith(result);
    }
    I->eraseFromParent();
  }
}

class LowerDoubleCasts : public FunctionPass {
public:
  static char ID;
  LowerDoubleCasts() : FunctionPass(ID) {}
  virtual StringRef getPassName() const { return "Lower conversions of double"; }

  virtual bool runOnFunction(Function &F) {
    std::vector<CastInst *> list;
    for (Instruction &I : instructions(F))
      if (auto *cast = dyn_cast<CastInst>(&I)) list.push_back(cast);
    bool changed = false;
    for (CastInst *cast : list) {
      IRBuilder<> B(cast);
      Value *result = nullptr, *x = cast->getOperand(0);
      Type *from = x->getType(), *to = cast->getType();
      if (cast->getOpcode() == Instruction::BitCast || from->isVectorTy()) continue;
      if (to->isDoubleTy()) {
        if (from->isHalfTy()) result = B.CreateFPExt(B.CreateFPExt(x, B.getFloatTy()), to);
        if (from->isIntegerTy()) {
          const bool sign = cast->getOpcode() == Instruction::SIToFP;
          if (from->getIntegerBitWidth() < 32)
            result = B.CreateCast(cast->getOpcode(), B.CreateIntCast(x, B.getInt32Ty(), sign), to);
          if (from->getIntegerBitWidth() == 64) result = fromInt64(B, x, sign);
        }
      } else if (from->isDoubleTy() && to->isIntegerTy()) {
        const bool sign = cast->getOpcode() == Instruction::FPToSI;
        if (to->getIntegerBitWidth() < 32)
          result = B.CreateTrunc(B.CreateFPToSI(x, B.getInt32Ty()), to);
        if (to->getIntegerBitWidth() == 64) result = sign ? toInt64(B, x) : toUInt64(B, x);
      }
      if (!result) continue;
      cast->replaceAllUsesWith(result);
      cast->eraseFromParent();
      changed = true;
    }
    return changed;
  }

private:
  static Constant *number(IRBuilder<> &B, double x) { return ConstantFP::get(B.getDoubleTy(), x); }
  static Value *fma(IRBuilder<> &B, Value *a, Value *b, Value *c) {
    return B.CreateIntrinsic(Intrinsic::fma, {a->getType()}, {a, b, c});
  }
  /*! Both halves are exact, so there is one rounding */
  static Value *fromInt64(IRBuilder<> &B, Value *x, bool sign) {
    Value *high = B.CreateTrunc(B.CreateLShr(x, 32), B.getInt32Ty()), *low = B.CreateTrunc(x, B.getInt32Ty());
    high = sign ? B.CreateSIToFP(high, B.getDoubleTy()) : B.CreateUIToFP(high, B.getDoubleTy());
    return fma(B, high, number(B, 0x1p32), B.CreateUIToFP(low, B.getDoubleTy()));
  }
  static Value *toUInt64(IRBuilder<> &B, Value *x) {
    Value *high = B.CreateFPToUI(B.CreateFMul(x, number(B, 0x1p-32)), B.getInt32Ty());
    Value *rest = fma(B, B.CreateUIToFP(high, B.getDoubleTy()), number(B, -0x1p32), x);
    Value *low = B.CreateFPToUI(rest, B.getInt32Ty());
    return B.CreateOr(B.CreateShl(B.CreateZExt(high, B.getInt64Ty()), 32), B.CreateZExt(low, B.getInt64Ty()));
  }
  static Value *toInt64(IRBuilder<> &B, Value *x) {
    Value *sign = B.CreateAShr(B.CreateBitCast(x, B.getInt64Ty()), 63);
    Value *r = toUInt64(B, B.CreateUnaryIntrinsic(Intrinsic::fabs, x));
    return B.CreateSub(B.CreateXor(r, sign), sign);
  }
};
char LowerDoubleCasts::ID = 0;
FunctionPass *createLowerDoubleCastsPass() { return new LowerDoubleCasts(); }

} // namespace gbe
