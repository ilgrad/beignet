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
 * \file llvm_int64_div.cpp
 *
 * 64-bit integer division. The hardware only divides 32-bit integers, and one
 * quotient bit per step (SEL_OP_I64DIV) takes thousands of instructions.
 *
 * Here the quotient grows by about 19 bits per step. With r the remainder so
 * far and c a little less than 1 / b, a step is
 *     q = (integer)((float)r * c);  quotient += q;  r -= q * b;
 * The conversions of r and b, the reciprocal and two multiplications are
 * together wrong by less than 2^-21, and c is made smaller by 2^-20. So q is
 * never too large, r never negative, and r / b shrinks to r / b * 2^-19.4 + 1:
 *     2^64 -> 2^44.6 -> 2^25.2 -> 2^5.8 -> less than 2
 * The third and the fourth q fit into 32 bits. After the fourth step at most
 * one b is left.
 */
#include "llvm_includes.hpp"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm_gen_backend.hpp"
#include "sys/cvar.hpp"

using namespace llvm;

namespace gbe {
  BVAR(OCL_OPTIMIZE_INT64_DIV, true);

  class LowerInt64Div : public FunctionPass {
  public:
    static char ID;
    LowerInt64Div() : FunctionPass(ID) {}
    virtual StringRef getPassName() const { return "Lower 64-bit integer division"; }

    virtual bool runOnFunction(Function &F) {
      if (!OCL_OPTIMIZE_INT64_DIV) return false;
      std::vector<BinaryOperator *> list;
      for (Instruction &I : instructions(F))
        if (auto *BO = dyn_cast<BinaryOperator>(&I))
          if (BO->getType()->isIntegerTy(64) &&
              (BO->getOpcode() == Instruction::UDiv || BO->getOpcode() == Instruction::URem ||
               BO->getOpcode() == Instruction::SDiv || BO->getOpcode() == Instruction::SRem))
            list.push_back(BO);
      const DataLayout &DL = F.getParent()->getDataLayout();
      // x / y and x % y in one block are one division
      std::map<std::tuple<BasicBlock *, Value *, Value *, bool>, std::pair<Value *, Value *>> done;
      for (BinaryOperator *BO : list) {
        const bool isSigned = BO->getOpcode() == Instruction::SDiv || BO->getOpcode() == Instruction::SRem;
        const bool isDiv = BO->getOpcode() == Instruction::SDiv || BO->getOpcode() == Instruction::UDiv;
        Value *a = BO->getOperand(0), *b = BO->getOperand(1);
        auto key = std::make_tuple(BO->getParent(), a, b, isSigned);
        auto it = done.find(key);
        if (it == done.end())
          it = done.insert(std::make_pair(key, divide(BO, a, b, isSigned, DL))).first;
        Value *r = isDiv ? it->second.first : it->second.second;
        BO->replaceAllUsesWith(r);
        for (auto &d : done) {
          if (d.second.first == BO) d.second.first = r;
          if (d.second.second == BO) d.second.second = r;
        }
      }
      // not earlier, a new value could get the address of an old one
      for (BinaryOperator *BO : list) BO->eraseFromParent();
      return !list.empty();
    }

  private:
    static std::pair<Value *, Value *> divide(Instruction *at, Value *a, Value *b, bool isSigned, const DataLayout &DL) {
      IRBuilder<> B(at);
      Type *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty();
      if (isSigned) {
        // -2^31 / -1 does not fit into 32 bits
        if (ComputeNumSignBits(a, DL) > 33 && ComputeNumSignBits(b, DL) > 32) {
          Value *x = B.CreateTrunc(a, I32), *y = B.CreateTrunc(b, I32);
          return {B.CreateSExt(B.CreateSDiv(x, y), I64), B.CreateSExt(B.CreateSRem(x, y), I64)};
        }
        // The numbers without their signs: (x ^ s) - s
        Value *sa = B.CreateAShr(a, 63), *sb = B.CreateAShr(b, 63);
        auto r = unsignedDivide(B, B.CreateSub(B.CreateXor(a, sa), sa), B.CreateSub(B.CreateXor(b, sb), sb));
        Value *sq = B.CreateXor(sa, sb);
        return {B.CreateSub(B.CreateXor(r.first, sq), sq), B.CreateSub(B.CreateXor(r.second, sa), sa)};
      }
      if (computeKnownBits(a, DL).countMinLeadingZeros() >= 32 && computeKnownBits(b, DL).countMinLeadingZeros() >= 32) {
        Value *x = B.CreateTrunc(a, I32), *y = B.CreateTrunc(b, I32);
        return {B.CreateZExt(B.CreateUDiv(x, y), I64), B.CreateZExt(B.CreateURem(x, y), I64)};
      }
      return unsignedDivide(B, a, b);
    }

    static Value *toFloat(IRBuilder<> &B, Value *x) {
      Type *I32 = B.getInt32Ty(), *FTy = B.getFloatTy();
      Value *hi = B.CreateUIToFP(B.CreateTrunc(B.CreateLShr(x, 32), I32), FTy);
      Value *lo = B.CreateUIToFP(B.CreateTrunc(x, I32), FTy);
      return B.CreateFAdd(B.CreateFMul(hi, ConstantFP::get(FTy, 0x1p32)), lo);
    }

    static std::pair<Value *, Value *> unsignedDivide(IRBuilder<> &B, Value *a, Value *b) {
      Type *I32 = B.getInt32Ty(), *I64 = B.getInt64Ty(), *FTy = B.getFloatTy();
      Value *c = B.CreateFDiv(ConstantFP::get(FTy, 1.0), toFloat(B, b));
      c = B.CreateFMul(c, ConstantFP::get(FTy, 1.0 - 0x1p-20));
      Value *quotient = nullptr, *r = a;
      for (int step = 0; step < 4; ++step) {
        Value *f = B.CreateFMul(toFloat(B, r), c), *q;
        if (step < 2) {
          // The low part is exact, f has only 24 bits.
          Value *hi = B.CreateFPToUI(B.CreateFMul(f, ConstantFP::get(FTy, 0x1p-32)), I32);
          Value *lo = B.CreateFPToUI(B.CreateFSub(f, B.CreateFMul(B.CreateUIToFP(hi, FTy), ConstantFP::get(FTy, 0x1p32))), I32);
          q = B.CreateOr(B.CreateShl(B.CreateZExt(hi, I64), 32), B.CreateZExt(lo, I64));
        } else
          q = B.CreateZExt(B.CreateFPToUI(f, I32), I64);
        quotient = quotient ? B.CreateAdd(quotient, q) : q;
        r = B.CreateSub(r, B.CreateMul(q, b));
      }
      Value *more = B.CreateICmpUGE(r, b);
      return {B.CreateAdd(quotient, B.CreateZExt(more, I64)), B.CreateSelect(more, B.CreateSub(r, b), r)};
    }
  };
  char LowerInt64Div::ID = 0;


  FunctionPass *createLowerInt64DivPass() { return new LowerInt64Div(); }

  /* The instruction selection only looks at one block. Show it which factors of
   * a 64-bit multiplication have 32 bits: InstCombine turns the conversion into
   * a mask, or the value comes from somewhere else. */
  class NarrowInt64Mul : public FunctionPass {
  public:
    static char ID;
    NarrowInt64Mul() : FunctionPass(ID) {}
    virtual StringRef getPassName() const { return "Find 32-bit factors of 64-bit multiplications"; }

    virtual bool runOnFunction(Function &F) {
      const DataLayout &DL = F.getParent()->getDataLayout();
      std::vector<BinaryOperator *> list;
      for (Instruction &I : instructions(F))
        if (I.getOpcode() == Instruction::Mul && I.getType()->isIntegerTy(64))
          list.push_back(cast<BinaryOperator>(&I));
      bool changed = false;
      for (BinaryOperator *BO : list) {
        IRBuilder<> B(BO);
        Value *a = narrow(B, BO->getOperand(0), DL);
        Value *b = BO->getOperand(1) == BO->getOperand(0) ? a : narrow(B, BO->getOperand(1), DL);
        changed |= a != BO->getOperand(0) || b != BO->getOperand(1);
        BO->setOperand(0, a);
        BO->setOperand(1, b);
      }
      return changed;
    }

  private:
    static Value *narrow(IRBuilder<> &B, Value *x, const DataLayout &DL) {
      if (isa<Constant>(x) || computeKnownBits(x, DL).countMinLeadingZeros() < 32) return x;
      Type *I32 = B.getInt32Ty();
      Value *from = nullptr;
      if (auto *Z = dyn_cast<ZExtInst>(x))
        if (Z->getSrcTy() == I32) from = Z->getOperand(0);
      if (auto *A = dyn_cast<BinaryOperator>(x))
        if (A->getOpcode() == Instruction::And)
          if (auto *C = dyn_cast<ConstantInt>(A->getOperand(1)))
            if (C->getZExtValue() == 0xffffffffull) x = A->getOperand(0);
      if (!from) from = B.CreateTrunc(x, I32);
      return new ZExtInst(from, B.getInt64Ty(), "", B.GetInsertPoint());
    }
  };
  char NarrowInt64Mul::ID = 0;

  FunctionPass *createNarrowInt64MulPass() { return new NarrowInt64Mul(); }
}
