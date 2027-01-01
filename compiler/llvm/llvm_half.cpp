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
 * \file llvm_half.cpp
 *
 * Operations with half. The hardware can only convert between half and float,
 * so LowerHalf calculates with float and rounds the result. That gives the
 * nearest half for + - * and /: a float has more than twice as many bits.
 * Between the calculations a half is a 16-bit integer for the rest of the
 * compiler.
 */
#include "llvm_includes.hpp"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm_gen_backend.hpp"
#include "llvm/llvm_compat.hpp"

using namespace llvm;

namespace gbe {

class LowerHalf : public FunctionPass {
public:
  static char ID;
  LowerHalf() : FunctionPass(ID) {}
  virtual StringRef getPassName() const { return "Calculate with float instead of half"; }

  virtual bool runOnFunction(Function &F) {
    std::vector<Instruction *> list;
    for (Instruction &I : instructions(F))
      if (isHalf(I.getType()) || any_of(I.operands(), [](const Use &U) { return isHalf(U->getType()); }))
        if (!isBridge(I)) list.push_back(&I);
    std::vector<std::pair<PHINode *, PHINode *>> phis;
    for (Instruction *I : list) {
      IRBuilder<> B(I);
      if (auto *phi = dyn_cast<PHINode>(I)) {
        PHINode *bits = B.CreatePHI(integers(I->getType()), phi->getNumIncomingValues());
        phis.push_back({phi, bits});
        B.SetInsertPoint(I->getParent(), I->getParent()->getFirstInsertionPt());
        I->replaceAllUsesWith(B.CreateBitCast(bits, I->getType()));
        continue;
      }
      Value *result = lower(B, *I);
      if (result == I) continue;
      if (result) I->replaceAllUsesWith(result);
      I->eraseFromParent();
    }
    for (auto &[phi, bits] : phis) {
      for (uint32_t i = 0; i < phi->getNumIncomingValues(); ++i) {
        IRBuilder<> B(phi->getIncomingBlock(i)->getTerminator());
        // A block may be there twice, with the same value
        const int known = bits->getBasicBlockIndex(phi->getIncomingBlock(i));
        bits->addIncoming(known >= 0 ? bits->getIncomingValue(known) : toBits(B, phi->getIncomingValue(i)),
                          phi->getIncomingBlock(i));
      }
      phi->eraseFromParent();
    }
    return !list.empty();
  }

private:
  static bool isHalf(const Type *type) { return type->getScalarType()->isHalfTy(); }
  static Type *integers(Type *type) { return type->getWithNewType(Type::getInt16Ty(type->getContext())); }
  static Type *floats(Type *type) { return type->getWithNewType(Type::getFloatTy(type->getContext())); }

  /*! What may stay: the backend knows these instructions */
  static bool isBridge(const Instruction &I) {
    const Type *from = I.getNumOperands() ? I.getOperand(0)->getType()->getScalarType() : nullptr;
    const Type *to = I.getType()->getScalarType();
    if (isa<FPExtInst>(I)) return to->isFloatTy();
    if (isa<FPTruncInst>(I)) return from->isFloatTy();
    return isa<BitCastInst>(I) && (from->isIntegerTy(16) || to->isIntegerTy(16));
  }

  static Value *toBits(IRBuilder<> &B, Value *x) {
    Type *type = integers(x->getType());
    if (auto *cast = dyn_cast<BitCastInst>(x); cast && cast->getSrcTy() == type) return cast->getOperand(0);
    if (auto *constant = dyn_cast<Constant>(x))
      return ConstantFoldCastOperand(Instruction::BitCast, constant, type, B.GetInsertBlock()->getDataLayout());
    return B.CreateBitCast(x, type);
  }
  static Value *toFloat(IRBuilder<> &B, Value *x) {
    return isHalf(x->getType()) ? B.CreateFPExt(x, floats(x->getType())) : x;
  }

  /*! The float that gives the same half as the exact number: f if it is exact, else the one of the two floats around the
   * number that is odd. It is never in the middle between two halves. "away": f is farther from 0 than the number */
  static Value *roundToOdd(IRBuilder<> &B, Value *f, Value *isInexact, Value *away) {
    Type *type = f->getType()->getWithNewType(B.getInt32Ty());
    Value *odd = B.CreateOr(B.CreateSub(B.CreateBitCast(f, type), B.CreateZExt(away, type)), ConstantInt::get(type, 1));
    return B.CreateSelect(isInexact, B.CreateBitCast(odd, f->getType()), f);
  }
  static Value *fromDouble(IRBuilder<> &B, Value *x) {
    Value *f = B.CreateFPTrunc(x, floats(x->getType())), *back = B.CreateFPExt(f, x->getType());
    Value *away =
        B.CreateFCmpOGT(B.CreateUnaryIntrinsic(Intrinsic::fabs, back), B.CreateUnaryIntrinsic(Intrinsic::fabs, x));
    return roundToOdd(B, f, B.CreateFCmpONE(back, x), away);
  }
  /*! The product is exact. What the sum loses is a float too */
  static Value *fma(IRBuilder<> &B, Value *a, Value *b, Value *c) {
    Value *product = B.CreateFMul(a, b), *sum = B.CreateFAdd(product, c), *part = B.CreateFSub(sum, product);
    Value *lost = B.CreateFAdd(B.CreateFSub(product, B.CreateFSub(sum, part)), B.CreateFSub(c, part));
    Value *zero = Constant::getNullValue(sum->getType());
    Value *away = B.CreateICmpNE(B.CreateFCmpOLT(lost, zero), B.CreateFCmpOLT(sum, zero));
    return roundToOdd(B, sum, B.CreateFCmpONE(lost, zero), away);
  }

  /*! The hardware may be wrong in the last bit, and then a number near the middle between two halves is rounded to the
   * wrong side. The middles have 12 bits, so the square of the nearest number with 12 bits is exact: it tells the side */
  static Value *sqrt(IRBuilder<> &B, Value *x) {
    Type *type = x->getType()->getWithNewType(B.getInt32Ty());
    const auto number = [&](uint32_t n) { return ConstantInt::get(type, n); };
    Value *root = B.CreateBitCast(B.CreateUnaryIntrinsic(Intrinsic::sqrt, x), type);
    Value *near = B.CreateAnd(B.CreateAdd(root, number(0x800)), number(0xfffff000));
    Value *f = B.CreateBitCast(near, x->getType()), *square = B.CreateFMul(f, f);
    Value *above = B.CreateSub(near, B.CreateZExt(B.CreateFCmpOGT(square, x), type));
    return B.CreateBitCast(B.CreateAdd(above, B.CreateZExt(B.CreateFCmpOLT(square, x), type)), x->getType());
  }

  /*! The new value of I, I itself if it has to stay, nullptr without a value */
  static Value *lower(IRBuilder<> &B, Instruction &I) {
    Type *type = I.getType();
    const auto half = [&](Value *x) { return B.CreateFPTrunc(x, type); };
    const auto bits = [&](uint32_t i) { return toBits(B, I.getOperand(i)); };
    const auto number = [&](uint32_t i) { return toFloat(B, I.getOperand(i)); };
    const auto fromBits = [&](Value *x) { return isHalf(type) ? B.CreateBitCast(x, type) : x; };

    if (auto *load = dyn_cast<LoadInst>(&I)) {
      LoadInst *result =
          B.CreateAlignedLoad(integers(type), load->getPointerOperand(), load->getAlign(), load->isVolatile());
      return fromBits(result);
    }
    if (auto *store = dyn_cast<StoreInst>(&I)) {
      B.CreateAlignedStore(bits(0), store->getPointerOperand(), store->getAlign(), store->isVolatile());
      return nullptr;
    }
    if (isa<SelectInst>(I)) return fromBits(B.CreateSelect(I.getOperand(0), bits(1), bits(2)));
    if (isa<FreezeInst>(I)) return fromBits(B.CreateFreeze(bits(0)));
    if (isa<ExtractElementInst>(I)) return fromBits(B.CreateExtractElement(bits(0), I.getOperand(1)));
    if (isa<InsertElementInst>(I)) return fromBits(B.CreateInsertElement(bits(0), bits(1), I.getOperand(2)));
    if (auto *shuffle = dyn_cast<ShuffleVectorInst>(&I))
      return fromBits(B.CreateShuffleVector(bits(0), bits(1), shuffle->getShuffleMask()));
    if (I.getOpcode() == Instruction::FNeg)
      return fromBits(B.CreateXor(bits(0), ConstantInt::get(integers(type), 0x8000)));
    if (I.isBinaryOp()) return half(B.CreateBinOp(Instruction::BinaryOps(I.getOpcode()), number(0), number(1)));
    if (auto *compare = dyn_cast<FCmpInst>(&I)) return B.CreateFCmp(compare->getPredicate(), number(0), number(1));
    if (auto *cast = dyn_cast<CastInst>(&I)) {
      Value *x = I.getOperand(0);
      if (isa<BitCastInst>(I))
        return isHalf(type) ? fromBits(B.CreateBitCast(x, integers(type))) : B.CreateBitCast(bits(0), type);
      if (!isHalf(type)) return B.CreateCast(cast->getOpcode(), number(0), type); // also to double
      if (isa<FPTruncInst>(I)) return half(fromDouble(B, x));
      // Integers that a float cannot hold are too large for half in any case
      return half(B.CreateCast(cast->getOpcode(), x, floats(type)));
    }
    if (auto *call = dyn_cast<IntrinsicInst>(&I)) {
      const Intrinsic::ID id = call->getIntrinsicID();
      if (id == Intrinsic::fabs) return fromBits(B.CreateAnd(bits(0), ConstantInt::get(integers(type), 0x7fff)));
      if (id == Intrinsic::sqrt) return half(sqrt(B, number(0)));
      if (id == Intrinsic::fma) return half(fma(B, number(0), number(1), number(2)));
      if (isHalf(type) && isHalf(I.getOperand(0)->getType())) {
        std::vector<Value *> args;
        for (Value *arg : call->args()) args.push_back(toFloat(B, arg));
        return half(B.CreateIntrinsic(id, {floats(type)}, args));
      }
    }
    return &I;
  }
};
char LowerHalf::ID = 0;
FunctionPass *createLowerHalfPass() { return new LowerHalf(); }

} // namespace gbe
