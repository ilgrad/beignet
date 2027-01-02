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
 *         Heldge RHodin <alice.rhodin@alice-dsl.net>
 */

/**
 * \file llvm_passes.cpp
 * \author Benjamin Segovia <benjamin.segovia@intel.com>
 * \author Heldge RHodin <alice.rhodin@alice-dsl.net>
 */

/* THIS CODE IS DERIVED FROM GPL LLVM PTX BACKEND. CODE IS HERE:
 * http://sourceforge.net/scm/?type=git&group_id=319085
 * Note that however, the original author, Heldge Rhodin, granted me (Benjamin
 * Segovia) the right to use another license for it (MIT here)
 */

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm_includes.hpp"

#include "llvm/llvm_gen_backend.hpp"
#include "ir/unit.hpp"
#include "llvm/ADT/StringMap.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/NoFolder.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

using namespace llvm;
using namespace llvm::PatternMatch;
template class cfg::Update<BasicBlock *>;
namespace gbe {
bool isKernelFunction(const llvm::Function &F) {
  // clang 21 and newer put the body of a kernel into this function, with the
  // same metadata; the kernel itself calls it and gets it inlined.
  if (F.getName().starts_with("__clang_ocl_kern_imp_")) return false;
  return F.getMetadata("kernel_arg_name") != NULL;
}

OCLInstrinsic findIntrinsic(StringRef name) {
  static const StringMap<OCLInstrinsic> intrinsics = {
#define DECL_LLVM_GEN_FUNCTION(ID, NAME) {#NAME, GEN_OCL_##ID},
#define DECL_LLVM_GEN_OVERLOAD DECL_LLVM_GEN_FUNCTION
#include "llvm_gen_ocl_function.hxx"
#undef DECL_LLVM_GEN_OVERLOAD
#undef DECL_LLVM_GEN_FUNCTION
  };
  auto it = intrinsics.find(name);
  if (it == intrinsics.end() && name.starts_with("_Z")) {
    const std::string plain = demangle(name);
    it = intrinsics.find(StringRef(plain).split('(').first);
  }
  return it == intrinsics.end() ? GEN_OCL_NOT_FOUND : it->second;
}

bool hasUniformGroups(const Function &kernel) {
  const Attribute attribute = kernel.getFnAttribute("uniform-work-group-size");
  return attribute.isValid() && attribute.getValueAsString() != "false";
}

uint32_t getAlignmentByte(const DataLayout &DL, Type *type) {
  return type->isIntegerTy(1) ? 2 : DL.getABITypeAlign(type).value();
}

uint32_t getTypeByteSize(const DataLayout &DL, Type *type) {
  // The backend keeps booleans as 16-bit numbers
  return type->isIntegerTy(1) ? 2 : DL.getTypeAllocSize(type).getFixedValue();
}

Type *getEltType(Type *eltTy, uint32_t index) {
  Type *elementType = NULL;
  if (ArrayType *arrTy = dyn_cast<ArrayType>(eltTy))
    elementType = arrTy->getElementType();
  else if (FixedVectorType *vecTy = dyn_cast<FixedVectorType>(eltTy))
    elementType = vecTy->getElementType();
  else if (StructType *structTy = dyn_cast<StructType>(eltTy))
    elementType = structTy->getTypeAtIndex(index);
  GBE_ASSERT(elementType);
  return elementType;
}

static int32_t getElementOffset(const DataLayout &DL, Type *type, int32_t index) {
  if (auto *structure = dyn_cast<StructType>(type)) return DL.getStructLayout(structure)->getElementOffset(index);
  return index * int32_t(getTypeByteSize(DL, getEltType(type)));
}

class GenRemoveGEPPasss : public FunctionPass {

public:
  static char ID;
  GenRemoveGEPPasss() : FunctionPass(ID) {}
  void getAnalysisUsage(AnalysisUsage &AU) const { AU.setPreservesCFG(); }

  virtual StringRef getPassName() const { return "SPIR backend: insert special spir instructions"; }

  bool simplifyGEPInstructions(GetElementPtrInst *GEPInst);

  virtual bool runOnFunction(Function &F) {
    bool changedAnyBlock = false;
    for (BasicBlock &BB : F) {
      for (Instruction &I : make_early_inc_range(BB))
        if (GetElementPtrInst *gep = dyn_cast<GetElementPtrInst>(&I))
          changedAnyBlock = (simplifyGEPInstructions(gep) | changedAnyBlock);
    }
    return changedAnyBlock;
  }
};

char GenRemoveGEPPasss::ID = 0;

bool GenRemoveGEPPasss::simplifyGEPInstructions(GetElementPtrInst *GEPInst) {
  // No folding: the address of a global must stay an instruction, because
  // constant expressions have already been expanded when this pass runs.
  const DataLayout &DL = GEPInst->getDataLayout();
  IRBuilder<NoFolder> B(GEPInst);
  Type *intPtrTy = B.getInt32Ty();
  // Build "base + (all offsets)", also through a chain of GEPs. Memory is
  // addressed relative to the base, so the last addition is not needed then.
  Value *base = GEPInst->getPointerOperand();
  Value *offsets = NULL;
  if (IntToPtrInst *cast = dyn_cast<IntToPtrInst>(base))
    if (BinaryOperator *add = dyn_cast<BinaryOperator>(cast->getOperand(0)))
      if (add->getOpcode() == Instruction::Add && add->getType() == intPtrTy)
        if (PtrToIntInst *origin = dyn_cast<PtrToIntInst>(add->getOperand(0))) {
          base = origin->getPointerOperand();
          offsets = add->getOperand(1);
        }
  Value *addr = B.CreatePtrToInt(base, intPtrTy);
  // Type the current index selects from. The first index has none: it steps
  // over whole source elements.
  Type *eltTy = NULL;
  int32_t constantOffset = 0;

  for (uint32_t op = 1; op < GEPInst->getNumOperands(); ++op) {
    Value *index = GEPInst->getOperand(op);
    Type *nextTy;
    if (ConstantInt *c = dyn_cast<ConstantInt>(index)) {
      const int32_t i = c->getSExtValue();
      if (eltTy == NULL) {
        nextTy = GEPInst->getSourceElementType();
        constantOffset += i * (int32_t)getTypeByteSize(DL, nextTy);
      } else {
        nextTy = getEltType(eltTy, i);
        constantOffset += getElementOffset(DL, eltTy, i);
      }
    } else {
      // only arrays and vectors here, all elements have the same size
      nextTy = eltTy ? getEltType(eltTy) : GEPInst->getSourceElementType();
      const uint32_t size = getTypeByteSize(DL, nextTy);
      Value *offset = B.CreateSExtOrTrunc(index, intPtrTy);
      if (size != 1) {
        if (std::has_single_bit(size))
          offset = B.CreateShl(offset, std::countr_zero(size));
        else
          offset = B.CreateMul(ConstantInt::get(intPtrTy, size), offset);
      }
      offsets = offsets ? B.CreateAdd(offsets, offset) : offset;
    }
    eltTy = nextTy;
  }

  if (constantOffset != 0) {
    Value *offset = ConstantInt::get(intPtrTy, (int64_t)constantOffset, true);
    offsets = offsets ? B.CreateAdd(offsets, offset) : offset;
  }
  if (offsets != NULL) addr = B.CreateAdd(addr, offsets);

  GEPInst->replaceAllUsesWith(B.CreateIntToPtr(addr, GEPInst->getType()));
  GEPInst->eraseFromParent();
  return true;
}

FunctionPass *createRemoveGEPPass(void) { return new GenRemoveGEPPasss(); }

/* LLVM >= 8 emits `fneg` as a UnaryOperator and LLVM >= 10 may emit
   * `freeze`; neither the scalarizer nor the Gen writer knows them, and in
   * release builds the NOT_SUPPORTED assert is compiled out, leaving a
   * dangling register. Rewrite them into forms the backend handles:
   *   fneg x   -> fsub -0.0, x   (bit-identical: flips only the sign bit)
   *   freeze x -> x
   * InstCombine canonicalizes fsub -0.0 back to fneg, so this must run after
   * the last InstCombine and before each Scalarize pass. */
class LowerUnaryOps : public FunctionPass {
  static Type *integerLike(Type *Ty) {
    Type *Int = IntegerType::get(Ty->getContext(), Ty->getScalarSizeInBits());
    return Ty->isVectorTy() ? (Type *)FixedVectorType::get(Int, cast<FixedVectorType>(Ty)->getNumElements()) : Int;
  }
  // Is the value used for calculations, and not only stored or passed on?
  static bool isArithmetic(const Instruction *I, int depth) {
    if (isa<PHINode>(I) || isa<SelectInst>(I) || isa<ExtractElementInst>(I) || isa<InsertElementInst>(I) ||
        isa<ShuffleVectorInst>(I))
      return depth < 4 &&
             all_of(I->users(), [=](const User *U) { return isArithmetic(cast<Instruction>(U), depth + 1); });
    return !isa<StoreInst>(I) && !isa<BitCastInst>(I) && !isa<FreezeInst>(I) && !isa<ReturnInst>(I);
  }
  // The bits of a float. InstCombine makes fabs and fneg out of operations on
  // the sign bit, but the hardware flushes denormals in them. So they have to
  // become integer operations again, unless the result goes into another float
  // operation, which would flush it anyway.
  static Value *floatBits(IRBuilder<> &B, Value *V) {
    Type *Int = integerLike(V->getType());
    const APInt sign = APInt::getSignMask(Int->getScalarSizeInBits());
    Value *X;
    if (match(V, m_FAbs(m_Value(X)))) return B.CreateAnd(floatBits(B, X), ConstantInt::get(Int, ~sign));
    if (match(V, m_FNeg(m_Value(X)))) return B.CreateXor(floatBits(B, X), ConstantInt::get(Int, sign));
    return B.CreateBitCast(V, Int);
  }
  /* Integer intrinsics InstCombine forms from idioms since LLVM 12 */
  /* Bit counts: the Gen writer handles ctpop/ctlz/cttz only on scalar
     * i32 (ctpop maps to CBIT, which always yields u32). Since LLVM 12 the
     * optimizer forms them from plain loops (e.g. a log2 while-loop), at any
     * width and on vectors, so reduce everything else to scalar i32 calls. */
  static Value *bitCount32(IRBuilder<> &B, Intrinsic::ID id, Value *x32) {
    Module *M = B.GetInsertBlock()->getModule();
    Function *F = Intrinsic::getOrInsertDeclaration(M, id, {B.getInt32Ty()});
    if (id == Intrinsic::ctpop) return B.CreateCall(F, {x32});
    return B.CreateCall(F, {x32, B.getFalse()}); // defined for 0: 32
  }
  static Value *bitCountScalar(IRBuilder<> &B, Intrinsic::ID id, Value *x) {
    Type *Ty = x->getType();
    unsigned w = Ty->getIntegerBitWidth();
    if (w == 64) {
      Value *lo = B.CreateTrunc(x, B.getInt32Ty());
      Value *hi = B.CreateTrunc(B.CreateLShr(x, 32), B.getInt32Ty());
      Value *r;
      if (id == Intrinsic::ctpop)
        r = B.CreateAdd(bitCount32(B, id, lo), bitCount32(B, id, hi));
      else {
        // ctlz: hi != 0 ? ctlz(hi) : 32 + ctlz(lo); cttz mirrored
        bool lz = id == Intrinsic::ctlz;
        Value *first = lz ? hi : lo, *second = lz ? lo : hi;
        r = B.CreateSelect(B.CreateICmpNE(first, B.getInt32(0)), bitCount32(B, id, first),
                           B.CreateAdd(B.getInt32(32), bitCount32(B, id, second)));
      }
      return B.CreateZExt(r, Ty);
    }
    if (w == 32) return bitCount32(B, id, x);
    // Narrow: count on the zero-extended value. ctlz over-counts the
    // 32-w leading zeros; cttz of a zero input must give w, not 32.
    Value *x32 = B.CreateZExt(x, B.getInt32Ty());
    Value *r;
    if (id == Intrinsic::ctlz)
      r = B.CreateSub(bitCount32(B, id, x32), B.getInt32(32 - w));
    else if (id == Intrinsic::cttz)
      r = bitCount32(B, id, B.CreateOr(x32, B.getInt32(1u << w)));
    else
      r = bitCount32(B, id, x32);
    return B.CreateTrunc(r, Ty);
  }
  static Value *lowerBitCount(IntrinsicInst *II) {
    IRBuilder<> B(II);
    Value *x = II->getArgOperand(0);
    Intrinsic::ID id = II->getIntrinsicID();
    auto *VTy = dyn_cast<FixedVectorType>(x->getType());
    if (!VTy) return bitCountScalar(B, id, x);
    Value *res = UndefValue::get(VTy);
    for (unsigned i = 0; i < VTy->getNumElements(); ++i)
      res = B.CreateInsertElement(res, bitCountScalar(B, id, B.CreateExtractElement(x, i)), i);
    return res;
  }
  static bool needsBitCountLowering(IntrinsicInst *II) {
    Type *Ty = II->getArgOperand(0)->getType();
    unsigned w = Ty->getScalarSizeInBits();
    // i128 (OpenCL's reserved `long long`) has no Gen lowering at all:
    // leave it for the Gen writer to report as unsupported.
    if (w > 64) return false;
    if (Ty->isVectorTy()) return true;
    // scalar i32 ctpop/ctlz/cttz and i8/i16 ctlz/cttz are native
    if (II->getIntrinsicID() == Intrinsic::ctpop) return w != 32;
    return w != 32 && w != 16 && w != 8;
  }
  /* Test the bits of a float against the classes in "test" */
  static Value *lowerFPClass(IRBuilder<> &B, Value *x, FPClassTest test) {
    Type *FTy = x->getType();
    const fltSemantics &sem = FTy->getScalarType()->getFltSemantics();
    Type *ITy = FTy->getWithNewType(B.getIntNTy(FTy->getScalarSizeInBits()));
    auto K = [&](const APInt &v) { return ConstantInt::get(ITy, v); };
    const APInt inf = APFloat::getInf(sem).bitcastToAPInt();
    const APInt quiet = APFloat::getQNaN(sem).bitcastToAPInt();
    const APInt normal = APFloat::getSmallestNormalized(sem).bitcastToAPInt();
    const APInt one(inf.getBitWidth(), 1);
    Value *bits = B.CreateBitCast(x, ITy);
    Value *mag = B.CreateAnd(bits, K(APInt::getSignedMaxValue(inf.getBitWidth())));
    Value *neg = B.CreateICmpSLT(bits, Constant::getNullValue(ITy));
    Value *res = Constant::getNullValue(neg->getType());
    // magnitudes in [from, to): of either sign, or only of the one asked for
    auto range = [&](const APInt &from, const APInt &to, bool ifNeg, bool ifPos) {
      if (!ifNeg && !ifPos) return;
      Value *in = B.CreateICmpULT(B.CreateSub(mag, K(from)), K(to - from));
      if (!ifPos) in = B.CreateAnd(in, neg);
      if (!ifNeg) in = B.CreateAnd(in, B.CreateNot(neg));
      res = B.CreateOr(res, in);
    };
    range(APInt(inf.getBitWidth(), 0), one, test & fcNegZero, test & fcPosZero);
    range(one, normal, test & fcNegSubnormal, test & fcPosSubnormal);
    range(normal, inf, test & fcNegNormal, test & fcPosNormal);
    range(inf, inf + 1, test & fcNegInf, test & fcPosInf);
    range(inf + 1, quiet, test & fcSNan, test & fcSNan);
    range(quiet, APInt::getSignedMinValue(inf.getBitWidth()), test & fcQNan, test & fcQNan);
    return res;
  }
  /* Arithmetic with an overflow flag. InstCombine forms the multiplications
     * from (ulong)a * b >> 32 == 0. Returns {result, flag}. */
  static std::pair<Value *, Value *> lowerOverflow(IntrinsicInst *II) {
    IRBuilder<> B(II);
    Value *a = II->getArgOperand(0), *b = II->getArgOperand(1);
    Type *Ty = a->getType();
    Value *zero = Constant::getNullValue(Ty);
    const unsigned w = Ty->getScalarSizeInBits();
    const Intrinsic::ID id = II->getIntrinsicID();
    if (id == Intrinsic::sadd_with_overflow) {
      Value *r = B.CreateAdd(a, b);
      return {r, B.CreateICmpSLT(B.CreateAnd(B.CreateXor(a, r), B.CreateXor(b, r)), zero)};
    }
    if (id == Intrinsic::ssub_with_overflow) {
      Value *r = B.CreateSub(a, b);
      return {r, B.CreateICmpSLT(B.CreateAnd(B.CreateXor(a, b), B.CreateXor(a, r)), zero)};
    }
    const bool isSigned = id == Intrinsic::smul_with_overflow;
    if (w <= 32) {
      Type *wideTy = Ty->getWithNewBitWidth(2 * w);
      Value *wide = B.CreateMul(B.CreateIntCast(a, wideTy, isSigned), B.CreateIntCast(b, wideTy, isSigned));
      Value *r = B.CreateTrunc(wide, Ty);
      if (isSigned) return {r, B.CreateICmpNE(wide, B.CreateSExt(r, wideTy))};
      return {r, B.CreateICmpNE(B.CreateTrunc(B.CreateLShr(wide, w), Ty), zero)};
    }
    // divide back, by 1 where a is 0
    Value *r = B.CreateMul(a, b);
    Value *isZero = B.CreateICmpEQ(a, zero);
    Value *d = B.CreateSelect(isZero, ConstantInt::get(Ty, 1), a);
    Value *q = isSigned ? B.CreateSDiv(r, d) : B.CreateUDiv(r, d);
    Value *flag = B.CreateAnd(B.CreateNot(isZero), B.CreateICmpNE(q, b));
    if (isSigned)
      flag = B.CreateOr(flag, B.CreateAnd(B.CreateICmpEQ(a, Constant::getAllOnesValue(Ty)),
                                          B.CreateICmpEQ(b, ConstantInt::get(Ty, APInt::getSignedMinValue(w)))));
    return {r, flag};
  }
  /* The hardware rounds up to half of the quotients the wrong way and takes longer than two multiplications.
   * x * high + x * low, where high + low is 1 / c with twice the precision, rounds nearly all of them right.
   * Both parts have the same sign, so an infinity stays one. */
  static bool isConstantDivision(const Instruction &I) {
    const APFloat *c;
    if (I.getOpcode() != Instruction::FDiv || !I.getType()->isFloatTy() || !match(I.getOperand(1), m_APFloat(c)))
      return false;
    return c->isFiniteNonZero() && std::abs(ilogb(*c)) < 64;
  }
  static Value *multiplyByInverse(Instruction *I) {
    IRBuilder<> B(I);
    Value *x = I->getOperand(0);
    const APFloat &c = cast<ConstantFP>(I->getOperand(1))->getValueAPF();
    APFloat high = APFloat::getOne(c.getSemantics());
    high.divide(c, APFloat::rmTowardZero);
    const double low = 1 / double(c.convertToFloat()) - high.convertToFloat();
    Value *rest = B.CreateFMul(x, ConstantFP::get(I->getType(), low));
    return B.CreateIntrinsic(Intrinsic::fma, {I->getType()}, {x, ConstantFP::get(I->getType(), high), rest});
  }
  static Value *lowerIntrinsic(IntrinsicInst *II) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::ctpop:
    case Intrinsic::ctlz:
    case Intrinsic::cttz: return lowerBitCount(II);
    default: break;
    }
    IRBuilder<> B(II);
    Value *a = II->getArgOperand(0);
    Value *b = II->arg_size() > 1 ? II->getArgOperand(1) : nullptr;
    switch (II->getIntrinsicID()) {
    case Intrinsic::ptr_annotation: return a; // a hint
    case Intrinsic::abs:
      return B.CreateSelect(B.CreateICmpSLT(a, Constant::getNullValue(a->getType())), B.CreateNeg(a), a);
    case Intrinsic::smin: return B.CreateSelect(B.CreateICmpSLT(a, b), a, b);
    case Intrinsic::smax: return B.CreateSelect(B.CreateICmpSGT(a, b), a, b);
    case Intrinsic::umin: return B.CreateSelect(B.CreateICmpULT(a, b), a, b);
    case Intrinsic::umax: return B.CreateSelect(B.CreateICmpUGT(a, b), a, b);
    case Intrinsic::fshl:
    case Intrinsic::fshr: {
      Type *Ty = a->getType();
      Value *c = II->getArgOperand(2);
      unsigned w = Ty->getScalarSizeInBits();
      bool left = II->getIntrinsicID() == Intrinsic::fshl;
      if (isPowerOf2_32(w)) {
        // All shift counts stay below w, so no case needs a selection.
        Value *mask = ConstantInt::get(Ty, w - 1);
        Value *sh = B.CreateAnd(c, mask);
        if (a == b) {
          Value *inv = B.CreateAnd(B.CreateNeg(c), mask);
          return B.CreateOr(B.CreateShl(a, left ? sh : inv), B.CreateLShr(a, left ? inv : sh));
        }
        Value *rest = B.CreateXor(sh, mask); // w - 1 - sh
        return left ? B.CreateOr(B.CreateShl(a, sh), B.CreateLShr(B.CreateLShr(b, 1), rest))
                    : B.CreateOr(B.CreateShl(B.CreateShl(a, 1), rest), B.CreateLShr(b, sh));
      }
      Value *W = ConstantInt::get(Ty, w);
      Value *sh = B.CreateURem(c, W);
      Value *inv = B.CreateSub(W, sh);
      Value *hi = B.CreateShl(a, left ? sh : inv);
      Value *lo = B.CreateLShr(b, left ? inv : sh);
      Value *isZero = B.CreateICmpEQ(sh, Constant::getNullValue(Ty));
      return B.CreateSelect(isZero, left ? a : b, B.CreateOr(hi, lo));
    }
    case Intrinsic::copysign: {
      // (|a| bits) | (sign bit of b)
      Type *FTy = a->getType();
      Type *ITy = integerLike(FTy);
      APInt sign = APInt::getSignMask(FTy->getScalarSizeInBits());
      Value *mag = B.CreateAnd(floatBits(B, a), ConstantInt::get(ITy, ~sign));
      Value *sgn = B.CreateAnd(floatBits(B, b), ConstantInt::get(ITy, sign));
      return B.CreateBitCast(B.CreateOr(mag, sgn), FTy);
    }
    case Intrinsic::uadd_sat: {
      Value *s = B.CreateAdd(a, b);
      return B.CreateSelect(B.CreateICmpULT(s, a), Constant::getAllOnesValue(a->getType()), s);
    }
    case Intrinsic::usub_sat:
      return B.CreateSelect(B.CreateICmpUGT(a, b), B.CreateSub(a, b), Constant::getNullValue(a->getType()));
    case Intrinsic::sadd_sat:
    case Intrinsic::ssub_sat: {
      Type *Ty = a->getType();
      const unsigned w = Ty->getScalarSizeInBits();
      const bool add = II->getIntrinsicID() == Intrinsic::sadd_sat;
      Value *s = add ? B.CreateAdd(a, b) : B.CreateSub(a, b);
      Value *signs = B.CreateAnd(B.CreateXor(a, s), B.CreateXor(b, add ? s : a));
      Value *overflow = B.CreateICmpSLT(signs, Constant::getNullValue(Ty));
      Value *limit = B.CreateXor(B.CreateAShr(a, w - 1), ConstantInt::get(Ty, APInt::getSignedMaxValue(w)));
      return B.CreateSelect(overflow, limit, s);
    }
    case Intrinsic::scmp:
    case Intrinsic::ucmp: {
      const bool sgn = II->getIntrinsicID() == Intrinsic::scmp;
      Value *gt = sgn ? B.CreateICmpSGT(a, b) : B.CreateICmpUGT(a, b);
      Value *lt = sgn ? B.CreateICmpSLT(a, b) : B.CreateICmpULT(a, b);
      Type *Ty = II->getType();
      return B.CreateSelect(gt, ConstantInt::get(Ty, 1),
                            B.CreateSelect(lt, Constant::getAllOnesValue(Ty), Constant::getNullValue(Ty)));
    }
    case Intrinsic::bitreverse: {
      // LLVM also makes other widths, like 5 for the rotation of a single bit
      const unsigned narrow = a->getType()->getScalarSizeInBits(), w = PowerOf2Ceil(narrow);
      Type *Ty = a->getType()->getWithNewBitWidth(w);
      a = B.CreateZExt(a, Ty);
      for (unsigned step = 1; step < w; step *= 2) {
        Constant *mask = ConstantInt::get(Ty, APInt::getSplat(w, APInt::getLowBitsSet(2 * step, step)));
        a = B.CreateOr(B.CreateAnd(B.CreateLShr(a, step), mask), B.CreateShl(B.CreateAnd(a, mask), step));
      }
      return B.CreateTrunc(B.CreateLShr(a, w - narrow), II->getType());
    }
    case Intrinsic::vector_reduce_add:
    case Intrinsic::vector_reduce_mul:
    case Intrinsic::vector_reduce_and:
    case Intrinsic::vector_reduce_or:
    case Intrinsic::vector_reduce_xor: { // clang forms them in our library
      const auto opcode = Instruction::BinaryOps(getArithmeticReductionInstruction(II->getIntrinsicID()));
      Value *r = B.CreateExtractElement(a, uint64_t(0));
      for (unsigned i = 1; i < cast<FixedVectorType>(a->getType())->getNumElements(); ++i)
        r = B.CreateBinOp(opcode, r, B.CreateExtractElement(a, i));
      return r;
    }
    case Intrinsic::nearbyint:
    case Intrinsic::roundeven: return B.CreateUnaryIntrinsic(Intrinsic::rint, a);
    case Intrinsic::is_fpclass: return lowerFPClass(B, a, (FPClassTest)cast<ConstantInt>(b)->getZExtValue());
    case Intrinsic::minimumnum:
    case Intrinsic::maximumnum:
    case Intrinsic::minnum:
    case Intrinsic::maxnum: {
      // IEEE minNum/maxNum: if one operand is NaN, return the other.
      bool isMin = II->getIntrinsicID() == Intrinsic::minnum || II->getIntrinsicID() == Intrinsic::minimumnum;
      Value *pick = B.CreateSelect(isMin ? B.CreateFCmpOLT(a, b) : B.CreateFCmpOGT(a, b), a, b);
      return B.CreateSelect(B.CreateFCmpUNO(b, b), a, pick);
    }
    default: return II;
    }
  }

public:
  static char ID;
  LowerUnaryOps() : FunctionPass(ID) {}
  virtual bool runOnFunction(Function &F) {
    SmallVector<Instruction *, 16> worklist;
    SmallVector<IntrinsicInst *, 4> overflows;
    // Hints for the optimizer, such as llvm.assume and the alias scopes of
    // "restrict" pointers, are no code.
    bool changed = false;
    for (auto &BB : F)
      for (auto &I : make_early_inc_range(BB)) {
        IntrinsicInst *II = dyn_cast<IntrinsicInst>(&I);
        if (II && II->getType()->isVoidTy() &&
            (II->isAssumeLikeIntrinsic() || II->getIntrinsicID() == Intrinsic::donothing)) {
          II->eraseFromParent();
          changed = true;
        }
      }
    for (auto &BB : F)
      for (auto &I : make_early_inc_range(BB)) {
        if (!match(&I, m_FNeg(m_Value())) && !match(&I, m_FAbs(m_Value()))) continue;
        Value *bits = nullptr;
        for (Use &U : make_early_inc_range(I.uses())) {
          if (isArithmetic(cast<Instruction>(U.getUser()), 0)) continue;
          if (!bits) {
            IRBuilder<> B(&I);
            bits = B.CreateBitCast(floatBits(B, &I), I.getType());
          }
          U.set(bits);
          changed = true;
        }
        if (I.use_empty()) I.eraseFromParent();
      }
    for (auto &BB : F)
      for (auto &I : BB) {
        if (I.getOpcode() == Instruction::FNeg ||
            (isa<SIToFPInst>(I) && I.getOperand(0)->getType()->isIntOrIntVectorTy(1)))
          worklist.push_back(&I);
        // trunc to i1 keeps the lowest bit only, the Gen writer would test
        // the whole value. InstCombine forms it from (x & 1) != 0.
        else if (isa<TruncInst>(I) && I.getType()->isIntOrIntVectorTy(1))
          worklist.push_back(&I);
        else if (I.getOpcode() == Instruction::PtrToAddr || isConstantDivision(I))
          worklist.push_back(&I);
        else if (IntrinsicInst *II = dyn_cast<IntrinsicInst>(&I)) {
          switch (II->getIntrinsicID()) {
          case Intrinsic::ptr_annotation:
          case Intrinsic::abs:
          case Intrinsic::smin:
          case Intrinsic::smax:
          case Intrinsic::umin:
          case Intrinsic::umax:
          case Intrinsic::fshl:
          case Intrinsic::fshr:
          case Intrinsic::copysign:
          case Intrinsic::minnum:
          case Intrinsic::maxnum:
          case Intrinsic::minimumnum:
          case Intrinsic::maximumnum:
          case Intrinsic::uadd_sat:
          case Intrinsic::usub_sat:
          case Intrinsic::sadd_sat:
          case Intrinsic::ssub_sat:
          case Intrinsic::scmp:
          case Intrinsic::ucmp:
          case Intrinsic::bitreverse:
          case Intrinsic::is_fpclass:
          case Intrinsic::vector_reduce_add:
          case Intrinsic::vector_reduce_mul:
          case Intrinsic::vector_reduce_and:
          case Intrinsic::vector_reduce_or:
          case Intrinsic::vector_reduce_xor:
          case Intrinsic::nearbyint:
          case Intrinsic::roundeven: worklist.push_back(&I); break;
          case Intrinsic::ctpop:
          case Intrinsic::ctlz:
          case Intrinsic::cttz:
            if (needsBitCountLowering(II)) worklist.push_back(&I);
            break;
          case Intrinsic::umul_with_overflow:
          case Intrinsic::smul_with_overflow:
          case Intrinsic::sadd_with_overflow:
          case Intrinsic::ssub_with_overflow: overflows.push_back(II); break;
          default: break;
          }
        } else if (isa<FreezeInst>(I))
          worklist.push_back(&I);
      }
    for (IntrinsicInst *II : overflows) {
      const auto values = lowerOverflow(II);
      for (User *user : make_early_inc_range(II->users()))
        if (ExtractValueInst *part = dyn_cast<ExtractValueInst>(user)) {
          part->replaceAllUsesWith(part->getIndices()[0] == 0 ? values.first : values.second);
          part->eraseFromParent();
        }
      if (II->use_empty()) II->eraseFromParent();
      changed = true;
    }
    for (Instruction *I : worklist) {
      Value *repl;
      if (IntrinsicInst *II = dyn_cast<IntrinsicInst>(I)) {
        repl = lowerIntrinsic(II);
      } else if (I->getOpcode() == Instruction::PtrToAddr) {
        IRBuilder<> B(I);
        repl = B.CreatePtrToInt(I->getOperand(0), I->getType());
      } else if (I->getOpcode() == Instruction::FDiv) {
        repl = multiplyByInverse(I);
      } else if (isa<TruncInst>(I)) {
        IRBuilder<> B(I);
        Value *src = I->getOperand(0);
        repl = B.CreateICmpNE(B.CreateAnd(src, ConstantInt::get(src->getType(), 1)),
                              Constant::getNullValue(src->getType()));
      } else if (isa<SIToFPInst>(I)) {
        // "true" is -1 as a signed bit
        IRBuilder<> B(I);
        repl =
            B.CreateSelect(I->getOperand(0), ConstantFP::get(I->getType(), -1.0), Constant::getNullValue(I->getType()));
      } else if (I->getOpcode() == Instruction::FNeg) {
        Value *src = I->getOperand(0);
        repl = BinaryOperator::Create(Instruction::FSub, ConstantFP::getNegativeZero(src->getType()), src, "",
                                      I->getIterator());
        cast<Instruction>(repl)->copyFastMathFlags(I);
        repl->takeName(I);
      } else
        repl = I->getOperand(0);
      I->replaceAllUsesWith(repl);
      I->eraseFromParent();
    }
    return changed || !worklist.empty();
  }
};
char LowerUnaryOps::ID = 0;
FunctionPass *createLowerUnaryOpsPass() { return new LowerUnaryOps(); }

/*! The new value can share the register of the old one if it comes after the last use of it */
static void sinkUpdate(PHINode &phi, BasicBlock &latch) {
  auto *update = dyn_cast<Instruction>(phi.getIncomingValueForBlock(&latch));
  if (!update || update->getParent() != &latch || isa<PHINode>(update) || update->mayReadOrWriteMemory() ||
      isa<CallInst>(update) || !all_of(update->users(), [](const User *user) { return isa<PHINode>(user); }))
    return;
  Instruction *last = update;
  for (User *user : phi.users()) {
    auto *inst = cast<Instruction>(user);
    // The code of "a && b" compares where the result is made
    while (inst->getType()->isIntegerTy(1) && inst->hasOneUse() && !isa<PHINode>(inst->user_back()) &&
           inst->user_back()->getType()->isIntegerTy(1))
      inst = inst->user_back();
    if (inst->getParent() == &latch && !inst->isTerminator() && !isa<PHINode>(inst) && last->comesBefore(inst))
      last = inst;
  }
  if (last == update) return;
  // Not beyond the update of another variable that this one needs
  for (Value *operand : update->operands())
    if (auto *other = dyn_cast<PHINode>(operand); other && other != &phi && other->getParent() == phi.getParent()) {
      auto *next = dyn_cast<Instruction>(other->getIncomingValueForBlock(&latch));
      if (next && next->getParent() == &latch && next->comesBefore(last)) return;
    }
  update->moveAfter(last);
}

static void lowerSwitch(SwitchInst &jump) {
  BasicBlock *block = jump.getParent(), *others = jump.getDefaultDest();
  MapVector<BasicBlock *, SmallVector<APInt>> targets;
  for (auto &choice : jump.cases())
    if (choice.getCaseSuccessor() != others)
      targets[choice.getCaseSuccessor()].push_back(choice.getCaseValue()->getValue());
  if (targets.empty() || targets.size() > 16) return;

  // A target of several numbers had an edge for each of them
  const auto moveEdges = [block](BasicBlock *target, BasicBlock *from) {
    for (PHINode &phi : target->phis()) {
      Value *value = phi.getIncomingValueForBlock(block);
      phi.removeIncomingValueIf([&](unsigned i) { return phi.getIncomingBlock(i) == block; }, false);
      phi.addIncoming(value, from);
    }
  };
  Value *value = jump.getCondition();
  IRBuilder<> builder(&jump);
  BasicBlock *from = block;
  for (auto &[target, numbers] : targets) {
    llvm::sort(numbers, [](const APInt &a, const APInt &b) { return a.ult(b); });
    Value *isTarget = nullptr;
    for (size_t first = 0, last; first < numbers.size(); first = last + 1) {
      for (last = first; last + 1 < numbers.size() && numbers[last + 1] == numbers[last] + 1;) ++last;
      Value *start = builder.getInt(numbers[first]);
      Value *isInRow = first == last ? builder.CreateICmpEQ(value, start)
                                     : builder.CreateICmpULE(builder.CreateSub(value, start),
                                                             builder.getInt(numbers[last] - numbers[first]));
      isTarget = isTarget ? builder.CreateOr(isTarget, isInRow) : isInRow;
    }
    const bool isLast = target == targets.back().first;
    BasicBlock *next = isLast ? others : BasicBlock::Create(block->getContext(), "", block->getParent(), target);
    builder.CreateCondBr(isTarget, target, next);
    moveEdges(target, from);
    if (isLast) break;
    builder.SetInsertPoint(from = next);
  }
  moveEdges(others, from);
  jump.eraseFromParent();
}

/*! A row of comparisons becomes nested "if" and "else". The tree of LowerSwitch has several ways to the same target,
 *  such blocks need block numbers. */
void lowerSwitches(Function &function) {
  for (BasicBlock &block : make_early_inc_range(function))
    if (auto *jump = dyn_cast<SwitchInst>(block.getTerminator())) lowerSwitch(*jump);
}

/*! Let all ways from "sources" to the two targets go through a new block, that knows where each of them leads */
static void joinWays(ArrayRef<BasicBlock *> sources, ArrayRef<BasicBlock *> targets, DomTreeUpdater &trees, Loop *loop,
                     LoopInfo &loops) {
  BasicBlock *join = BasicBlock::Create(targets[0]->getContext(), "", targets[0]->getParent());
  IRBuilder<> builder(join);
  PHINode *isFirst = builder.CreatePHI(builder.getInt1Ty(), sources.size());
  SmallVector<DominatorTree::UpdateType, 8> updates;
  for (BasicBlock *source : sources) {
    auto *jump = dyn_cast<CondBrInst>(source->getTerminator());
    if (jump && is_contained(successors(jump), targets[0]) && is_contained(successors(jump), targets[1])) {
      builder.SetInsertPoint(jump);
      auto *compare = dyn_cast<ICmpInst>(jump->getCondition());
      if (jump->getSuccessor(0) == targets[0])
        isFirst->addIncoming(jump->getCondition(), source);
      else if (compare && compare->hasOneUse()) {
        compare->setPredicate(compare->getInversePredicate());
        isFirst->addIncoming(compare, source);
      } else
        isFirst->addIncoming(builder.CreateNot(jump->getCondition()), source);
    } else
      isFirst->addIncoming(builder.getInt1(is_contained(successors(source), targets[0])), source);
    updates.push_back({DominatorTree::Insert, source, join});
  }
  for (BasicBlock *target : targets) {
    for (PHINode &phi : target->phis()) {
      PHINode *joined = PHINode::Create(phi.getType(), sources.size(), "", join->begin());
      for (BasicBlock *source : sources) {
        const int index = phi.getBasicBlockIndex(source);
        joined->addIncoming(index < 0 ? PoisonValue::get(phi.getType()) : phi.removeIncomingValue(index, false),
                            source);
      }
      // The same value from everywhere needs no copies
      Value *common = nullptr;
      const bool isCommon = all_of(joined->operands(), [&](Value *value) {
        if (isa<PoisonValue>(value)) return true;
        if (!common) common = value;
        return common == value;
      });
      const bool isKnown = isCommon && common && all_of(sources, [&](BasicBlock *source) {
                             return !isa<Instruction>(common) ||
                                    trees.getDomTree().dominates(cast<Instruction>(common), source->getTerminator());
                           });
      phi.addIncoming(isKnown ? common : joined, join);
      if (isKnown) joined->eraseFromParent();
    }
    for (BasicBlock *source : sources)
      if (is_contained(successors(source), target)) updates.push_back({DominatorTree::Delete, source, target});
    updates.push_back({DominatorTree::Insert, join, target});
  }
  for (BasicBlock *source : sources) {
    Instruction *jump = source->getTerminator();
    for (BasicBlock *target : targets) jump->replaceSuccessorWith(target, join);
    if (jump->getNumSuccessors() == 2 && jump->getSuccessor(0) == jump->getSuccessor(1)) {
      builder.SetInsertPoint(jump);
      builder.CreateBr(join);
      jump->eraseFromParent();
    }
  }
  builder.SetInsertPoint(join);
  builder.CreateCondBr(isFirst, targets[0], targets[1]);
  if (loop) loop->addBasicBlockToLoop(join, loops);
  trees.applyUpdates(updates);
}

/*! The structurizer makes "if" and "else" of a choice if the blocks that only it leads to go on at one place. Some
 *  conditions like "a || (b && c)" and a "return" have two. */
void joinChoices(Function &function) {
  if (function.isDeclaration()) return;
  DominatorTree tree(function);
  LoopInfo loops(tree);
  DomTreeUpdater trees(tree, DomTreeUpdater::UpdateStrategy::Eager);
  SmallVector<BasicBlock *> blocks;
  for (auto *node : post_order(&tree)) blocks.push_back(node->getBlock());
  for (BasicBlock *block : blocks) {
    if (!isa<CondBrInst>(block->getTerminator())) continue;
    Loop *loop = loops.getLoopFor(block);
    const auto isOutside = [loop](BasicBlock *next) { return loop && !loop->contains(next); };
    SmallSetVector<BasicBlock *, 16> region;
    region.insert(block);
    for (BasicBlock *next : successors(block)) {
      const bool isOwn = tree.dominates(BasicBlockEdge(block, next), next);
      if (isOwn && !isOutside(next)) region.insert(next);
    }
    for (size_t i = 1; i < region.size(); ++i)
      for (auto *child : tree.getNode(region[i])->children())
        if (!isOutside(child->getBlock())) region.insert(child->getBlock());
    SmallSetVector<BasicBlock *, 4> sources, targets;
    for (BasicBlock *source : region)
      for (BasicBlock *next : successors(source))
        if (!isOutside(next) && (next == block || !region.contains(next))) {
          sources.insert(source);
          targets.insert(next);
        }
    if (targets.size() == 2 && sources.size() > 1)
      joinWays(sources.getArrayRef(), targets.getArrayRef(), trees, loop, loops);
  }
}

void sinkLoopUpdates(Function &function) {
  if (function.isDeclaration()) return;
  const DominatorTree tree(function);
  for (BasicBlock &header : function)
    for (BasicBlock *latch : predecessors(&header))
      if (tree.dominates(&header, latch))
        for (PHINode &phi : header.phis()) sinkUpdate(phi, *latch);
}
} /* namespace gbe */
