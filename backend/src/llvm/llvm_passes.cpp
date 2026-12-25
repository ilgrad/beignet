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

#include "llvm/IR/PatternMatch.h"
#include "llvm_includes.hpp"

#include "llvm/llvm_gen_backend.hpp"
#include "ir/unit.hpp"
#include "llvm/IR/NoFolder.h"
#include "sys/map.hpp"

using namespace llvm;
using namespace llvm::PatternMatch;
template class cfg::Update<BasicBlock *>;
namespace gbe
{
  bool isKernelFunction(const llvm::Function &F) {
    bool bKernel = false;
    // clang 21 and newer put the body of a kernel into this function, with the
    // same metadata; the kernel itself calls it and gets it inlined.
    if (F.getName().starts_with("__clang_ocl_kern_imp_"))
      return false;
#if LLVM_VERSION_MAJOR * 10 + LLVM_VERSION_MINOR >= 39
    bKernel = F.getMetadata("kernel_arg_name") != NULL;
#else
    const Module *module = F.getParent();
    const Module::NamedMDListType& globalMD = module->getNamedMDList();
    for(auto i = globalMD.begin(); i != globalMD.end(); i++) {
      const NamedMDNode &md = *i;
      if(strcmp(md.getName().data(), "opencl.kernels") != 0) continue;
      uint32_t ops = md.getNumOperands();
      for(uint32_t x = 0; x < ops; x++) {
        MDNode* node = md.getOperand(x);
#if LLVM_VERSION_MAJOR * 10 + LLVM_VERSION_MINOR <= 35
        Value * op = node->getOperand(0);
#else
        Value * op = cast<ValueAsMetadata>(node->getOperand(0))->getValue();
#endif
        if(op == &F) bKernel = true;
      }
    }
#endif
    return bKernel;
  }

  uint32_t getModuleOclVersion(const llvm::Module *M) {
    uint32_t oclVersion = 120;
    NamedMDNode *version = M->getNamedMetadata("opencl.ocl.version");
    if (version == NULL)
      return oclVersion;
    uint32_t ops = version->getNumOperands();
    if(ops > 0) {
      uint32_t major = 0, minor = 0;
      MDNode* node = version->getOperand(0);
#if LLVM_VERSION_MAJOR * 10 + LLVM_VERSION_MINOR >= 36
      major = mdconst::extract<ConstantInt>(node->getOperand(0))->getZExtValue();
      minor = mdconst::extract<ConstantInt>(node->getOperand(1))->getZExtValue();
#else
      major = cast<ConstantInt>(node->getOperand(0))->getZExtValue();
      minor = cast<ConstantInt>(node->getOperand(1))->getZExtValue();
#endif
      oclVersion = major * 100 + minor * 10;
    }
    return oclVersion;
  }

  int32_t getPadding(int32_t offset, int32_t align) {
    return (align - (offset % align)) % align; 
  }

  uint32_t getAlignmentByte(const ir::Unit &unit, Type* Ty)
  {
    switch (Ty->getTypeID()) {
      case Type::VoidTyID: NOT_SUPPORTED;
      case Type::FixedVectorTyID:
      {
        const FixedVectorType* VecTy = cast<FixedVectorType>(Ty);
        uint32_t elemNum = VecTy->getNumElements();
        if (elemNum == 3) elemNum = 4; // OCL spec
        return elemNum * getTypeByteSize(unit, VecTy->getElementType());
      }
      case Type::TargetExtTyID:
      case Type::PointerTyID:
      case Type::IntegerTyID:
      case Type::FloatTyID:
      case Type::DoubleTyID:
      case Type::HalfTyID:
        return getTypeBitSize(unit, Ty)/8;
      case Type::ArrayTyID:
        return getAlignmentByte(unit, cast<ArrayType>(Ty)->getElementType());
      case Type::StructTyID:
      {
        const StructType* StrTy = cast<StructType>(Ty);
        uint32_t maxa = 0;
        for(uint32_t subtype = 0; subtype < StrTy->getNumElements(); subtype++)
        {
          maxa = std::max(getAlignmentByte(unit, StrTy->getElementType(subtype)), maxa);
        }
        return maxa;
      }
      default: NOT_SUPPORTED;
    }
    return 0u;
  }

  uint32_t getTypeBitSize(const ir::Unit &unit, Type* Ty)
  {
    switch (Ty->getTypeID()) {
      case Type::VoidTyID:    NOT_SUPPORTED;
      // images and samplers: spirv.Image, spirv.Sampler
      case Type::TargetExtTyID:
      case Type::PointerTyID: return unit.getPointerSize();
      case Type::IntegerTyID:
      {
        // use S16 to represent SLM bool variables.
        int bitWidth = cast<IntegerType>(Ty)->getBitWidth();
        return (bitWidth == 1) ? 16 : bitWidth;
      }
      case Type::HalfTyID:    return 16;
      case Type::FloatTyID:   return 32;
      case Type::DoubleTyID:  return 64;
      case Type::FixedVectorTyID:
      {
        const FixedVectorType* VecTy = cast<FixedVectorType>(Ty);
        uint32_t numElem = VecTy->getNumElements();
        if(numElem == 3) numElem = 4; // OCL spec
        return numElem * getTypeBitSize(unit, VecTy->getElementType());
      }
      case Type::ArrayTyID:
      {
        const ArrayType* ArrTy = cast<ArrayType>(Ty);
        Type* elementType = ArrTy->getElementType();
        uint32_t size_element = getTypeBitSize(unit, elementType);
        uint32_t size = ArrTy->getNumElements() * size_element;
        uint32_t align = 8 * getAlignmentByte(unit, elementType);
        size += (ArrTy->getNumElements()-1) * getPadding(size_element, align);
        return size;
      }
      case Type::StructTyID:
      {
        const StructType* StrTy = cast<StructType>(Ty);
        uint32_t size = 0;
        for(uint32_t subtype=0; subtype < StrTy->getNumElements(); subtype++)
        {
          Type* elementType = StrTy->getElementType(subtype);
          uint32_t align = 8 * getAlignmentByte(unit, elementType);
          size += getPadding(size, align);
          size += getTypeBitSize(unit, elementType);
        }
        return size;
      }
      default: NOT_SUPPORTED;
    }
    return 0u;
  }

  uint32_t getTypeByteSize(const ir::Unit &unit, Type* Ty)
  {
    uint32_t size_bit = getTypeBitSize(unit, Ty);
    assert((size_bit%8==0) && "no multiple of 8");
    return size_bit/8;
  }

  Type* getEltType(Type* eltTy, uint32_t index) {
    Type *elementType = NULL;
    if(ArrayType * arrTy = dyn_cast<ArrayType>(eltTy))
      elementType = arrTy->getElementType();
    else if(FixedVectorType * vecTy = dyn_cast<FixedVectorType>(eltTy))
      elementType = vecTy->getElementType();
    else if(StructType * structTy = dyn_cast<StructType>(eltTy))
      elementType = structTy->getTypeAtIndex(index);
    GBE_ASSERT(elementType);
    return elementType;
  }

  int32_t getGEPConstOffset(const ir::Unit &unit, Type *eltTy, int32_t TypeIndex) {
    int32_t offset = 0;
    if (!eltTy->isStructTy()) {
      if (TypeIndex != 0) {
        Type *elementType = getEltType(eltTy);
        uint32_t elementSize = getTypeByteSize(unit, elementType);
        uint32_t align = getAlignmentByte(unit, elementType);
        elementSize += getPadding(elementSize, align);
        offset = elementSize * TypeIndex;
      }
    } else {
      int32_t step = TypeIndex > 0 ? 1 : -1;
      for(int32_t ty_i=0; ty_i != TypeIndex; ty_i += step)
      {
        Type* elementType = getEltType(eltTy, ty_i);
        uint32_t align = getAlignmentByte(unit, elementType);
        offset += getPadding(offset, align * step);
        offset += getTypeByteSize(unit, elementType) * step;
      }

      //add getPaddingding for accessed type
      const uint32_t align = getAlignmentByte(unit, getEltType(eltTy ,TypeIndex));
      offset += getPadding(offset, align * step);
    }
    return offset;
  }

  /*! The first GEP index steps over whole source elements */
  static uint32_t getGEPStride(const ir::Unit &unit, Type *elementType) {
    const uint32_t size = getTypeByteSize(unit, elementType);
    return size + getPadding(size, getAlignmentByte(unit, elementType));
  }

  class GenRemoveGEPPasss : public FunctionPass
  {

   public:
    static char ID;
    GenRemoveGEPPasss(const ir::Unit &unit) :
      FunctionPass(ID),
      unit(unit) {}
    const ir::Unit &unit;
    void getAnalysisUsage(AnalysisUsage &AU) const {
      AU.setPreservesCFG();
    }

#if LLVM_VERSION_MAJOR * 10 + LLVM_VERSION_MINOR >= 40
    virtual StringRef getPassName() const {
#else
    virtual const char *getPassName() const {
#endif
      return "SPIR backend: insert special spir instructions";
    }

    bool simplifyGEPInstructions(GetElementPtrInst* GEPInst);

    virtual bool runOnFunction(Function &F)
    {
      bool changedAnyBlock = false;
        for (BasicBlock &BB : F) {
      for (Instruction &I : make_early_inc_range(BB))
        if(GetElementPtrInst* gep = dyn_cast<GetElementPtrInst>(&I))
          changedAnyBlock = (simplifyGEPInstructions(gep) | changedAnyBlock);
        }
      return changedAnyBlock;
    }
  };

  char GenRemoveGEPPasss::ID = 0;

  bool GenRemoveGEPPasss::simplifyGEPInstructions(GetElementPtrInst* GEPInst)
  {
    // No folding: the address of a global must stay an instruction, because
    // constant expressions have already been expanded when this pass runs.
    IRBuilder<NoFolder> B(GEPInst);
    Type *intPtrTy = B.getIntNTy(unit.getPointerSize());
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
          constantOffset += i * (int32_t)getGEPStride(unit, nextTy);
        } else {
          nextTy = getEltType(eltTy, i);
          constantOffset += getGEPConstOffset(unit, eltTy, i);
        }
      } else {
        // only arrays and vectors here, all elements have the same size
        nextTy = eltTy ? getEltType(eltTy) : GEPInst->getSourceElementType();
        const uint32_t size = getGEPStride(unit, nextTy);
        Value *offset = B.CreateSExtOrTrunc(index, intPtrTy);
        if (size != 1) {
          if (isPowerOf<2>(size))
            offset = B.CreateShl(offset, logi2(size));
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
    if (offsets != NULL)
      addr = B.CreateAdd(addr, offsets);

    GEPInst->replaceAllUsesWith(B.CreateIntToPtr(addr, GEPInst->getType()));
    GEPInst->eraseFromParent();
    return true;
  }

  FunctionPass *createRemoveGEPPass(const ir::Unit &unit) {
    return new GenRemoveGEPPasss(unit);
  }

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
      return Ty->isVectorTy() ? (Type*)FixedVectorType::get(Int, cast<FixedVectorType>(Ty)->getNumElements()) : Int;
    }
    // Is the value used for calculations, and not only stored or passed on?
    static bool isArithmetic(const Instruction *I, int depth) {
      if (isa<PHINode>(I) || isa<SelectInst>(I) || isa<ExtractElementInst>(I) ||
          isa<InsertElementInst>(I) || isa<ShuffleVectorInst>(I))
        return depth < 4 && all_of(I->users(), [=](const User *U) {
          return isArithmetic(cast<Instruction>(U), depth + 1); });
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
      if (match(V, m_FAbs(m_Value(X))))
        return B.CreateAnd(floatBits(B, X), ConstantInt::get(Int, ~sign));
      if (match(V, m_FNeg(m_Value(X))))
        return B.CreateXor(floatBits(B, X), ConstantInt::get(Int, sign));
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
      return B.CreateCall(F, {x32, B.getFalse()});  // defined for 0: 32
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
          r = B.CreateSelect(B.CreateICmpNE(first, B.getInt32(0)),
                             bitCount32(B, id, first),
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
        res = B.CreateInsertElement(res,
                bitCountScalar(B, id, B.CreateExtractElement(x, i)), i);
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
      return w == 64;
    }
    /* Test the bits of a float against the classes in "test" */
    static Value *lowerFPClass(IRBuilder<> &B, Value *x, FPClassTest test) {
      Type *FTy = x->getType();
      const fltSemantics &sem = FTy->getScalarType()->getFltSemantics();
      Type *ITy = FTy->getWithNewBitWidth(FTy->getScalarSizeInBits());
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
        if (isSigned)
          return {r, B.CreateICmpNE(wide, B.CreateSExt(r, wideTy))};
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
    static Value *lowerIntrinsic(IntrinsicInst *II) {
      switch (II->getIntrinsicID()) {
        case Intrinsic::ctpop: case Intrinsic::ctlz: case Intrinsic::cttz:
          return lowerBitCount(II);
        default: break;
      }
      IRBuilder<> B(II);
      Value *a = II->getArgOperand(0);
      Value *b = II->arg_size() > 1 ? II->getArgOperand(1) : nullptr;
      switch (II->getIntrinsicID()) {
        case Intrinsic::abs:
          return B.CreateSelect(B.CreateICmpSLT(a, Constant::getNullValue(a->getType())),
                                B.CreateNeg(a), a);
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
            Value *rest = B.CreateXor(sh, mask);        // w - 1 - sh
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
          return B.CreateSelect(B.CreateICmpUGT(a, b), B.CreateSub(a, b),
                                Constant::getNullValue(a->getType()));
        case Intrinsic::sadd_sat:
        case Intrinsic::ssub_sat: {
          Type *Ty = a->getType();
          const unsigned w = Ty->getScalarSizeInBits();
          const bool add = II->getIntrinsicID() == Intrinsic::sadd_sat;
          Value *s = add ? B.CreateAdd(a, b) : B.CreateSub(a, b);
          Value *signs = B.CreateAnd(B.CreateXor(a, s), B.CreateXor(b, add ? s : a));
          Value *overflow = B.CreateICmpSLT(signs, Constant::getNullValue(Ty));
          Value *limit = B.CreateXor(B.CreateAShr(a, w - 1),
                                     ConstantInt::get(Ty, APInt::getSignedMaxValue(w)));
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
          Type *Ty = a->getType();
          const unsigned w = Ty->getScalarSizeInBits();
          for (unsigned step = 1; step < w; step *= 2) {
            Constant *mask = ConstantInt::get(Ty, APInt::getSplat(w, APInt::getLowBitsSet(2 * step, step)));
            a = B.CreateOr(B.CreateAnd(B.CreateLShr(a, step), mask),
                           B.CreateShl(B.CreateAnd(a, mask), step));
          }
          return a;
        }
        case Intrinsic::nearbyint:
        case Intrinsic::roundeven:
          return B.CreateUnaryIntrinsic(Intrinsic::rint, a);
        case Intrinsic::is_fpclass:
          return lowerFPClass(B, a, (FPClassTest)cast<ConstantInt>(b)->getZExtValue());
        case Intrinsic::minimumnum:
        case Intrinsic::maximumnum:
        case Intrinsic::minnum:
        case Intrinsic::maxnum: {
          // IEEE minNum/maxNum: if one operand is NaN, return the other.
          bool isMin = II->getIntrinsicID() == Intrinsic::minnum ||
                       II->getIntrinsicID() == Intrinsic::minimumnum;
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
      SmallVector<Instruction*, 16> worklist;
      SmallVector<IntrinsicInst*, 4> overflows;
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
          if (!match(&I, m_FNeg(m_Value())) && !match(&I, m_FAbs(m_Value())))
            continue;
          Value *bits = nullptr;
          for (Use &U : make_early_inc_range(I.uses())) {
            if (isArithmetic(cast<Instruction>(U.getUser()), 0))
              continue;
            if (!bits) {
              IRBuilder<> B(&I);
              bits = B.CreateBitCast(floatBits(B, &I), I.getType());
            }
            U.set(bits);
            changed = true;
          }
          if (I.use_empty())
            I.eraseFromParent();
        }
      for (auto &BB : F)
        for (auto &I : BB) {
          if (I.getOpcode() == Instruction::FNeg ||
              (isa<SIToFPInst>(I) && I.getOperand(0)->getType()->isIntOrIntVectorTy(1)))
            worklist.push_back(&I);
          // trunc to i1 keeps the lowest bit only, the Gen writer would test
          // the whole value. InstCombine forms it from (x & 1) != 0.
          else if (isa<TruncInst>(I) && I.getType()->isIntOrIntVectorTy(1)) worklist.push_back(&I);
          else if (IntrinsicInst *II = dyn_cast<IntrinsicInst>(&I)) {
            switch (II->getIntrinsicID()) {
              case Intrinsic::abs:
              case Intrinsic::smin: case Intrinsic::smax:
              case Intrinsic::umin: case Intrinsic::umax:
              case Intrinsic::fshl: case Intrinsic::fshr:
              case Intrinsic::copysign:
              case Intrinsic::minnum: case Intrinsic::maxnum:
              case Intrinsic::minimumnum: case Intrinsic::maximumnum:
              case Intrinsic::uadd_sat: case Intrinsic::usub_sat:
              case Intrinsic::sadd_sat: case Intrinsic::ssub_sat:
              case Intrinsic::scmp: case Intrinsic::ucmp:
              case Intrinsic::bitreverse: case Intrinsic::is_fpclass:
              case Intrinsic::nearbyint: case Intrinsic::roundeven:
                worklist.push_back(&I); break;
              case Intrinsic::ctpop: case Intrinsic::ctlz: case Intrinsic::cttz:
                if (needsBitCountLowering(II)) worklist.push_back(&I);
                break;
              case Intrinsic::umul_with_overflow: case Intrinsic::smul_with_overflow:
              case Intrinsic::sadd_with_overflow: case Intrinsic::ssub_with_overflow:
                overflows.push_back(II);
                break;
              default: break;
            }
          }
#if LLVM_VERSION_MAJOR >= 10
          else if (isa<FreezeInst>(I)) worklist.push_back(&I);
#endif
        }
      for (IntrinsicInst *II : overflows) {
        const auto values = lowerOverflow(II);
        for (User *user : make_early_inc_range(II->users()))
          if (ExtractValueInst *part = dyn_cast<ExtractValueInst>(user)) {
            part->replaceAllUsesWith(part->getIndices()[0] == 0 ? values.first : values.second);
            part->eraseFromParent();
          }
        if (II->use_empty())
          II->eraseFromParent();
        changed = true;
      }
      for (Instruction *I : worklist) {
        Value *repl;
        if (IntrinsicInst *II = dyn_cast<IntrinsicInst>(I)) {
          repl = lowerIntrinsic(II);
        } else if (isa<TruncInst>(I)) {
          IRBuilder<> B(I);
          Value *src = I->getOperand(0);
          repl = B.CreateICmpNE(B.CreateAnd(src, ConstantInt::get(src->getType(), 1)),
                                Constant::getNullValue(src->getType()));
        } else if (isa<SIToFPInst>(I)) {
          // "true" is -1 as a signed bit
          IRBuilder<> B(I);
          repl = B.CreateSelect(I->getOperand(0), ConstantFP::get(I->getType(), -1.0),
                                Constant::getNullValue(I->getType()));
        } else if (I->getOpcode() == Instruction::FNeg) {
          Value *src = I->getOperand(0);
          repl = BinaryOperator::Create(Instruction::FSub,
                   ConstantFP::getNegativeZero(src->getType()), src, "", I->getIterator());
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
} /* namespace gbe */

