/**
 * \file llvm_generic.cpp
 * Pointers that do not say which memory they mean, and values that are more than one register.
 *
 * Most generic pointers get their real address space from LLVM once all functions are inlined. For the rest the upper
 * bits decide while the kernel runs: the addresses of the graphics unit end below 2 GB, local and private memory begin
 * at zero.
 */

#include "llvm/llvm_gen_backend.hpp"
#include "ir/unit.hpp"
#include "llvm_includes.hpp"

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/ReplaceConstant.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>

using namespace llvm;

namespace gbe {
enum : unsigned { PRIVATE = 0, GLOBAL = 1, CONSTANT = 2, LOCAL = 3, GENERIC = 4 };
static constexpr uint32_t privateTag = 0x80000000u, localTag = 0xc0000000u, tagMask = 0xc0000000u;

static bool isGeneric(const Type *type) { return type->isPointerTy() && type->getPointerAddressSpace() == GENERIC; }

/*! The number in a pointer. The backend does not look through this call for the buffer of the result */
static Value *pointerBits(IRBuilder<> &B, Value *pointer) {
  static const char *names[] = {"_Z22__gen_ocl_pointer_bitsPv", "_Z22__gen_ocl_pointer_bitsPU3AS1v",
                                "_Z22__gen_ocl_pointer_bitsPU3AS2v", "_Z22__gen_ocl_pointer_bitsPU3AS3v",
                                "_Z22__gen_ocl_pointer_bitsPU3AS4v"};
  Module *module = B.GetInsertBlock()->getModule();
  const unsigned space = pointer->getType()->getPointerAddressSpace();
  FunctionCallee function = module->getOrInsertFunction(names[space], B.getInt32Ty(), pointer->getType());
  cast<Function>(function.getCallee())->setDoesNotAccessMemory();
  cast<Function>(function.getCallee())->setDoesNotThrow();
  return B.CreateCall(function, pointer);
}

/*! A pointer to any buffer */
static Value *globalPointer(IRBuilder<> &B, Value *bits) {
  Module *module = B.GetInsertBlock()->getModule();
  FunctionCallee function = module->getOrInsertFunction("__gen_ocl_global_pointer", B.getPtrTy(GLOBAL), B.getInt32Ty());
  cast<Function>(function.getCallee())->setDoesNotAccessMemory();
  cast<Function>(function.getCallee())->setDoesNotThrow();
  return B.CreateCall(function, bits);
}

static Value *fromGeneric(IRBuilder<> &B, Value *bits, unsigned space) {
  if (space == GLOBAL || space == CONSTANT) return globalPointer(B, bits);
  return B.CreateIntToPtr(B.CreateAnd(bits, ~tagMask), B.getPtrTy(space));
}

static void lowerCast(AddrSpaceCastInst &cast) {
  IRBuilder<> B(&cast);
  Value *from = cast.getPointerOperand(), *result;
  if (isGeneric(from->getType()))
    result = fromGeneric(B, B.CreatePtrToInt(from, B.getInt32Ty()), cast.getDestAddressSpace());
  else {
    Value *bits = pointerBits(B, from);
    if (cast.getSrcAddressSpace() == PRIVATE || cast.getSrcAddressSpace() == LOCAL) {
      Value *tagged = B.CreateOr(bits, B.getInt32(cast.getSrcAddressSpace() == LOCAL ? localTag : privateTag));
      const bool valid = isa<AllocaInst, GlobalVariable>(getUnderlyingObject(from));
      bits = valid ? tagged : B.CreateSelect(B.CreateIsNull(bits), B.getInt32(0), tagged);
    }
    result = B.CreateIntToPtr(bits, cast.getType());
  }
  result->takeName(&cast);
  cast.replaceAllUsesWith(result);
  cast.eraseFromParent();
}

/*! One access for each kind of memory */
static void lowerAccess(Instruction &access) {
  Value *pointer = getLoadStorePointerOperand(&access);
  IRBuilder<> B(&access);
  Value *bits = B.CreatePtrToInt(pointer, B.getInt32Ty());
  Instruction *global, *other, *local, *local_end, *private_end;
  SplitBlockAndInsertIfThenElse(B.CreateICmpSGE(bits, B.getInt32(0)), &access, &global, &other);
  B.SetInsertPoint(other);
  SplitBlockAndInsertIfThenElse(B.CreateICmpUGE(bits, B.getInt32(localTag)), other, &local_end, &private_end);
  local = local_end;
  const auto copy = [&](Instruction *place, unsigned space) {
    B.SetInsertPoint(place);
    Instruction *result = access.clone();
    result->setOperand(isa<LoadInst>(access) ? LoadInst::getPointerOperandIndex() : StoreInst::getPointerOperandIndex(),
                       fromGeneric(B, bits, space));
    result->insertBefore(place->getIterator());
    return result;
  };
  Instruction *results[] = {copy(global, GLOBAL), copy(local, LOCAL), copy(private_end, PRIVATE)};
  if (!access.getType()->isVoidTy()) {
    B.SetInsertPoint(other);
    PHINode *inner = PHINode::Create(access.getType(), 2, "", other->getIterator());
    inner->addIncoming(results[1], results[1]->getParent());
    inner->addIncoming(results[2], results[2]->getParent());
    PHINode *phi = PHINode::Create(access.getType(), 2, "", access.getIterator());
    phi->addIncoming(results[0], results[0]->getParent());
    phi->addIncoming(inner, inner->getParent());
    access.replaceAllUsesWith(phi);
  }
  access.eraseFromParent();
}

/*! Does a number come from a pointer of this kernel? Then the backend finds the buffer */
static bool hasOrigin(const Value *value, SmallPtrSetImpl<const Value *> &seen) {
  if (!seen.insert(value).second) return false;
  if (value->getType()->isPointerTy()) return true;
  const auto *insn = dyn_cast<Instruction>(value);
  if (!insn || !isa<BinaryOperator, CastInst, PHINode, SelectInst, FreezeInst>(insn)) return false;
  return any_of(insn->operands(), [&](const Use &use) { return hasOrigin(use.get(), seen); });
}

/*! Copies of memory through generic pointers. The other ones become library calls */
static bool expandGenericCopies(Module &module) {
  bool changed = false;
  for (Function &function : module)
    for (BasicBlock &block : function)
      for (Instruction &insn : make_early_inc_range(block)) {
        auto *copy = dyn_cast<AnyMemIntrinsic>(&insn);
        if (!copy) continue;
        const auto *transfer = dyn_cast<AnyMemTransferInst>(copy);
        if (!isGeneric(copy->getRawDest()->getType()) && !(transfer && isGeneric(transfer->getRawSource()->getType())))
          continue;
        IRBuilder<> B(copy);
        // Bytes, one after another: a loop, or a few accesses for a small size
        Value *length = B.CreateZExtOrTrunc(copy->getLength(), B.getInt32Ty());
        Instruction *after = copy;
        BasicBlock *before = after->getParent(), *end = SplitBlock(before, after);
        BasicBlock *loop = BasicBlock::Create(module.getContext(), "copy", &function, end);
        before->getTerminator()->eraseFromParent();
        B.SetInsertPoint(before);
        B.CreateCondBr(B.CreateIsNull(length), end, loop);
        B.SetInsertPoint(loop);
        PHINode *index = B.CreatePHI(B.getInt32Ty(), 2);
        index->addIncoming(B.getInt32(0), before);
        Value *byte = transfer
                          ? B.CreateLoad(B.getInt8Ty(), B.CreateGEP(B.getInt8Ty(), transfer->getRawSource(), index))
                          : cast<AnyMemSetInst>(copy)->getValue();
        B.CreateStore(byte, B.CreateGEP(B.getInt8Ty(), copy->getRawDest(), index));
        Value *next = B.CreateAdd(index, B.getInt32(1));
        index->addIncoming(next, loop);
        B.CreateCondBr(B.CreateICmpEQ(next, length), end, loop);
        copy->eraseFromParent();
        changed = true;
        break; // the rest of the block is in "end", which comes next
      }
  return changed;
}

/*! __gen_ocl_space() of the library: the kind of memory. Mostly known now, that removes the other cases */
static bool findSpaces(Module &module) {
  bool changed = false;
  for (Function &function : module) {
    if (!function.getName().contains("__gen_ocl_space")) continue;
    for (User *user : make_early_inc_range(function.users())) {
      auto *call = cast<CallInst>(user);
      Value *pointer = call->getArgOperand(0);
      IRBuilder<> B(call);
      const unsigned space = getUnderlyingObject(pointer)->getType()->getPointerAddressSpace();
      Value *result = B.getInt32(space);
      if (space == GENERIC) {
        // LLVM would compare pointers instead of numbers and then forget their kind
        Value *bits = pointerBits(B, pointer);
        result = B.CreateSelect(B.CreateICmpUGE(bits, B.getInt32(localTag)), B.getInt32(LOCAL),
                                B.CreateZExt(B.CreateICmpSGE(bits, B.getInt32(0)), B.getInt32Ty()));
      }
      call->replaceAllUsesWith(result);
      call->eraseFromParent();
      changed = true;
    }
  }
  return changed;
}

/*! Reads and writes the elements of structures and arrays one by one */
static bool splitAggregates(Function &function) {
  const DataLayout &layout = function.getDataLayout();
  SmallVector<Instruction *, 8> work;
  for (Instruction &insn : instructions(function)) {
    const Type *type = isa<StoreInst>(insn) ? cast<StoreInst>(insn).getValueOperand()->getType() : insn.getType();
    if (isa<LoadInst, StoreInst>(insn) && type->isAggregateType()) work.push_back(&insn);
  }
  for (Instruction *insn : work) {
    auto *load = dyn_cast<LoadInst>(insn);
    auto *store = dyn_cast<StoreInst>(insn);
    Value *pointer = getLoadStorePointerOperand(insn);
    Type *type = load ? load->getType() : store->getValueOperand()->getType();
    const Align align = load ? load->getAlign() : store->getAlign();
    const bool isVolatile = load ? load->isVolatile() : store->isVolatile();
    IRBuilder<> B(insn);
    Value *result = PoisonValue::get(type);
    SmallVector<unsigned, 4> path;
    const auto visit = [&](auto &self, Type *part, uint64_t offset) -> void {
      if (part->isAggregateType()) {
        const auto *structure = dyn_cast<StructType>(part);
        const uint64_t count = structure ? structure->getNumElements() : part->getArrayNumElements();
        for (unsigned i = 0; i < count; ++i) {
          Type *element = structure ? structure->getElementType(i) : part->getArrayElementType();
          path.push_back(i);
          self(self, element,
               offset + (structure ? layout.getStructLayout(cast<StructType>(part))->getElementOffset(i).getFixedValue()
                                   : i * layout.getTypeAllocSize(element).getFixedValue()));
          path.pop_back();
        }
        return;
      }
      Value *place = B.CreateConstInBoundsGEP1_32(B.getInt8Ty(), pointer, offset);
      const Align known = commonAlignment(align, offset);
      if (load)
        result = B.CreateInsertValue(result, B.CreateAlignedLoad(part, place, known, isVolatile), path);
      else
        B.CreateAlignedStore(B.CreateExtractValue(store->getValueOperand(), path), place, known, isVolatile);
    };
    visit(visit, type, 0);
    if (load) load->replaceAllUsesWith(result);
    insn->eraseFromParent();
  }
  return !work.empty();
}

void placeVariables(Module &module, ir::Unit &unit) {
  const DataLayout &layout = module.getDataLayout();
  for (GlobalVariable &variable : module.globals()) {
    if (variable.getAddressSpace() != GLOBAL || variable.isDeclaration()) continue;
    if (!variable.hasName()) variable.setName("variable");
    const std::string name = variable.getName().str();
    variable.setLinkage(GlobalValue::ExternalLinkage); // the optimizations must not remove its first value
    variable.setConstant(false);
    unit.getVariableSet().append(
        name, layout.getTypeAllocSize(variable.getValueType()),
        std::max(variable.getAlign().valueOrOne(), layout.getABITypeAlign(variable.getValueType())).value());
  }
  replaceVariables(module, unit);
}

void replaceVariables(Module &module, const ir::Unit &unit) {
  for (GlobalVariable &variable : module.globals()) {
    if (variable.getAddressSpace() != GLOBAL || variable.isDeclaration()) continue;
    const uint32_t offset = unit.getVariableSet().getConstant(variable.getName().str()).offset;
    convertUsersOfConstantsToInstructions({&variable});
    DenseMap<Function *, Value *> addresses;
    for (Use &use : make_early_inc_range(variable.uses())) {
      auto *insn = dyn_cast<Instruction>(use.getUser());
      if (!insn) continue; // the first value of another variable
      Value *&address = addresses[insn->getFunction()];
      if (!address) {
        IRBuilder<> B(&*insn->getFunction()->getEntryBlock().getFirstInsertionPt());
        FunctionCallee function = module.getOrInsertFunction("__gen_ocl_variables", B.getPtrTy(GLOBAL));
        cast<Function>(function.getCallee())->setDoesNotAccessMemory();
        cast<Function>(function.getCallee())->setDoesNotThrow();
        address = B.CreateConstGEP1_32(B.getInt8Ty(), B.CreateCall(function), offset);
      }
      use.set(address);
    }
  }
}

/* Clang copies volatile arguments to private memory, twice in kernels. Nobody else can change this memory, so as long
 * as the kernel only reads them they are like other arguments. Large lists of them need too many registers. */
static bool simplifyVolatileArguments(Function &function) {
  bool changed = false;
  for (Instruction &inst : function.getEntryBlock()) {
    if (!isa<AllocaInst>(inst)) continue;
    int stores = 0;
    const bool simple = all_of(inst.users(), [&](User *user) {
      if (isa<LoadInst>(user)) return true;
      const auto *store = dyn_cast<StoreInst>(user);
      if (!store || store->getPointerOperand() != &inst) return false;
      const Value *value = store->getValueOperand();
      while (isa<CastInst, ShuffleVectorInst>(value)) value = cast<Instruction>(value)->getOperand(0);
      return isa<Argument>(value) && ++stores == 1;
    });
    if (!simple || stores == 0) continue;
    for (User *user : inst.users()) {
      if (auto *load = dyn_cast<LoadInst>(user)) load->setVolatile(false);
      if (auto *store = dyn_cast<StoreInst>(user)) store->setVolatile(false);
    }
    changed = true;
  }
  return changed;
}

/*! Before the optimizations */
class PreparePass : public ModulePass {
public:
  static char ID;
  PreparePass() : ModulePass(ID) {}
  StringRef getPassName() const override { return "structures and copies"; }
  bool runOnModule(Module &module) override {
    bool changed = findSpaces(module);
    changed |= expandGenericCopies(module);
    for (Function &function : module) {
      if (function.isDeclaration()) continue;
      changed |= simplifyVolatileArguments(function);
      changed |= splitAggregates(function);
    }
    return changed;
  }
};
char PreparePass::ID = 0;
Pass *createPreparePass() { return new PreparePass(); }

/*! After them */
class LowerPointersPass : public FunctionPass {
public:
  static char ID;
  LowerPointersPass() : FunctionPass(ID) {}
  StringRef getPassName() const override { return "generic and unknown pointers"; }
  bool runOnFunction(Function &function) override {
    SmallVector<Instruction *, 16> work;
    for (Instruction &insn : instructions(function)) work.push_back(&insn);
    bool changed = false;
    // The accesses first, they still need the generic pointers
    for (Instruction *&insn : work)
      if (isa<LoadInst, StoreInst>(insn) && isGeneric(getLoadStorePointerOperand(insn)->getType())) {
        lowerAccess(*insn);
        insn = nullptr;
        changed = true;
      }
    for (Instruction *insn : work) {
      if (!insn) continue;
      if (auto *cast = dyn_cast<AddrSpaceCastInst>(insn)) {
        lowerCast(*cast);
        changed = true;
      } else if (auto *store = dyn_cast<StoreInst>(insn)) {
        // Memory gets only the number
        if (store->getValueOperand()->getType()->isPointerTy() && !isa<Constant>(store->getValueOperand())) {
          IRBuilder<> B(store);
          store->setOperand(0, pointerBits(B, store->getValueOperand()));
          changed = true;
        }
      } else if (auto *call = dyn_cast<CallInst>(insn);
                 call && call->arg_size() == 1 && isGeneric(call->getArgOperand(0)->getType())) {
        // pointerBits() of findSpaces(). The number is known now
        IRBuilder<> B(call);
        call->replaceAllUsesWith(B.CreatePtrToInt(call->getArgOperand(0), call->getType()));
        call->eraseFromParent();
        changed = true;
      } else if (insn->getType()->isPointerTy() && insn->getType()->getPointerAddressSpace() == GLOBAL)
        changed |= findBuffer(*insn);
    }
    return changed;
  }

private:
  /*! Pointers from memory and from numbers can go to every buffer */
  static bool findBuffer(Instruction &insn) {
    if (auto *load = dyn_cast<LoadInst>(&insn)) {
      IRBuilder<> B(load);
      LoadInst *bits =
          B.CreateAlignedLoad(B.getInt32Ty(), load->getPointerOperand(), load->getAlign(), load->isVolatile());
      load->replaceAllUsesWith(globalPointer(B, bits));
      load->eraseFromParent();
      return true;
    }
    if (auto *cast = dyn_cast<IntToPtrInst>(&insn)) {
      SmallPtrSet<const Value *, 16> seen;
      if (hasOrigin(cast->getOperand(0), seen)) return false;
      IRBuilder<> B(cast);
      cast->replaceAllUsesWith(globalPointer(B, B.CreateZExtOrTrunc(cast->getOperand(0), B.getInt32Ty())));
      cast->eraseFromParent();
      return true;
    }
    return false;
  }
};
char LowerPointersPass::ID = 0;
FunctionPass *createLowerPointersPass() { return new LowerPointersPass(); }

bool usesGenericPointers(const Module &module) {
  for (const Function &function : module)
    for (const Instruction &insn : instructions(function)) {
      if (isGeneric(insn.getType())) return true;
      for (const Use &use : insn.operands())
        if (isGeneric(use->getType())) return true;
    }
  return false;
}
} // namespace gbe
