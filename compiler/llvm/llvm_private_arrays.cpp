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

/* Where are the private arrays that do not fit into registers? The hardware merges the accesses of a thread to the
 * same 64 bytes. If each work item has its own piece of memory, the 16 items of a thread read a[i] from 16 lines. So
 * the items of a thread share the arrays here: first a[0] of all items, then a[1] of all items, and so on.
 *
 * All of these arrays are in one variable, the area of the thread. The backend gives every item of a thread the same
 * address for it, see GenWriter::emitAllocaInst. This needs no instructions for an access: only the distance between
 * the elements grows. Arrays whose address goes anywhere else than to loads and stores stay as they are. */

#include "llvm_includes.hpp"

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/llvm_gen_backend.hpp"

using namespace llvm;

namespace gbe {
namespace {
constexpr uint64_t lanes = 16; // also for threads with 8 items, the code does not know it yet

/* One load or store: where in the array, which part of the distance is constant */
struct Access {
  Instruction *inst;
  Value *variable; // the rest of the distance in bytes, already times "lanes", nullptr if there is none
  uint64_t constant;
  uint64_t factor; // the variable part is a multiple of this, 0 if there is none
  uint64_t size;
};

class PrivateArrays {
public:
  explicit PrivateArrays(Function &function) : function(function), layout(function.getDataLayout()) {}

  void run(void) {
    SmallVector<AllocaInst *, 8> arrays;
    for (Instruction &inst : function.getEntryBlock())
      if (auto *array = dyn_cast<AllocaInst>(&inst)) arrays.push_back(array);
    SmallVector<std::pair<AllocaInst *, uint64_t>, 8> places;
    for (AllocaInst *array : arrays) {
      if (!array->isStaticAlloca() || array->getType()->getAddressSpace() != 0) continue;
      const auto size = array->getAllocationSize(layout);
      if (!size || size->isZero() || *size > maxSize) continue;
      accesses.clear();
      gone.clear();
      if (!collect(*array, *array, nullptr, 0, 0) || accesses.empty() || !chooseUnit()) {
        for (Value *value : reverse(added)) cast<Instruction>(value)->eraseFromParent();
        added.clear();
        continue;
      }
      added.clear();
      rewrite(*array, used);
      used += alignTo(size->getFixedValue(), 16);
    }
    if (area) area->setAllocatedType(ArrayType::get(Type::getInt8Ty(function.getContext()), alignTo(used, 64) * lanes));
  }

private:
  static constexpr uint64_t maxSize = 64 << 10;

  /* Follows the address. The instructions that it adds are for the variable part of the distance */
  bool collect(Instruction &address, AllocaInst &array, Value *variable, uint64_t constant, uint64_t factor) {
    for (User *user : address.users()) {
      auto *inst = cast<Instruction>(user);
      if (const auto *load = dyn_cast<LoadInst>(inst)) {
        if (!add(inst, load->getType(), load->isAtomic(), variable, constant, factor)) return false;
      } else if (const auto *store = dyn_cast<StoreInst>(inst)) {
        if (store->getValueOperand() == &address ||
            !add(inst, store->getValueOperand()->getType(), store->isAtomic(), variable, constant, factor))
          return false;
      } else if (auto *step = dyn_cast<GetElementPtrInst>(inst)) {
        SmallMapVector<Value *, APInt, 4> factors;
        const unsigned bits = layout.getIndexTypeSizeInBits(step->getType());
        APInt more(bits, 0);
        if (step->getType()->isVectorTy() || !cast<GEPOperator>(step)->collectOffset(layout, bits, factors, more))
          return false;
        IRBuilder<> builder(step);
        Value *sum = variable;
        uint64_t all = factor;
        for (const auto &[index, scale] : factors) {
          // the distance may be in the index already: i8 elements with (i << 6)
          const unsigned zeros = std::min(computeKnownBits(index, layout).countMinTrailingZeros(), 4u);
          all = std::gcd(all, scale.abs().getZExtValue() << zeros);
          Value *number = builder.CreateSExtOrTrunc(index, builder.getInt32Ty());
          if (number != index) added.push_back(number);
          const uint32_t distance = uint32_t(scale.getSExtValue()) * uint32_t(lanes);
          number = builder.Insert(BinaryOperator::CreateMul(number, builder.getInt32(distance)));
          added.push_back(number);
          if (sum) {
            sum = builder.Insert(BinaryOperator::CreateAdd(sum, number));
            added.push_back(sum);
          } else
            sum = number;
        }
        if (!collect(*step, array, sum, constant + more.getSExtValue(), all)) return false;
        gone.push_back(step);
      } else if (inst->isLifetimeStartOrEnd())
        gone.push_back(inst);
      else
        return false;
    }
    return true;
  }

  bool add(Instruction *inst, Type *type, bool atomic, Value *variable, uint64_t constant, uint64_t factor) {
    const uint64_t size = layout.getTypeStoreSize(type).getFixedValue();
    if (atomic || layout.getTypeSizeInBits(type) != size * 8 || type->isAggregateType()) return false;
    accesses.push_back({inst, variable, constant, factor, size});
    return true;
  }

  /* How many bytes of an item stay together? All accesses have to fit into such a unit, or into several of 4 bytes */
  bool chooseUnit(void) {
    for (unit = 4; unit <= 16; unit *= 2)
      if (all_of(accesses, [&](const Access &a) { return a.factor % unit == 0 && a.constant % unit + a.size <= unit; }))
        return true;
    unit = 4;
    return all_of(accesses, [&](const Access &a) {
      const Type *type = getLoadStoreType(a.inst);
      return a.factor % 4 == 0 && a.constant % 4 == 0 &&
             (a.size == 4 || (isa<FixedVectorType>(type) && type->getScalarSizeInBits() == 32));
    });
  }

  void rewrite(AllocaInst &array, uint64_t place) {
    IRBuilder<> entry(&array);
    if (!area) {
      LLVMContext &context = function.getContext();
      area = entry.CreateAlloca(ArrayType::get(entry.getInt8Ty(), 16), nullptr, "thread.area");
      area->setAlignment(Align(16));
      area->setMetadata(threadAreaName, MDNode::get(context, {}));
      FunctionCallee number = function.getParent()->getOrInsertFunction("__gen_ocl_lane", entry.getInt32Ty());
      auto *callee = cast<Function>(number.getCallee());
      callee->setDoesNotAccessMemory();
      callee->setDoesNotThrow();
      lane = entry.CreateCall(number);
    }
    Value *first = entry.CreateAdd(entry.CreateMul(lane, entry.getInt32(unit)), entry.getInt32(place * lanes));
    for (const Access &access : accesses) {
      IRBuilder<> builder(access.inst);
      Value *distance = access.variable ? builder.CreateAdd(first, access.variable) : first;
      const auto address = [&](uint64_t constant) {
        const uint64_t inside = constant % unit;
        const uint32_t shift = uint32_t((constant - inside) * lanes + inside);
        Value *all = shift ? builder.CreateAdd(distance, builder.getInt32(shift)) : distance;
        return builder.CreateGEP(builder.getInt8Ty(), area, all);
      };
      if (access.constant % unit + access.size <= unit) {
        access.inst->setOperand(getPointerOperandIndex(access.inst), address(access.constant));
        if (getLoadStoreAlignment(access.inst) > Align(unit)) setLoadStoreAlignment(access.inst, Align(unit));
        continue;
      }
      // a vector, its numbers are in several units
      auto *type = cast<FixedVectorType>(getLoadStoreType(access.inst));
      Value *vector = PoisonValue::get(type);
      for (unsigned i = 0; i < type->getNumElements(); i++) {
        Value *place = address(access.constant + 4 * i);
        const bool isVolatile = access.inst->isVolatile();
        if (auto *store = dyn_cast<StoreInst>(access.inst))
          builder.CreateAlignedStore(builder.CreateExtractElement(store->getValueOperand(), i), place, Align(4),
                                     isVolatile);
        else
          vector = builder.CreateInsertElement(
              vector, builder.CreateAlignedLoad(type->getElementType(), place, Align(4), isVolatile), i);
      }
      if (isa<LoadInst>(access.inst)) access.inst->replaceAllUsesWith(vector);
      access.inst->eraseFromParent();
    }
    for (Instruction *inst : gone) inst->eraseFromParent(); // the last steps of an address come first
    array.eraseFromParent();
  }

  static unsigned getPointerOperandIndex(const Instruction *inst) {
    return isa<LoadInst>(inst) ? LoadInst::getPointerOperandIndex() : StoreInst::getPointerOperandIndex();
  }

  Function &function;
  const DataLayout &layout;
  SmallVector<Access, 16> accesses;
  SmallVector<Value *, 16> added; // numbers that are not needed if the array stays as it is
  SmallVector<Instruction *, 16> gone;
  AllocaInst *area = nullptr;
  Value *lane = nullptr;
  uint64_t unit = 4, used = 0;
};
} // namespace

void sharePrivateArrays(Function &function) {
  if (!function.isDeclaration()) PrivateArrays(function).run();
}
} // namespace gbe
