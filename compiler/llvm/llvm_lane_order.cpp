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

/* Which neighbours should share a thread? The hardware merges the accesses of a
 * thread to the same 64 bytes. With a[get_global_id(0) * n + k] neighbours in
 * dimension 0 are a row apart, so 16 of them read 16 lines, but neighbours in
 * dimension 1 read the same number. This finds the distance between the addresses of
 * neighbours in each dimension. It is only an estimate: every order gives the same
 * results, as long as the kernel does not ask for its place in the thread. */

#include "llvm_includes.hpp"

#include "llvm/llvm_gen_backend.hpp"
#include <cmath>

using namespace llvm;

namespace gbe {
namespace {
constexpr double unknown = NAN; // not looked at yet
constexpr double far = INFINITY;

/* The difference between the values of two neighbours */
double sum(double a, double b) { return std::isinf(a) || std::isinf(b) ? far : a + b; }
double product(double a, double factor) { return a == 0 || factor == 0 ? 0 : a * factor; }
double wider(double a, double b) { return std::abs(a) > std::abs(b) || std::isnan(b) ? a : b; }

class Distances {
public:
  Distances(Function &function, unsigned dimension) : dimension(dimension) {
    ReversePostOrderTraversal<Function *> blocks(&function);
    for (bool changed = true; changed;) {
      changed = false;
      for (BasicBlock *block : blocks)
        for (Instruction &inst : *block) {
          const double before = of(&inst), now = find(inst);
          if (std::isnan(now) || now == before || before == far) continue;
          known[&inst] = std::isnan(before) ? now : far; // it grows in a loop
          changed = true;
        }
    }
  }

  double of(const Value *value) const {
    if (!isa<Instruction>(value)) return 0;
    const auto it = known.find(value);
    return it == known.end() ? unknown : it->second;
  }

private:
  double find(Instruction &inst) const {
    const auto operand = [&](unsigned i) { return of(inst.getOperand(i)); };
    const auto constant = [&](unsigned i) { return dyn_cast<ConstantInt>(inst.getOperand(i)); };
    switch (inst.getOpcode()) {
    case Instruction::PHI: {
      double all = unknown;
      for (const Value *value : cast<PHINode>(inst).incoming_values()) all = wider(all, of(value));
      return all;
    }
    case Instruction::Select: return wider(operand(1), operand(2));
    case Instruction::Add:
    case Instruction::Or: return sum(operand(0), operand(1));
    case Instruction::Sub: return sum(operand(0), -operand(1));
    case Instruction::Mul:
      if (constant(1)) return product(operand(0), constant(1)->getValue().signedRoundToDouble());
      break;
    case Instruction::Shl:
      if (constant(1)) return product(operand(0), std::exp2(constant(1)->getLimitedValue(64)));
      break;
    case Instruction::LShr:
    case Instruction::AShr:
      if (constant(1)) return product(operand(0), std::exp2(-double(constant(1)->getLimitedValue(64))));
      break;
    case Instruction::And:
    case Instruction::URem:
      if (constant(1)) return operand(0);
      break;
    case Instruction::ZExt:
    case Instruction::SExt:
    case Instruction::Trunc:
    case Instruction::PtrToInt:
    case Instruction::IntToPtr:
    case Instruction::BitCast:
    case Instruction::AddrSpaceCast: return operand(0);
    case Instruction::GetElementPtr: {
      SmallMapVector<Value *, APInt, 4> factors;
      APInt constant(64, 0);
      double all = operand(0);
      if (!cast<GEPOperator>(inst).collectOffset(inst.getDataLayout(), 64, factors, constant)) break;
      for (const auto &[index, factor] : factors) all = sum(all, product(of(index), factor.signedRoundToDouble()));
      return all;
    }
    case Instruction::Call:
      switch (intrinsic(inst)) {
      case GEN_OCL_GET_LOCAL_ID0: return dimension == 0;
      case GEN_OCL_GET_LOCAL_ID1: return dimension == 1;
      case GEN_OCL_GET_LOCAL_ID2: return dimension == 2;
      case GEN_OCL_LANE: return 1;
      case GEN_OCL_GLOBAL_POINTER:
      case GEN_OCL_POINTER_BITS: return operand(0);
      default: break;
      }
    }
    double all = 0;
    for (const Value *value : inst.operands()) {
      const double one = of(value);
      if (std::isnan(one)) return unknown;
      if (one != 0) all = far;
    }
    return all;
  }

  static OCLInstrinsic intrinsic(const Instruction &inst) {
    const Function *callee = cast<CallInst>(inst).getCalledFunction();
    return callee ? findIntrinsic(callee->getName()) : GEN_OCL_NOT_FOUND;
  }

  const unsigned dimension;
  DenseMap<const Value *, double> known;
};

/* Images have their own order in memory. The other functions show the order of the work items */
bool dependsOnOrder(OCLInstrinsic id) {
  return (id >= GEN_OCL_READ_IMAGE_I && id <= GEN_OCL_WRITE_IMAGE_F) ||
         (id >= GEN_OCL_SIMD_ANY && id <= GEN_OCL_SIMD_SHUFFLE) || id == GEN_OCL_REGION || id == GEN_OCL_VME ||
         (id >= GEN_OCL_WORK_GROUP_MEMORY && id <= GEN_OCL_SUB_GROUP_BLOCK_WRITE_IMAGE);
}

/* Lines of memory that 16 neighbours need */
double lines(double distance) { return std::isnan(distance) ? 1 : std::clamp(std::abs(distance) * 16 / 64, 1., 16.); }
} // namespace

std::array<uint32_t, 3> findLaneOrder(Function &function, const LoopInfo &loops) {
  bool used[3] = {true, false, false};
  std::vector<std::pair<const Value *, double>> accesses; // the address and how often it is used
  for (BasicBlock &block : function)
    for (Instruction &inst : block) {
      const Value *address = getLoadStorePointerOperand(&inst);
      if (const auto *call = dyn_cast<CallInst>(&inst)) {
        const Function *callee = call->getCalledFunction();
        const OCLInstrinsic id = callee ? findIntrinsic(callee->getName()) : GEN_OCL_NOT_FOUND;
        if (dependsOnOrder(id)) return {0, 1, 2};
        if (id >= GEN_OCL_GET_LOCAL_ID0 && id <= GEN_OCL_GET_LOCAL_ID2) used[id - GEN_OCL_GET_LOCAL_ID0] = true;
        if (id >= GEN_OCL_ATOMIC_ADD && id <= GEN_OCL_ATOMIC_CMPXCHG) address = call->getArgOperand(0);
      }
      if (address && address->getType()->getPointerAddressSpace() != 0)
        accesses.emplace_back(address, std::exp2(3 * std::min(loops.getLoopDepth(&block), 8u)));
    }

  double cost[3];
  for (uint32_t dimension = 0; dimension < 3; dimension++) {
    const Distances distances(function, dimension);
    cost[dimension] = used[dimension] ? 0 : far;
    for (const auto &[address, count] : accesses) cost[dimension] += count * lines(distances.of(address));
  }
  // The groups follow dimension 0, so if it is all the same (transposing), another one gives compact blocks
  std::array<uint32_t, 3> order = {0, 1, 2};
  if (std::min(cost[1], cost[2]) <= cost[0]) order = {2, 1, 0};
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return cost[a] < cost[b]; });
  return order;
}

std::function<bool(const Value *)> findDenseAddresses(Function &function, const LoopInfo &loops) {
  const Distances distances(function, findLaneOrder(function, loops)[0]);
  return [=](const Value *address) { return std::abs(distances.of(address)) <= 4; };
}
} // namespace gbe
