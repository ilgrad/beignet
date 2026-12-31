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
 * \file uniform.cpp
 *
 * A register is uniform if it holds the same value for all work items of a
 * thread. It then needs one element instead of 8 or 16, and one load instead of
 * one per work item. Such a register is written without the execution mask.
 *
 * The lanes of a thread run the blocks in the order of their labels, each lane
 * waits until the others reach its block. So the lanes run a block together
 * except in the blocks that depend on a condition that is not uniform, called
 * split here. A register with several writes, like a loop counter, or one that
 * outlives the loop of its write is only uniform if no write is in a split
 * block: the lanes that do not take part need the old value.
 */
#include "ir/uniform.hpp"
#include <algorithm>
#include <vector>

namespace gbe {
namespace ir {
namespace {

typedef std::vector<std::vector<int>> Graph;

/*! The immediate dominator of each node ("A simple, fast dominance algorithm",
 *  Cooper, Harvey, Kennedy). -1: not reached from the root */
std::vector<int> dominators(const Graph &next, const Graph &previous, int root) {
  std::vector<int> order(next.size(), -1), idom(next.size(), -1), postorder;
  std::vector<std::pair<int, size_t>> stack = {{root, 0}};
  order[root] = 0;
  while (!stack.empty()) {
    auto &[node, child] = stack.back();
    if (child < next[node].size()) {
      const int to = next[node][child++];
      if (order[to] < 0) {
        order[to] = 0;
        stack.push_back({to, 0});
      }
    } else {
      order[node] = postorder.size();
      postorder.push_back(node);
      stack.pop_back();
    }
  }
  idom[root] = root;
  for (bool changed = true; changed;) {
    changed = false;
    for (auto node = postorder.rbegin() + 1; node != postorder.rend(); ++node) {
      int best = -1;
      for (int p : previous[*node]) {
        if (idom[p] < 0) continue;
        if (best < 0) best = p;
        while (best != p)
          if (order[best] < order[p])
            best = idom[best];
          else
            p = idom[p];
      }
      if (idom[*node] != best) {
        idom[*node] = best;
        changed = true;
      }
    }
  }
  return idom;
}

class UniformAnalysis {
public:
  UniformAnalysis(Function &fn, const set<Register> &outlivesLoop) : fn(fn), outlivesLoop(outlivesLoop) {}

  void run(void) {
    collect();
    ordered = checkOrder();
    std::vector<bool> split = findSplitBlocks();
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t block = 0; block < blocks.size(); ++block)
        blocks[block]->foreach([&](const Instruction &insn) {
          bool any = false, all = isUniform(insn);
          for (uint32_t i = 0; i < insn.getDstNum(); ++i) {
            const Register reg = insn.getDst(i);
            any = any || candidate[reg.value()];
            all = all && candidate[reg.value()] && !(split[block] && needsAllLanes(reg));
          }
          if (!any || all) return;
          for (uint32_t i = 0; i < insn.getDstNum(); ++i) candidate[insn.getDst(i).value()] = false;
          changed = true;
        });
      if (changed) split = findSplitBlocks();
    }
    for (uint32_t reg = 0; reg < candidate.size(); ++reg)
      if (candidate[reg]) fn.setRegisterUniform(Register(reg), true);
    for (size_t block = 0; block < blocks.size(); ++block) blocks[block]->isSplit = split[block];
  }

private:
  void collect(void) {
    map<const BasicBlock *, int> index;
    writes.resize(fn.regNum());
    candidate.resize(fn.regNum());
    fn.foreachBlock([&](BasicBlock &bb) {
      index[&bb] = blocks.size();
      blocks.push_back(&bb);
      bb.foreach([&](const Instruction &insn) {
        for (uint32_t i = 0; i < insn.getDstNum(); ++i) writes[insn.getDst(i).value()]++;
      });
      for (Register reg : bb.definedPhiRegs) writes[reg.value()] += 2;
    });
    // Suppose that all are uniform until a write shows that they are not
    for (uint32_t reg = 0; reg < writes.size(); ++reg)
      candidate[reg] = writes[reg] > 0 && !fn.isSpecialReg(Register(reg)) && !fn.isUniformRegister(Register(reg)) &&
                       // may be in a flag register
                       (writes[reg] == 1 || fn.getRegisterFamily(Register(reg)) != FAMILY_BOOL);

    const int end = blocks.size();
    next.resize(end + 1);
    previous.resize(end + 1);
    for (int block = 0; block < end; ++block) {
      for (const BasicBlock *to : blocks[block]->flow) next[block].push_back(index[to]);
      if (next[block].empty()) next[block].push_back(end);
      for (int to : next[block]) previous[to].push_back(block);
    }
  }

  /*! Do the lanes meet where the graph says so? Every jump back must be the one
   *  of a loop, and the blocks of the loop must stand together. */
  bool checkOrder(void) {
    const int end = blocks.size();
    const std::vector<int> idom = dominators(next, previous, 0);
    postIdom = dominators(previous, next, end);
    if (std::count(idom.begin(), idom.end(), -1) || std::count(postIdom.begin(), postIdom.end(), -1)) return false;
    for (int latch = 0; latch < end; ++latch)
      for (int header : next[latch]) {
        if (header > latch) continue;
        std::vector<int> work = {latch};
        std::vector<bool> inLoop(end, false);
        inLoop[header] = inLoop[latch] = true;
        while (!work.empty()) {
          const int block = work.back();
          work.pop_back();
          if (block == header) continue;
          if (block == 0) return false; // another way into the loop
          for (int p : previous[block])
            if (!inLoop[p]) {
              inLoop[p] = true;
              work.push_back(p);
            }
        }
        for (int block = 0; block < end; ++block)
          if (inLoop[block] != (block >= header && block <= latch)) return false;
        loops.push_back({header, latch});
      }
    return true;
  }

  std::vector<bool> findSplitBlocks(void) const {
    std::vector<bool> split(blocks.size(), !ordered);
    if (!ordered) return split;
    std::vector<bool> done(blocks.size(), false);
    for (bool changed = true; changed;) {
      changed = false;
      for (int block = 0; block < int(blocks.size()); ++block) {
        if (done[block] || next[block].size() < 2 || (!split[block] && isUniform(blocks[block]->flowCondition)))
          continue;
        done[block] = changed = true;
        // All blocks between the branch and the place where its ways meet
        std::vector<bool> way(blocks.size(), false);
        for (int to : next[block])
          for (; to != postIdom[block]; to = postIdom[to]) way[to] = split[to] = true;
        // The lanes are in different iterations from now on
        for (const auto &[header, latch] : loops)
          if (way[header] && header <= block && block <= latch)
            std::fill(split.begin() + header, split.begin() + latch + 1, true);
      }
    }
    return split;
  }

  bool isUniform(Register reg) const { return candidate[reg.value()] || fn.isUniformRegister(reg); }

  /*! Does the instruction give the same result in all lanes? */
  bool isUniform(const Instruction &insn) const {
    // FIXME, ADDSAT and all vectors should be supported.
    switch (insn.getOpcode()) {
    case OP_SIMD_ID:
    case OP_MBREAD:
    case OP_ATOMIC:
    case OP_MUL_HI:
    case OP_HADD:
    case OP_RHADD:
    case OP_READ_ARF:
    case OP_SUBGROUP:
    case OP_TYPED_READ:
    case OP_ADDSAT: return false;
    case OP_LOAD:
      if (cast<LoadInstruction>(insn).isBlock() ||
          !(insn.getDstNum() == 1 || isDwordVector(cast<LoadInstruction>(insn))))
        return false;
      break;
    default: break;
    }
    for (uint32_t i = 0; i < insn.getDstNum(); ++i)
      if (fn.getRegisterFamily(insn.getDst(i)) == FAMILY_QWORD) return false;
    for (uint32_t i = 0; i < insn.getSrcNum(); ++i)
      if (!isUniform(insn.getSrc(i))) return false;
    return true;
  }

  /*! The vectors that LoadInstructionPattern::emitUntypedRead() reads */
  static bool isDwordVector(const LoadInstruction &load) {
    const Type type = load.getValueType();
    return load.isAligned() && load.getAddressSpace() != MEM_CONSTANT &&
           (type == TYPE_FLOAT || type == TYPE_U32 || type == TYPE_S32);
  }

  bool needsAllLanes(Register reg) const { return writes[reg.value()] > 1 || outlivesLoop.contains(reg); }

  Function &fn;
  const set<Register> &outlivesLoop;
  std::vector<BasicBlock *> blocks;
  std::vector<uint32_t> writes;           //!< of each register, more than 1 for a PHI
  std::vector<bool> candidate;            //!< registers that may be uniform
  Graph next, previous;                   //!< of the blocks, the last node is the end of the program
  std::vector<int> postIdom;              //!< where the ways from a block meet
  std::vector<std::pair<int, int>> loops; //!< first and last block
  bool ordered = false;                   //!< false: suppose that all blocks are split
};
} /* anonymous namespace */

void findUniformRegisters(Function &fn, const set<Register> &outlivesLoop) { UniformAnalysis(fn, outlivesLoop).run(); }

} /* namespace ir */
} /* namespace gbe */
