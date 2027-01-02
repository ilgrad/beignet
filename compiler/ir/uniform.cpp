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
 * split here: some lanes go one way from the branch, and the others wait at the
 * place where the ways meet or go another way. The lanes of one way stay
 * together. In a loop that not all lanes leave at once, they are the lanes that
 * are still in the loop.
 *
 * A register with several writes, like a loop counter, or one that outlives the
 * loop of its write may be needed by the lanes that do not take part in a write.
 * It is only uniform if its value never leaves the way on which it is written:
 * all reads are there, and it is not alive behind the way.
 */
#include "ir/uniform.hpp"
#include "ir/liveness.hpp"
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
  UniformAnalysis(Function &fn, const Liveness &liveness, const set<Register> &outlivesLoop)
      : fn(fn), liveness(liveness), outlivesLoop(outlivesLoop) {}

  void run(void) {
    collect();
    ordered = checkOrder();
    split.assign(blocks.size(), !ordered);
    leavesWay.assign(fn.regNum(), !ordered);
    findWays();
    for (bool changed = true; changed;) {
      changed = false;
      for (size_t block = 0; block < blocks.size(); ++block)
        blocks[block]->foreach([&](const Instruction &insn) {
          bool any = false, all = isUniform(insn);
          for (uint32_t i = 0; i < insn.getDstNum(); ++i) {
            const Register reg = insn.getDst(i);
            any = any || candidate[reg.value()];
            all = all && candidate[reg.value()] && !(split[block] && needsAllLanes(reg) && leavesWay[reg.value()]);
          }
          if (!any || all) return;
          for (uint32_t i = 0; i < insn.getDstNum(); ++i) candidate[insn.getDst(i).value()] = false;
          changed = true;
        });
      if (changed) findWays();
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
    written.resize(blocks.size());
    readers.resize(fn.regNum());
    for (size_t block = 0; block < blocks.size(); ++block) {
      const auto write = [&](Register reg) {
        if (needsAllLanes(reg)) written[block].insert(reg);
      };
      blocks[block]->foreach([&](const Instruction &insn) {
        for (uint32_t i = 0; i < insn.getDstNum(); ++i) write(insn.getDst(i));
        for (uint32_t i = 0; i < insn.getSrcNum(); ++i)
          if (needsAllLanes(insn.getSrc(i))) readers[insn.getSrc(i).value()].push_back(block);
      });
      for (Register reg : blocks[block]->definedPhiRegs) write(reg);
    }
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

  /*! Look at the branches that do not have a uniform condition any more */
  void findWays(void) {
    if (!ordered) return;
    isSplitBranch.resize(blocks.size());
    for (int block = 0; block < int(blocks.size()); ++block) {
      if (isSplitBranch[block] || next[block].size() < 2 || isUniform(blocks[block]->flowCondition)) continue;
      isSplitBranch[block] = true;
      std::vector<int> waysTo(blocks.size(), 0);
      std::vector<std::vector<bool>> ways;
      for (int to : next[block]) {
        ways.push_back(findWay(to, postIdom[block]));
        for (size_t b = 0; b < blocks.size(); ++b) waysTo[b] += ways.back()[b];
      }
      for (const std::vector<bool> &way : ways) checkWay(way, waysTo);
      // The graph is wrong about the place if lanes go around the loop to get there: the others do not wait for them, all
      // meet at the end of the loop
      const int meeting = postIdom[block];
      for (const auto &[header, latch] : loops)
        if (header <= block && block <= latch && header <= meeting && meeting <= latch &&
            (waysTo[header] || meeting == header))
          for (int b = header; b <= latch; ++b) {
            split[b] = true;
            for (Register reg : written[b]) leavesWay[reg.value()] = true;
          }
    }
  }

  /*! The blocks between a branch and the place where its ways meet */
  std::vector<bool> findWay(int first, int meeting) const {
    std::vector<bool> way(blocks.size(), false);
    std::vector<int> work;
    const auto add = [&](int block) {
      if (block == meeting || way[block]) return;
      way[block] = true;
      work.push_back(block);
    };
    add(first);
    while (!work.empty()) {
      const int block = work.back();
      work.pop_back();
      for (int to : next[block]) add(to);
    }
    return way;
  }

  /*! Which registers written on this way are needed elsewhere? */
  void checkWay(const std::vector<bool> &way, const std::vector<int> &waysTo) {
    std::vector<int> behind; // the blocks after the way
    for (size_t block = 0; block < blocks.size(); ++block) {
      if (!way[block]) continue;
      split[block] = true;
      for (int to : next[block])
        if (to < int(blocks.size()) && !way[to]) behind.push_back(to);
    }
    for (size_t block = 0; block < blocks.size(); ++block) {
      if (!way[block]) continue;
      for (Register reg : written[block]) {
        if (leavesWay[reg.value()]) continue;
        leavesWay[reg.value()] =
            waysTo[block] > 1 || std::ranges::any_of(readers[reg.value()], [&](int reader) { return !way[reader]; }) ||
            std::ranges::any_of(behind, [&](int to) { return liveness.getLiveIn(blocks[to]).contains(reg); });
      }
    }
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
  const Liveness &liveness;
  const set<Register> &outlivesLoop;
  std::vector<BasicBlock *> blocks;
  std::vector<uint32_t> writes;           //!< of each register, more than 1 for a PHI
  std::vector<set<Register>> written;     //!< in each block, only those of needsAllLanes()
  std::vector<std::vector<int>> readers;  //!< blocks that read a register of needsAllLanes()
  std::vector<bool> leavesWay;            //!< registers that lanes need that did not take part in a write
  std::vector<bool> split;                //!< blocks that not all lanes run together
  std::vector<bool> isSplitBranch;        //!< blocks whose branch splits the lanes
  std::vector<bool> candidate;            //!< registers that may be uniform
  Graph next, previous;                   //!< of the blocks, the last node is the end of the program
  std::vector<std::pair<int, int>> loops; //!< first and last block
  std::vector<int> postIdom;              //!< where the ways from a block meet
  bool ordered = false;                   //!< false: suppose that all blocks are split
};
} /* anonymous namespace */

void findUniformRegisters(Function &fn, const Liveness &liveness, const set<Register> &outlivesLoop) {
  UniformAnalysis(fn, liveness, outlivesLoop).run();
}

} /* namespace ir */
} /* namespace gbe */
