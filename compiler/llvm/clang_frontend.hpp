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
 */

/**
 * \file clang_frontend.hpp
 * From OpenCL C to LLVM IR
 */

#ifndef __GBE_CLANG_FRONTEND_HPP__
#define __GBE_CLANG_FRONTEND_HPP__

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
class SHA256;
} // namespace llvm

namespace gbe {
/*! The options of clBuildProgram, clCompileProgram or clLinkProgram */
struct BuildOptions {
  std::vector<std::string> clang; //!< What clang gets
  bool fastMath = false;          //!< -cl-fast-relaxed-math
  bool optimize = true;           //!< false for -cl-opt-disable
  bool uniformGroups = false;     //!< -cl-uniform-work-group-size
  // To look at the results, for the search of errors in this compiler
  std::string llvmFile;    //!< -dump-opt-llvm=
  std::string bitcodeFile; //!< -dump-spir-binary=
  std::string asmFile;     //!< -dump-opt-asm=
};

/*! Sort the options. On an error the log gets "Invalid build option: ..." */
bool parseBuildOptions(std::string_view text, BuildOptions &options, std::string &log);

/*! Does clang know all of them? */
bool checkClangOptions(const BuildOptions &options, std::string &log);

/*! nullptr if the source has errors. headerDir (may be empty) is searched for
   *  #include first */
std::unique_ptr<llvm::Module> compileSource(llvm::LLVMContext &context, const char *source,
                                            const std::string &headerDir, const BuildOptions &options,
                                            std::string &log);

/*! Add all that clang reads for this source, except the precompiled header. Not for sources with errors: false */
bool hashSource(const char *source, const BuildOptions &options, llvm::SHA256 &hash);
} /* namespace gbe */

#endif /* __GBE_CLANG_FRONTEND_HPP__ */
