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

#include "llvm/clang_frontend.hpp"
#include "sys/cvar.hpp"
#include "sys/data_file.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <mutex>

#include <clang/Basic/Diagnostic.h>
#include <clang/Basic/Version.h>
#include <clang/CodeGen/CodeGenAction.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/CompilerInvocation.h>
#include <clang/Frontend/TextDiagnosticPrinter.h>
#include <clang/Lex/PreprocessorOptions.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

namespace gbe {
BVAR(OCL_OUTPUT_KERNEL_SOURCE, false);

static bool contains(std::initializer_list<std::string_view> list, std::string_view word) {
  return std::find(list.begin(), list.end(), word) != list.end();
}

/*! Split at spaces outside of quotes. The quotes stay in the words */
static bool splitOptions(std::string_view text, std::vector<std::string> &words) {
  std::string word;
  bool quoted = false;
  for (const char c : text) {
    if (c == '"') quoted = !quoted;
    if (!quoted && (c == ' ' || c == '\t' || c == '\n')) {
      if (!word.empty()) words.push_back(std::move(word));
      word.clear();
    } else
      word += c;
  }
  if (!word.empty()) words.push_back(std::move(word));
  return !quoted;
}

static std::string withoutQuotes(const std::string &word) {
  return word.size() >= 2 && word.front() == '"' && word.back() == '"' ? word.substr(1, word.size() - 2) : word;
}

/*! If the word starts with the name, value gets the rest */
static bool readValue(const std::string &word, std::string_view name, std::string &value) {
  if (!word.starts_with(name)) return false;
  value = word.substr(name.size());
  return true;
}

bool parseBuildOptions(std::string_view text, BuildOptions &options, std::string &log) {
  std::vector<std::string> words;
  if (!splitOptions(text, words)) {
    log += "Invalid build option: there is a quote without its partner\n";
    return false;
  }

  std::string standard = "CL1.2";
  bool precompiledHeader = true; // it was made for the usual options
  std::vector<std::string> &out = options.clang;
  for (const std::string &word : words) {
    if (!out.empty() && out.back() == "-I")
      out.push_back(withoutQuotes(word));
    else if (word.starts_with("-I\""))
      out.insert(out.end(), {"-I", withoutQuotes(word.substr(2))});
    else if (readValue(word, "-cl-std=", standard)) {
      if (!contains({"CL1.0", "CL1.1", "CL1.2", "CL3.0", "CL3.1"}, standard)) {
        log += "Invalid build option: " + word + " (this device supports CL1.0, CL1.1, CL1.2, CL3.0 and CL3.1)\n";
        return false;
      }
    } else if (word == "-cl-fp32-correctly-rounded-divide-sqrt") {
      log += "Invalid build option: " + word + " (CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT is not set for this device)\n";
      return false;
    } else if (word == "-cl-fast-relaxed-math") {
      options.fastMath = true;
      out.insert(out.end(), {word, "-D", "__FAST_RELAXED_MATH__=1"});
    } else if (readValue(word, "-dump-opt-llvm=", options.llvmFile) ||
               readValue(word, "-dump-opt-asm=", options.asmFile) ||
               readValue(word, "-dump-spir-binary=", options.bitcodeFile))
      continue;
    // Allowed, but nothing to do. -emit-llvm is always on
    else if (!contains({"-cl-denorms-are-zero", "-cl-strict-aliasing", "-cl-opt-disable", "-cl-no-signed-zeros",
                        "-cl-uniform-work-group-size", "-cl-no-subgroup-ifp", "-emit-llvm", "-g"},
                       word))
      out.push_back(word);
    if (contains({"-cl-fast-relaxed-math", "-cl-finite-math-only", "-cl-unsafe-math-optimizations"}, word))
      precompiledHeader = false;
  }
  out.push_back("-cl-std=" + standard);
  // Many programs read the same memory with different types
  if (std::ranges::find(words, "-cl-strict-aliasing") == words.end()) out.push_back("-relaxed-aliasing");

  out.push_back("-I" + dataFile("OCL_HEADER_FILE_DIR", "include"));
  const std::string header = dataFile("OCL_PCH_PATH", ("beignet-" + standard + ".pch").c_str());
  // Clang does not check the file (-fno-validate-pch), its options differ. Another version of Clang cannot read it
  if (precompiledHeader && clang::getClangFullVersion() == BEIGNET_PCH_CLANG && std::filesystem::exists(header))
    out.insert(out.end(), {"-fno-validate-pch", "-include-pch", header, "-isysroot",
                           std::filesystem::path(header).parent_path().string()});
  else
    out.insert(out.end(), {"-include", "ocl.h"});
  return true;
}

/*! Writes the messages of clang into a string */
class Messages {
public:
  explicit Messages(std::string &log)
      : out(log), printer(new clang::TextDiagnosticPrinter(out, options)),
        engine(llvm::makeIntrusiveRefCnt<clang::DiagnosticIDs>(), options, printer) {
    options.ShowCarets = false;
  }
  clang::DiagnosticOptions options;
  llvm::raw_string_ostream out;
  clang::TextDiagnosticPrinter *printer; //!< The engine deletes it
  clang::DiagnosticsEngine engine;
};

static std::shared_ptr<clang::CompilerInvocation> makeInvocation(const std::vector<std::string> &options,
                                                                 Messages &messages) {
  std::vector<const char *> args;
  for (const std::string &option : options) args.push_back(option.c_str());
  auto invocation = std::make_shared<clang::CompilerInvocation>();
  if (!clang::CompilerInvocation::CreateFromArgs(*invocation, args, messages.engine)) return nullptr;
  return invocation;
}

bool checkClangOptions(const BuildOptions &options, std::string &log) {
  Messages messages(log);
  return makeInvocation(options.clang, messages) != nullptr;
}

/*! The kernels have long basic blocks. By default GVN only looks at the last 100
   *  instructions for a load of the same address */
static void setBlockScanLimit() {
  auto &options = llvm::cl::getRegisteredOptions();
  if (const auto it = options.find("memdep-block-scan-limit"); it != options.end())
    it->second->addOccurrence(0, it->second->ArgStr, "200");
}

/*! Write a file for the search of errors */
template <typename F> static void dump(const std::string &file, F write) {
  if (file.empty()) return;
  std::error_code error;
  llvm::raw_fd_ostream out(file, error);
  if (!error) write(out);
}

std::unique_ptr<llvm::Module> compileSource(llvm::LLVMContext &context, const char *source,
                                            const std::string &headerDir, const BuildOptions &options,
                                            std::string &log) {
  static std::once_flag once;
  std::call_once(once, setBlockScanLimit);
  if (OCL_OUTPUT_KERNEL_SOURCE) std::cout << source << std::endl;

  const char *fileName = "stringInput.cl";
  std::vector<std::string> args;
  if (!headerDir.empty()) args = {"-I", headerDir};
  args.insert(args.end(), options.clang.begin(), options.clang.end());
  args.insert(args.end(), {
                              "-x",
                              "cl",
                              "-triple",
                              "spir",
                              "-emit-llvm",
                              "-disable-llvm-optzns",
                              "-fno-builtin",
                              "-cl-kernel-arg-info",
                              "-ffp-contract=on",
                              // The hardware takes subnormal floats for 0
                              "-fdenormal-fp-math-f32=preserve-sign,preserve-sign",
                              "-DGEN7_SAMPLER_CLAMP_BORDER_WORKAROUND",
                              "-cl-ext=" BEIGNET_CL_EXTENSIONS,
                          });
  if (OCL_DEBUGINFO) args.push_back("-debug-info-kind=limited");
  args.push_back(fileName);

  Messages messages(log);
  std::shared_ptr<clang::CompilerInvocation> invocation = makeInvocation(args, messages);
  if (!invocation) {
    log += "Invalid build option\n";
    return nullptr;
  }
  invocation->getPreprocessorOpts().addRemappedFile(fileName, llvm::MemoryBuffer::getMemBuffer(source).release());

  clang::CompilerInstance compiler(invocation);
  compiler.setVerboseOutputStream(std::make_unique<llvm::raw_null_ostream>()); // "1 error generated."
  compiler.createDiagnostics(messages.printer, /*ShouldOwnClient=*/false);
  clang::EmitLLVMOnlyAction action(&context);
  if (!compiler.ExecuteAction(action)) return nullptr;
  std::unique_ptr<llvm::Module> module = action.takeModule();
  dump(options.llvmFile, [&](llvm::raw_ostream &out) { module->print(out, nullptr); });
  dump(options.bitcodeFile, [&](llvm::raw_ostream &out) { llvm::WriteBitcodeToFile(*module, out); });
  return module;
}
} /* namespace gbe */
