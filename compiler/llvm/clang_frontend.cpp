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
#include <map>
#include <mutex>

#include <clang/AST/ASTConsumer.h>
#include <clang/Basic/Diagnostic.h>
#include <clang/Basic/Version.h>
#include <clang/CodeGen/CodeGenAction.h>
#include <clang/Frontend/CompilerInstance.h>
#include <clang/Frontend/CompilerInvocation.h>
#include <clang/Frontend/TextDiagnosticPrinter.h>
#include <clang/Lex/PPCallbacks.h>
#include <clang/Lex/Preprocessor.h>
#include <clang/Lex/PreprocessorOptions.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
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

/*! The precompiled header has the value without -cl-fast-relaxed-math. The file is only in memory: with a full name clang
   * does not look for it in the include folders */
static const char *const relaxedName = "/beignet-relaxed-math.h";
static const char *const relaxedSource = "#undef __FINITE_MATH_ONLY__\n#define __FINITE_MATH_ONLY__ 1\n";

bool parseBuildOptions(std::string_view text, BuildOptions &options, std::string &log) {
  std::vector<std::string> words;
  if (!splitOptions(text, words)) {
    log += "Invalid build option: there is a quote without its partner\n";
    return false;
  }

  std::string standard = "CL1.2";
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
      out.insert(out.end(), {word, "-D", "__FAST_RELAXED_MATH__=1", "-include", relaxedName});
    } else if (word == "-cl-opt-disable") {
      options.optimize = false; // clang would forbid to inline functions, but the hardware has no calls
    } else if (word == "-cl-uniform-work-group-size") {
      options.uniformGroups = true;
      out.push_back(word);
    } else if (readValue(word, "-dump-opt-llvm=", options.llvmFile) ||
               readValue(word, "-dump-opt-asm=", options.asmFile) ||
               readValue(word, "-dump-spir-binary=", options.bitcodeFile))
      continue;
    // Allowed, but nothing to do. -emit-llvm is always on
    else if (!contains({"-cl-denorms-are-zero", "-cl-strict-aliasing", "-cl-no-signed-zeros", "-cl-no-subgroup-ifp",
                        "-emit-llvm", "-g"},
                       word))
      out.push_back(word);
  }
  out.push_back("-cl-std=" + standard);
  // Many programs read the same memory with different types
  if (!std::ranges::contains(words, std::string_view("-cl-strict-aliasing"))) out.push_back("-relaxed-aliasing");

  out.push_back("-I" + dataFile("OCL_HEADER_FILE_DIR", "include"));
  const std::string header = dataFile("OCL_PCH_PATH", ("beignet-" + standard + ".pch").c_str());
  // Clang does not check the file (-fno-validate-pch), its options differ. Another version of Clang cannot read it
  if (clang::getClangFullVersion() == BEIGNET_PCH_CLANG && std::filesystem::exists(header))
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
  const auto invocation = makeInvocation(options.clang, messages);
  if (!invocation) return false;
  // Clang takes a word that is no option for the name of a source file. "-" is there if it has none
  for (const auto &input : invocation->getFrontendOpts().Inputs)
    if (input.getFile() != "-") {
      messages.out << "Invalid build option: " << input.getFile() << "\n";
      return false;
    }
  return true;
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

static const char *const sourceName = "stringInput.cl";

static std::vector<std::string> clangArguments(const std::string &headerDir, const BuildOptions &options) {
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
                              // Older versions of clang only warned, and programs such as ffmpeg rely on it
                              "-Wno-error=incompatible-pointer-types",
                              // The hardware takes subnormal floats for 0
                              "-fdenormal-fp-math-f32=preserve-sign,preserve-sign",
                              "-DGEN7_SAMPLER_CLAMP_BORDER_WORKAROUND",
                              "-cl-ext=" BEIGNET_CL_EXTENSIONS,
                          });
  if (OCL_DEBUGINFO) args.push_back("-debug-info-kind=limited");
  args.push_back(sourceName);
  return args;
}

static bool runClang(clang::FrontendAction &action, const char *source, const std::vector<std::string> &args,
                     std::string &log) {
  Messages messages(log);
  std::shared_ptr<clang::CompilerInvocation> invocation = makeInvocation(args, messages);
  if (!invocation) {
    log += "Invalid build option\n";
    return false;
  }
  for (const auto &[name, text] : {std::pair(sourceName, source), std::pair(relaxedName, relaxedSource)})
    invocation->getPreprocessorOpts().addRemappedFile(name, llvm::MemoryBuffer::getMemBuffer(text).release());

  clang::CompilerInstance compiler(invocation);
  compiler.setVerboseOutputStream(std::make_unique<llvm::raw_null_ostream>()); // "1 error generated."
  compiler.createDiagnostics(messages.printer, /*ShouldOwnClient=*/false);
  return compiler.ExecuteAction(action);
}

std::unique_ptr<llvm::Module> compileSource(llvm::LLVMContext &context, const char *source,
                                            const std::string &headerDir, const BuildOptions &options,
                                            std::string &log) {
  static std::once_flag once;
  std::call_once(once, setBlockScanLimit);
  if (OCL_OUTPUT_KERNEL_SOURCE) std::cout << source << std::endl;

  clang::EmitLLVMOnlyAction action(&context);
  if (!runClang(action, source, clangArguments(headerDir, options), log)) return nullptr;
  std::unique_ptr<llvm::Module> module = action.takeModule();
  dump(options.llvmFile, [&](llvm::raw_ostream &out) { module->print(out, nullptr); });
  dump(options.bitcodeFile, [&](llvm::raw_ostream &out) { llvm::WriteBitcodeToFile(*module, out); });
  return module;
}

static void hashText(llvm::SHA256 &hash, llvm::StringRef text) {
  hash.update(std::to_string(text.size()) + ":");
  hash.update(text);
}

/*! Only the preprocessor runs. Its result shows the time, macros and files that are missing */
class HashAction : public clang::ASTFrontendAction {
public:
  explicit HashAction(llvm::SHA256 &hash) : hash(hash) {}

private:
  /*! Pragmas are for the parser, there are no tokens of them */
  class Pragmas : public clang::PPCallbacks {
  public:
    Pragmas(clang::SourceManager &sources, llvm::SHA256 &hash) : sources(sources), hash(hash) {}
    void PragmaDirective(clang::SourceLocation place, clang::PragmaIntroducerKind) override {
      hashText(hash, "#pragma " + std::to_string(sources.getSpellingLineNumber(place)));
    }

  private:
    clang::SourceManager &sources;
    llvm::SHA256 &hash;
  };

  std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance &, llvm::StringRef) override {
    return std::make_unique<clang::ASTConsumer>();
  }

  void ExecuteAction() override {
    clang::Preprocessor &preprocessor = getCompilerInstance().getPreprocessor();
    clang::SourceManager &sources = preprocessor.getSourceManager();
    preprocessor.addPPCallbacks(std::make_unique<Pragmas>(sources, hash));
    preprocessor.EnterMainSourceFile();
    for (clang::Token token;;) {
      preprocessor.Lex(token);
      if (token.is(clang::tok::eof)) break;
      hashText(hash, token.isAnnotation() ? token.getName() : preprocessor.getSpelling(token));
    }

    std::map<std::string, llvm::StringRef> files;
    for (auto file = sources.fileinfo_begin(); file != sources.fileinfo_end(); ++file)
      if (const auto buffer = sources.getMemoryBufferForFileOrNone(file->first))
        files.emplace(file->first.getName(), buffer->getBuffer());
    for (const auto &[name, text] : files) {
      hashText(hash, name);
      hashText(hash, text);
    }
  }

  llvm::SHA256 &hash;
};

bool hashSource(const char *source, const BuildOptions &options, llvm::SHA256 &hash) {
  const std::vector<std::string> args = clangArguments("", options);
  for (const std::string &arg : args) hashText(hash, arg);
  hashText(hash, source);
  HashAction action(hash);
  std::string log;
  return runClang(action, source, args, log);
}
} /* namespace gbe */
