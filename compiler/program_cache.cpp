#include "program_cache.hpp"
#include "backend/program.hpp"
#include "llvm/clang_frontend.hpp"
#include "sys/cvar.hpp"
#include "sys/data_file.hpp"
#include "sys/serialize.hpp"

#include <dlfcn.h>
#include <sys/stat.h>

#include <clang/Basic/Version.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/CachePruning.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/SHA256.h>
#include <llvm/Support/raw_ostream.h>

namespace fs = llvm::sys::fs;

namespace gbe {
constexpr uint64_t MAX_CACHE_SIZE = 256 << 20;

/*! Changes when the file is installed again, even with the same time of its contents */
static std::string fileState(const std::string &path) {
  struct stat state;
  if (stat(path.c_str(), &state) != 0) return path + "\n";
  return path + " " + std::to_string(state.st_size) + " " + std::to_string(state.st_ctim.tv_sec) + "." +
         std::to_string(state.st_ctim.tv_nsec) + "\n";
}

static std::string libraryState(void *function) {
  Dl_info library;
  return dladdr(function, &library) ? fileState(library.dli_fname) : "";
}

/*! The compiler in this process. It is read at the start: an update can replace the files later */
static const std::string compilerState = libraryState(reinterpret_cast<void *>(&libraryState)) +
                                         libraryState(reinterpret_cast<void *>(&clang::getClangFullVersion)) +
                                         libraryState(reinterpret_cast<void *>(&llvm::sys::fs::getMainExecutable)) +
                                         clang::getClangFullVersion() + "\n";

static std::string cacheDirectory() {
  if (const char *path = getenv("OCL_CACHE_DIR")) return path;
  llvm::SmallString<128> path;
  if (!llvm::sys::path::cache_directory(path) || !llvm::sys::path::is_absolute(path)) return "";
  llvm::sys::path::append(path, "beignet");
  return std::string(path);
}

ProgramCache::ProgramCache(uint32_t deviceID, const char *source, const BuildOptions &options)
    : deviceID(deviceID), directory(cacheDirectory()) {
  // The user wants to see how it is compiled
  const bool hasOutput = !options.llvmFile.empty() || !options.bitcodeFile.empty() || !options.asmFile.empty() ||
                         foundSettings().find("OCL_OUTPUT_") != std::string::npos;
  if (directory.empty() || hasOutput) return;

  llvm::SHA256 hash;
  hash.update(compilerState + foundSettings() + std::to_string(deviceID) + (options.fastMath ? " fast" : "") +
              (options.optimize ? "\n" : " O0\n"));
  hash.update(fileState(dataFile("OCL_BITCODE_LIB_PATH", "beignet.a")));
  for (const std::string &option : options.clang)
    if (option.ends_with(".pch")) hash.update(fileState(option));
  if (!hashSource(source, options, hash)) return;
  // pruneCache() wants this beginning of the name
  file = directory + "/llvmcache-" + llvm::toHex(hash.final(), /*LowerCase=*/true);
}

/*! Before the contents */
static std::string checksum(std::string_view contents) {
  llvm::SHA256 hash;
  hash.update(contents);
  return llvm::toHex(hash.final());
}

std::unique_ptr<Program> ProgramCache::read(std::string &log) const {
  if (file.empty()) return nullptr;
  const auto data = llvm::MemoryBuffer::getFile(file);
  if (!data) return nullptr;
  std::string_view contents = (*data)->getBuffer();
  const size_t checksumSize = 2 * sizeof(llvm::SHA256().final());
  if (contents.size() < checksumSize || checksum(contents.substr(checksumSize)) != contents.substr(0, checksumSize))
    return nullptr;
  contents.remove_prefix(checksumSize);

  BinaryReader in(contents);
  std::string messages, binary;
  in.read(messages);
  in.read(binary);
  auto program = std::make_unique<Program>(deviceID);
  if (!in.atEnd() || !program->read(binary)) return nullptr;
  log += messages;
  return program;
}

void ProgramCache::write(const Program &program, const std::string &log) const {
  if (file.empty()) return;
  BinaryWriter contents;
  contents.write(log);
  contents.write(program.write());

  // Other processes see the whole file or nothing
  int descriptor;
  llvm::SmallString<128> temporary;
  if (fs::create_directories(directory, /*IgnoreExisting=*/true, fs::owner_all) ||
      fs::createUniqueFile(directory + "/llvmcache-%%%%%%%%.tmp", descriptor, temporary, fs::OF_None,
                           fs::owner_read | fs::owner_write))
    return;
  llvm::raw_fd_ostream out(descriptor, /*shouldClose=*/true);
  out << checksum(contents.str()) << contents.str();
  out.close();
  const bool failed = out.has_error();
  out.clear_error(); // otherwise the destructor ends the process
  if (failed || fs::rename(temporary, file)) {
    fs::remove(temporary);
    return;
  }

  llvm::CachePruningPolicy policy;
  policy.MaxSizeBytes = MAX_CACHE_SIZE;
  policy.Expiration = std::chrono::seconds(0);
  llvm::consumeError(llvm::pruneCache(directory, policy).takeError());
}
} /* namespace gbe */
