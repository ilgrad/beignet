/**
 * \file program_cache.hpp
 * Built programs on the disk, so that the next start of an application does not compile them again
 */
#ifndef __GBE_PROGRAM_CACHE_HPP__
#define __GBE_PROGRAM_CACHE_HPP__

#include <cstdint>
#include <memory>
#include <string>

namespace gbe {
struct BuildOptions;
class Program;

/*! The place of one program in the cache: $OCL_CACHE_DIR or ~/.cache/beignet. The name of
 *  its file is a hash of all that the compiler reads. An empty OCL_CACHE_DIR switches the
 *  cache off. Errors of the disk have no effect except that the program is compiled */
class ProgramCache {
public:
  ProgramCache(uint32_t deviceID, const char *source, const BuildOptions &options);
  /*! nullptr if it is not there or damaged. Otherwise the log gets the messages of its build */
  std::unique_ptr<Program> read(std::string &log) const;
  void write(const Program &program, const std::string &log) const;

private:
  uint32_t deviceID;
  std::string directory, file; //!< Empty if the program cannot be in the cache
};
} /* namespace gbe */

#endif /* __GBE_PROGRAM_CACHE_HPP__ */
