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
 * \file cvar.hpp
 * Settings from environment variables, for the search of errors
 */

#ifndef __GBE_CVAR_HPP__
#define __GBE_CVAR_HPP__

#include <string>

namespace gbe {
/*! The value of an environment variable within limits */
int readSetting(const char *name, int min, int value, int max);

/*! "NAME=value" of every variable that readSetting() found */
std::string &foundSettings();

/*! Put line numbers into the assembly output */
extern const bool OCL_DEBUGINFO;
} /* namespace gbe */

/*! Declare a number that an environment variable of the same name can change */
#define IVAR(NAME, MIN, VALUE, MAX) static const int NAME = gbe::readSetting(#NAME, MIN, VALUE, MAX)

/*! Declare a switch that an environment variable of the same name can change */
#define BVAR(NAME, VALUE) static const bool NAME = gbe::readSetting(#NAME, 0, VALUE, 1)

#endif /* __GBE_CVAR_HPP__ */
