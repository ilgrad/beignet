#!/usr/bin/env python3
# Writes the convert_* functions of OpenCL C:
#   gen_convert.py h             the declarations
#   gen_convert.py cl TEMPLATE   the functions, after the helpers in TEMPLATE
import sys

BITS = {"long": 64, "ulong": 64, "int": 32, "uint": 32, "short": 16, "ushort": 16, "char": 8, "uchar": 8}
FLOATS = ("half", "float", "double")
TYPES = [*BITS, *FLOATS]
ROUND = {"_rte": "__gen_ocl_rnde", "_rtz": "__gen_ocl_rndz", "_rtp": "__gen_ocl_rndu", "_rtn": "__gen_ocl_rndd"}


def limits(type):
    bits = BITS[type]
    return (0, 2**bits - 1) if type[0] == "u" else (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)


def literal(value):
    if value == -(2**63):
        return "LONG_MIN"
    return f"{value}UL" if value >= 2**63 else f"{value}L"


def saturate(to, source):
    """The code of convert_TO_sat(SOURCE x), None: an instruction of the GPU does it."""
    low, high = limits(to)
    if source in FLOATS:
        if source == "float" and BITS[to] < 64:
            return None
        # high + 1 is the first number that does not fit, NaN gives 0
        inside = f"x > {float(low).hex()}f ? ({to})x : {f'x == x ? {literal(low)} : 0' if low else '0'}"
        return f"return x >= {float(high + 1).hex()}f ? {literal(high)} : {inside};"
    source_low, source_high = limits(source)
    if low <= source_low and source_high <= high:
        return "return x;"
    if BITS[source] < 64 and BITS[to] <= BITS[source]:
        return None
    x = "x"
    if source_low < low:
        x = f"x < {literal(low)} ? {literal(low)} : {x}"
    if source_high > high:
        x = f"x > {literal(high)} ? {literal(high)} : {x}"
    return f"return {x};"


def scalar(to, source, mode):
    """The code of convert_TO MODE (SOURCE x)"""
    if source == "half":
        return f"return {f'({to})x' if to in FLOATS else f'convert_{to}{mode}((float)x)'};"
    if mode == "_sat":
        return saturate(to, source)
    saturated = mode.startswith("_sat")
    rounding = mode.removeprefix("_sat")
    function = f"convert_{to}_sat" if saturated else f"({to})"
    if rounding and source in FLOATS and to not in FLOATS:
        return f"return {function}({ROUND[rounding]}{'_f64' if source == 'double' else ''}(x));"
    if to == "half" and mode in ("_rtz", "_rtp", "_rtn"):
        # Integers that a float cannot hold are too large for half in any case
        return f"return __convert_half{mode}({'' if source in FLOATS else '(float)'}x);"
    # Not every number fits into the mantissa
    inexact = to == "float" and (source == "double" or BITS.get(source, 0) >= 32) or to == "double" and BITS.get(source) == 64
    if rounding in ("_rtz", "_rtp", "_rtn") and inexact:
        return f"return __convert_{to}{rounding}(x);"
    return f"return {function}(x);"


header = sys.argv[1] == "h"
if header:
    print('#ifndef __OCL_CONVERT_H__\n#define __OCL_CONVERT_H__\n#include "ocl_types.h"\n')
else:
    print(open(sys.argv[2]).read())

for mode in ["", "_sat", *ROUND, *("_sat" + rounding for rounding in ROUND)]:
    for size in ["", 2, 3, 4, 8, 16]:
        for source in TYPES:
            for to in TYPES:
                if to in FLOATS and mode.startswith("_sat"):
                    continue
                prototype = f"OVERLOADABLE {to}{size} convert_{to}{size}{mode}({source}{size} x)"
                if header:
                    code = None
                elif to == source:
                    code = "return x;"
                elif not size:
                    code = scalar(to, source, mode)
                else:
                    parts = ", ".join(f"convert_{to}{mode}(x.s{i:X})" for i in range(size))
                    code = f"return ({to}{size})({parts});"
                # Without CONST the compiler takes a call for an access to memory
                print(prototype + (f" {{ {code} }}" if code else " CONST;"))

if header:
    print("#endif")
