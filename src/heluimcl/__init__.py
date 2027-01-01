""" HeliumCL - A Python library for compiling Python code to OpenCL
and a lightweight Python DSL for OpenCL kernels"""

__version__ = '0.1.0'
__author__ = 'Adhavan Yuvaraj'
__email__ = 'helloadhavan@gmail.com'

from .opencl_complier import OpenCL_compiler
from .helpers import (
    CompilerError,
    CLType,
    TYPES,
    TYPE_PROMOTION,
    COMPARISON,
    __global,
    __local,
    const,
)

from .interface import kernel
from .runtime import (
    OpenCLRuntime,
    get_runtime,
)

from .transformer import runtime
from .language.simt import STIMLang


__all__ = [
    "OpenCL_compiler",
    "CompilerError",
    "CLType",
    "TYPES",
    "kernel",
    "runtime",
    "OpenCLRuntime",
    "get_runtime",
    "STIMLang",
    "TYPE_PROMOTION",
    "COMPARISON",
    "__global",
    "__local",
    "const",
]