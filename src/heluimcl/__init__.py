""" HeliumCL - A Python library for compiling Python code to OpenCL
and a lightweight Python DSL for OpenCL kernels"""

__version__ = '0.1.0'
__author__ = 'Adhavan Yuvaraj'
__email__ = 'helloadhavan@gmail.com'

from .opencl_complier import OpenCL_compiler, CompilerError, CLType, TYPES
from .helpers import TYPE_PROMOTION, COMPARISON, __global, __local, const
from .interface import kernel

__all__ = [
    "OpenCL_compiler",
    "CompilerError",
    "CLType",
    "TYPES",
    "kernel",
    "TYPE_PROMOTION",
    "COMPARISON",
    "__global",
    "__local",
    "const"
]