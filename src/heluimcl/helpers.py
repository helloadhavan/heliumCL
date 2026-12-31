import ast

import pyopencl.cltypes as cltypes

BINARY_OP = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/"
}

# Base types -> OpenCL C type names.
# Keys are the numpy scalar types re-exported by pyopencl.cltypes
# (cltypes.uint is numpy.uint32, cltypes.uchar is numpy.uint8, ...).
# Python's builtins are kept as aliases so annotations written as
# ``__global[int]`` / ``__global[float]`` keep working.
TYPES = {
    cltypes.char: "char",
    cltypes.uchar: "uchar",
    cltypes.int: "int",
    cltypes.uint: "uint",
    cltypes.float: "float",
    int: "int",
    float: "float",
}

# Python builtin -> cltypes type, so every CLType carries one canonical
# base_type no matter how the annotation was spelled. Keep the two keys
# in TYPES and the values normalized here in sync.
TYPE_ALIASES = {
    int: cltypes.int,
    float: cltypes.float,
}

INT_TYPES = (cltypes.char, cltypes.uchar, cltypes.int, cltypes.uint)
FLOAT_TYPES = (cltypes.float,)

# Usual arithmetic conversions between the supported base types, following
# C/OpenCL promotion rules: char/uchar widen to int for arithmetic, a signed
# and unsigned mix goes to the unsigned type, and any float operand wins.
TYPE_PROMOTION = {
    (cltypes.char, cltypes.char): cltypes.int,
    (cltypes.char, cltypes.uchar): cltypes.int,
    (cltypes.char, cltypes.int): cltypes.int,
    (cltypes.char, cltypes.uint): cltypes.uint,
    (cltypes.char, cltypes.float): cltypes.float,
    (cltypes.uchar, cltypes.char): cltypes.int,
    (cltypes.uchar, cltypes.uchar): cltypes.int,
    (cltypes.uchar, cltypes.int): cltypes.int,
    (cltypes.uchar, cltypes.uint): cltypes.uint,
    (cltypes.uchar, cltypes.float): cltypes.float,
    (cltypes.int, cltypes.char): cltypes.int,
    (cltypes.int, cltypes.uchar): cltypes.int,
    (cltypes.int, cltypes.int): cltypes.int,
    (cltypes.int, cltypes.uint): cltypes.uint,
    (cltypes.int, cltypes.float): cltypes.float,
    (cltypes.uint, cltypes.char): cltypes.uint,
    (cltypes.uint, cltypes.uchar): cltypes.uint,
    (cltypes.uint, cltypes.int): cltypes.uint,
    (cltypes.uint, cltypes.uint): cltypes.uint,
    (cltypes.uint, cltypes.float): cltypes.float,
    (cltypes.float, cltypes.char): cltypes.float,
    (cltypes.float, cltypes.uchar): cltypes.float,
    (cltypes.float, cltypes.int): cltypes.float,
    (cltypes.float, cltypes.uint): cltypes.float,
    (cltypes.float, cltypes.float): cltypes.float,
}

COMPARISON = {
    ast.Lt: "<",
    ast.Gt: ">",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.LtE: "<=",
    ast.GtE: ">=",
}


def is_integer_type(base_type):
    return base_type in INT_TYPES


def is_float_type(base_type):
    return base_type in FLOAT_TYPES


class CLType:
    def __init__(self, base_type, space="", is_ptr=False, is_const=False):
        self.base_type = TYPE_ALIASES.get(base_type, base_type)
        self.space = space
        self.is_ptr = is_ptr
        self.is_const = is_const

    def to_c(self, name=""):
        c_base = TYPES[self.base_type]
        const_str = "const " if self.is_const else ""
        space_str = f"{self.space} " if self.space else ""
        ptr_str = "*" if self.is_ptr else ""

        return f"{space_str}{const_str}{c_base} {ptr_str}{name}".strip()


class __global:
    def __class_getitem__(cls, item):
        if isinstance(item, CLType):
            return CLType(item.base_type, "__global", True, item.is_const)

        return CLType(item, "__global", True)


class __local:
    def __class_getitem__(cls, item):
        if isinstance(item, CLType):
            return CLType(item.base_type, "__local", True, item.is_const)

        return CLType(item, "__local", True)


class const:
    def __class_getitem__(cls, item):
        if isinstance(item, CLType):
            return CLType(item.base_type, item.space, item.is_ptr, True)

        return CLType(item, is_const=True)


class CompilerError(Exception):
    pass
