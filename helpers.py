import ast

BINARY_OP = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/"
}

TYPES = {
    int: "int",
    float: "float"
}

TYPE_PROMOTION = {
    (int, int): int,
    (float, float): float,
    (int, float): float,
    (float, int): float
}

COMPARISON = {
    ast.Lt: "<",
    ast.Gt: ">",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.LtE: "<=",
    ast.GtE: ">=",
}

class CLType:
    def __init__(self, base_type, space="", is_ptr=False, is_const=False):
        self.base_type = base_type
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