from ast import While
from typing import Any

from heluimcl.helpers import *

class OpenCL_compiler(ast.NodeVisitor):
    def __init__(self, text, indent=0, types=None, kernel=True, return_type=None):
        self.text = text
        self.indent = indent
        self.opencl_code = []
        self.types = dict(types or {})
        self.compiled = ""
        self.kernel = kernel
        self.return_type = return_type
        self.functions = ()

    def emit(self, code):
        self.opencl_code.append("    " * self.indent + code)

    def compile(self):
        tree = ast.parse(self.text)
        self.visit(tree)
        self.compiled = "\n".join(self.opencl_code)
        return self.compiled

    def visit_FunctionDef(self, node):
        params = []

        for arg in node.args.args:
            cl_type = self.types[arg.arg]
            params.append(cl_type.to_c(arg.arg))

        prefix = "__kernel void" if self.kernel else TYPES[self.return_type]

        self.emit(f"{prefix} {node.name}({', '.join(params)}) {{")
        self.indent += 1

        for statement in node.body:
            self.visit(statement)

        self.indent -= 1
        self.emit("}")

    def visit_Assign(self, node):
        value, typ = self.visit(node.value)

        if typ.is_ptr:
            raise CompilerError(
                f"Unsupported pointer assignment @line {node.lineno}"
            )

        for target in node.targets:
            if isinstance(target, ast.Name) and target.id not in self.types:
                name = target.id
                self.types[name] = CLType(typ.base_type)
                self.emit(f"{TYPES[typ.base_type]} {name} = {value};")
                continue

            if not isinstance(target, (ast.Name, ast.Subscript)):
                raise CompilerError(
                    f"Unsupported assignment target @line {node.lineno}"
                )

            name, target_type = self.visit(target)

            if target_type.is_const:
                raise CompilerError(
                    f"Cannot modify const variable '{name}' @line {node.lineno}"
                )

            if target_type.is_ptr:
                raise CompilerError(
                    f"Cannot assign scalar to pointer '{name}' @line {node.lineno}"
                )

            if is_integer_type(target_type.base_type) and is_float_type(typ.base_type):
                raise CompilerError(
                    f"Cannot assign float to int variable '{name}' @line {node.lineno}"
                )

            self.emit(f"{name} = {value};")

    def visit_Name(self, node):
        if node.id not in self.types:
            raise CompilerError(
                f"Unknown variable '{node.id}' @line {node.lineno}"
            )

        return node.id, self.types[node.id]

    def visit_Constant(self, node):
        typ = type(node.value)
        value = node.value

        if typ is bool or typ not in TYPES:
            raise CompilerError(
                f"Unsupported type: {typ} @line {node.lineno}"
            )

        if typ is float:
            return f"{value}f", CLType(float)

        return str(value), CLType(int)

    def visit_BinOp(self, node):
        left, ltyp = self.visit(node.left)
        right, rtyp = self.visit(node.right)

        op = BINARY_OP.get(type(node.op))

        if op is None:
            raise CompilerError(
                f"Unsupported operator: {type(node.op).__name__} "
                f"@line {node.lineno}"
            )

        if ltyp.is_ptr or rtyp.is_ptr:
            raise CompilerError(
                f"Cannot perform arithmetic on pointers @line {node.lineno}"
            )

        ltyp = ltyp.base_type
        rtyp = rtyp.base_type

        try:
            promoted_type = TYPE_PROMOTION[ltyp, rtyp]
        except KeyError:
            raise CompilerError(
                f"Unsupported operand types: {TYPES[ltyp]} {op} {TYPES[rtyp]} "
                f"@line {node.lineno}"
            ) from None

        if isinstance(node.op, ast.Div):
            promoted_type = float

            if is_integer_type(ltyp) and is_integer_type(rtyp):
                left = f"(float)({left})"

        return f"({left} {op} {right})", CLType(promoted_type)

    def visit_Return(self, node):
        if node.value is None:
            self.emit("return;")
            return

        if self.kernel:
            raise CompilerError(
                f"Kernel cannot return a value @line {node.lineno}"
            )

        value, typ = self.visit(node.value)
        self.emit(f"return {value};")

    def visit_Subscript(self, node):
        array, typ = self.visit(node.value)
        index, index_type = self.visit(node.slice)

        if not typ.is_ptr:
            raise CompilerError(
                f"'{array}' is not a pointer @line {node.lineno}"
            )

        if not is_integer_type(index_type.base_type) or index_type.is_ptr:
            raise CompilerError(
                f"Index must be an integer @line {node.lineno}"
            )

        return f"{array}[{index}]", CLType(typ.base_type, is_const=typ.is_const)

    def visit_Call(self, node):

        if not isinstance(node.func, ast.Name):
            raise CompilerError(
                f"Unsupported function call @line {node.lineno}"
            )

        name = node.func.id

        if name not in self.functions:
            raise CompilerError(
                f"Unknown function '{name}' @line {node.lineno}"
            )

        expected_types, return_type = self.functions[name]

        if len(node.args) != len(expected_types) or node.keywords:
            raise CompilerError(
                f"'{name}' expects {len(expected_types)} arguments "
                f"@line {node.lineno}"
            )

        arguments = []

        for arg, expected in zip(node.args, expected_types):

            value, typ = self.visit(arg)

            if typ.is_ptr:
                raise CompilerError(
                    f"Unexpected pointer in '{name}' "
                    f"@line {node.lineno}"
                )

            if expected is int:
                if not is_integer_type(typ.base_type):
                    raise CompilerError(
                        f"'{name}' expects an integer "
                        f"@line {node.lineno}"
                    )

            elif expected is float:
                if is_integer_type(typ.base_type):
                    value = f"(float)({value})"

                elif not is_float_type(typ.base_type):
                    raise CompilerError(
                        f"'{name}' expects a float "
                        f"@line {node.lineno}"
                    )

            arguments.append(value)

        return (
            f"{name}({', '.join(arguments)})",
            CLType(return_type),
        )

    def visit_Compare(self, node: ast.Compare):
        # Prevent chained comparisons like `0 < i < n` which C handles differently
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise CompilerError(
                f"Chained comparisons are not supported @line {node.lineno}"
            )

        op = COMPARISON.get(type(node.ops[0]))
        if op is None:
            raise CompilerError(
                f"Unsupported comparison operator @line {node.lineno}"
            )

        left, ltyp = self.visit(node.left)
        right, rtyp = self.visit(node.comparators[0])

        if ltyp.is_ptr or rtyp.is_ptr:
            raise CompilerError(
                f"Cannot compare pointers directly @line {node.lineno}"
            )

        return f"{left} {op} {right}", CLType(int)

    def visit_If(self, node: ast.If):
        cond, cond_type = self.visit(node.test)

        if cond_type.is_ptr:
            raise CompilerError(
                f"Pointer cannot be used as condition @line {node.lineno}"
            )

        self.emit(f"if ({cond}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)

        self.indent -= 1

        if node.orelse:
            if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                self.emit("} else")
                self.visit(node.orelse[0])
                return
            else:
                self.emit("} else {")
                self.indent += 1
                for stmt in node.orelse:
                    self.visit(stmt)
                self.indent -= 1

        self.emit("}")

    def visit_While(self, node: ast.While):
        cond, cond_type = self.visit(node.test)

        if cond_type.is_ptr:
            raise CompilerError(
                f"Pointer cannot be used as condition @line {node.lineno}"
            )

        self.emit(f"while ({cond}) {{")
        self.indent += 1
        for stmt in node.body:
            self.visit(stmt)
        self.indent -= 1
        self.emit("}")