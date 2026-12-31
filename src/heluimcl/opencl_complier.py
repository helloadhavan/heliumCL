from src.heluimcl.helpers import *

class OpenCL_compiler(ast.NodeVisitor):
    def __init__(self, text, indent=0, types=None, kernel=True, return_type=None):
        self.text = text
        self.indent = indent
        self.opencl_code = []
        self.types = dict(types or {})
        self.compiled = ""
        self.kernel = kernel
        self.return_type = return_type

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

            if target_type.base_type is int and typ.base_type is float:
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

        if typ not in TYPES:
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

        promoted_type = TYPE_PROMOTION[ltyp, rtyp]

        if isinstance(node.op, ast.Div):
            promoted_type = float

            if ltyp is int and rtyp is int:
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