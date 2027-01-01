from heluimcl.opencl_complier import OpenCL_compiler
from heluimcl.helpers import CLType, TYPES, CompilerError
from heluimcl.runtime import get_runtime


# OpenCL built-ins

def get_global_id(n: int): pass
def get_local_id(n: int): pass
def get_group_id(n: int): pass
def get_global_size(n: int): pass

def sin(x: float): pass
def cos(x: float): pass
def sqrt(x: float): pass
def pow(x: float, y: float): pass
def log(x: float): pass
def exp(x: float): pass


class SITMLanguage(OpenCL_compiler):

    def __init__(
        self,
        text: str,
        indent: int = 0,
        types=None,
        kernel=True,
        return_type=None,
    ):
        super().__init__(
            text,
            indent,
            types,
            kernel,
            return_type,
        )

        self.functions = {
            "get_global_id": ((int,), int),
            "get_local_id": ((int,), int),
            "get_group_id": ((int,), int),
            "get_global_size": ((int,), int),

            "sin": ((float,), float),
            "cos": ((float,), float),
            "sqrt": ((float,), float),
            "log": ((float,), float),
            "exp": ((float,), float),

            "pow": ((float, float), float),
        }


class STIMLang:

    compiler = SITMLanguage

    def __init__(
        self,
        arguments,
        global_size,
        local_size=None,
        runtime=None,
        debug=False,
    ):
        self.types = {}

        self.global_size = self._normalize_size(global_size)

        self.local_size = (
            self._normalize_size(local_size)
            if local_size is not None
            else None
        )

        self.runtime = runtime
        self.debug = debug

        for name, typ in arguments.items():

            if not isinstance(name, str) or not name.isidentifier():
                raise CompilerError(
                    f"Invalid kernel argument name: {name!r}"
                )

            if not isinstance(typ, CLType):
                if typ not in TYPES:
                    raise CompilerError(
                        f"Unsupported type for '{name}': {typ}"
                    )

                typ = CLType(typ)

            if typ.base_type not in TYPES:
                raise CompilerError(
                    f"Unsupported base type for '{name}'"
                )

            self.types[name] = typ

    @staticmethod
    def _normalize_size(size):
        if isinstance(size, int):
            size = (size,)

        size = tuple(size)

        if not 1 <= len(size) <= 3:
            raise ValueError(
                "Work size must have 1 to 3 dimensions"
            )

        if any(dim <= 0 for dim in size):
            raise ValueError(
                "Work dimensions must be positive"
            )

        return size

    def launch(self, body, scope):

        arguments = {}

        for name in self.types:
            if name not in scope:
                raise NameError(
                    f"Kernel argument '{name}' is undefined"
                )

            arguments[name] = scope[name]

        params = ", ".join(self.types)

        source = (
            f"def helium_kernel({params}):\n"
            + "\n".join(
                "    " + line
                for line in body.splitlines()
            )
        )

        compiler = self.compiler(
            source,
            types=self.types,
            kernel=True,
        )

        opencl_source = compiler.compile()

        if self.debug:
            print(opencl_source)

        runtime = (
            self.runtime
            if self.runtime is not None
            else get_runtime()
        )

        runtime.execute(
            source=opencl_source,
            kernel_name="helium_kernel",
            types=self.types,
            arguments=arguments,
            global_size=self.global_size,
            local_size=self.local_size,
        )

    def __enter__(self):
        raise RuntimeError(
            "STIMLang must be used inside an "
            "@runtime decorated function"
        )

    def __exit__(self, exc_type, exc_value, traceback):
        return False