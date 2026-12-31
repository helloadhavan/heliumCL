import inspect
import functools
import textwrap

from .opencl_complier import OpenCL_compiler
from .helpers import CLType, TYPES, CompilerError


def kernel(func, complier=OpenCL_compiler):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        source = inspect.getsource(func)
        clean = textwrap.dedent(source)
        signature = inspect.signature(func)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()

        types = {}

        for name, param in signature.parameters.items():
            typ = param.annotation

            if typ in TYPES:
                typ = CLType(typ)

            if not isinstance(typ, CLType) or typ.base_type not in TYPES:
                raise CompilerError(
                    f"Unsupported argument type: {typ}"
                )

            types[name] = typ

        return complier(clean, types=types).compile()

    return wrapper
