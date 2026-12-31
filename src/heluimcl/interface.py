import inspect
import functools
import textwrap

from .opencl_complier import OpenCL_compiler
from .helpers import CLType, TYPES, CompilerError


def kernel(func=None, complier=OpenCL_compiler):
    """Decorator that compiles a Python function into an OpenCL kernel.

    Supported forms::

        @kernel
        def add(...): ...

        @kernel(SITMLanguage)
        def add(...): ...

        @kernel(complier=SITMLanguage)
        def add(...): ...
    """
    # @kernel(SITMLanguage): the decorated position holds a compiler class.
    if inspect.isclass(func) and issubclass(func, OpenCL_compiler):
        return functools.partial(kernel, complier=func)

    # @kernel / @kernel(): no function supplied yet, return the decorator.
    if func is None:
        return functools.partial(kernel, complier=complier)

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
                    f"Unsupported argument type for '{name}': {typ}"
                )

            types[name] = typ

        return complier(clean, types=types).compile()

    return wrapper
