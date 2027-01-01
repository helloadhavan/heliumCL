"""
This file is responsible for everything involving the OpenCL device,
memory management, program compilation and execution.

CLType class already contains the information needed to distinguish pointers, constants, address spaces and scalar types
helpers.py .
"""


import numpy as np
import pyopencl as cl

from .helpers import CompilerError


class OpenCLRuntime:

    def __init__(self, context=None):
        self.context = (
            context
            if context is not None
            else cl.create_some_context(interactive=False)
        )

        self.queue = cl.CommandQueue(self.context)

        self.program_cache = {}

    def build(self, source):
        """Compile and cache an OpenCL program."""

        if source not in self.program_cache:
            program = cl.Program(self.context, source).build()
            self.program_cache[source] = program

        return self.program_cache[source]

    def execute(
        self,
        source,
        kernel_name,
        types,
        arguments,
        global_size,
        local_size=None,
    ):
        program = self.build(source)

        kernel = cl.Kernel(program, kernel_name)

        kernel_args = []
        output_buffers = []
        buffers = {}

        mf = cl.mem_flags

        try:
            for name, typ in types.items():

                value = arguments[name]

                if typ.is_ptr:

                    if typ.space == "__local":
                        if not isinstance(value, cl.LocalMemory):
                            raise TypeError(
                                f"'{name}' must be cl.LocalMemory"
                            )

                        kernel_args.append(value)
                        continue

                    if typ.space != "__global":
                        raise CompilerError(
                            f"Unsupported address space: {typ.space}"
                        )

                    if not isinstance(value, np.ndarray):
                        raise TypeError(
                            f"'{name}' must be a NumPy array"
                        )

                    expected_dtype = np.dtype(typ.base_type)

                    if value.dtype != expected_dtype:
                        raise TypeError(
                            f"'{name}' expects {expected_dtype}, "
                            f"got {value.dtype}"
                        )

                    if not value.flags.c_contiguous:
                        raise ValueError(
                            f"'{name}' must be C-contiguous"
                        )

                    if not typ.is_const and not value.flags.writeable:
                        raise ValueError(
                            f"'{name}' must be writable"
                        )

                    if value.nbytes == 0:
                        raise ValueError(
                            f"'{name}' cannot be an empty buffer"
                        )

                    # Reuse a buffer when the exact same array
                    # is passed under multiple argument names.
                    key = id(value)

                    if key not in buffers:

                        writable = any(
                            other.is_ptr
                            and other.space == "__global"
                            and not other.is_const
                            and arguments[other_name] is value
                            for other_name, other in types.items()
                        )

                        flags = (
                            mf.READ_WRITE
                            if writable
                            else mf.READ_ONLY
                        )

                        buffer = cl.Buffer(
                            self.context,
                            flags | mf.COPY_HOST_PTR,
                            hostbuf=value,
                        )

                        buffers[key] = buffer

                        if writable:
                            output_buffers.append(
                                (value, buffer)
                            )

                    kernel_args.append(buffers[key])

                else:
                    # Convert Python scalars to OpenCL-compatible
                    # NumPy scalars with the correct width.
                    scalar = typ.base_type(value)

                    kernel_args.append(scalar)

            # Launch kernel
            kernel(
                self.queue,
                global_size,
                local_size,
                *kernel_args,
            )

            # Copy writable arrays back to the host
            for array, buffer in output_buffers:
                cl.enqueue_copy(
                    self.queue,
                    array,
                    buffer,
                    is_blocking=False,
                )

            self.queue.finish()

        finally:
            for buffer in buffers.values():
                buffer.release()

    def clear_cache(self):
        self.program_cache.clear()


_default_runtime = None


def get_runtime():
    global _default_runtime

    if _default_runtime is None:
        _default_runtime = OpenCLRuntime()

    return _default_runtime

def set_runtime(runtime):
    global _default_runtime
    _default_runtime = runtime