# heliumCL

A lightweight Python DSL for OpenCL kernels.

heliumCL lets you write OpenCL kernels as ordinary Python functions. The source of the
function is parsed with `ast`, type-checked against the annotations you provide, and
emitted as OpenCL C. Two front-ends are included:

1. **`@kernel`** — decorate a function, get OpenCL C source back.
2. **`@runtime` + `with STIMLang(...)`** — write a plain Python function that owns the host
   buffers and an SIMT kernel launched over a global work size.

---

## Table of contents

- [Installation](#installation)
- [Quick start](#quick-start)
  - [Compile a kernel to OpenCL C](#compile-a-kernel-to-opencl-c)
  - [Run a kernel on the device](#run-a-kernel-on-the-device)
- [Types and address spaces](#types-and-address-spaces)
- [Type promotion rules](#type-promotion-rules)
- [Supported Python subset](#supported-python-subset)
- [Runtime requirements](#runtime-requirements)
- [API reference](#api-reference)
- [Limitations](#limitations)
- [License](#license)

---

## Installation

The package requires:

- Python 3.9+
- [`numpy`](https://numpy.org/)
- [`pyopencl`](https://documen.tician.de/pyopencl/) plus a working OpenCL platform
  (e.g. [PoCL](https://pocl.cc/) for CPU-only machines, or a vendor ICD such as
  `pocl-opencl-icd`, `intel-opencl-icd`, `mesa-opencl-icd`, ROCm or the NVIDIA driver).

```sh
pip install numpy pyopencl
pip install heliumcl
```

From a checkout of this repository:

```sh
pip install -e .
```

Verify the install and check that an OpenCL device is visible:

```sh
python -c "import pyopencl as cl; print(cl.get_platforms())"
```

---

## Quick start

### Compile a kernel to OpenCL C

`@kernel` inspects the decorated function, binds the annotations to OpenCL types, and
returns the generated source. Calling the decorated function with sample arguments
returns a `str` containing the OpenCL C program.

```python
from heluimcl import kernel, __global, const

@kernel
def add(a: __global[const[int]],
        b: __global[const[int]],
        out: __global[int]):
    out[0] = a[0] + b[0]

print(add(1, 2, 3))
```

Output:

```c
__kernel void add(__global const int *a, __global const int *b, __global int *out) {
    out[0] = (a[0] + b[0]);
}
```

The arguments you pass are only used to resolve the signature — no device work happens.

### Run a kernel on the device

Decorate the host function with `@runtime`. `STIMLang` declares the kernel's typed
arguments, the launch geometry, and then the `with` block is the kernel body. It is
rewritten into an OpenCL kernel over the named parameters, and the surrounding Python
code stays on the host.

```python
import numpy as np

from heluimcl import runtime, STIMLang, __global, const

@runtime
def add(a, b):
    n = len(a)

    result = np.empty_like(a)

    with STIMLang(
        {
            "a": __global[const[float]],
            "b": __global[const[float]],
            "result": __global[float],
            "n": int,
        },
        global_size=n,
    ) as lg:
        i = lg.get_global_id(0)

        if i < n:
            if a[i] < b[i]:
                result[i] = a[i] + b[i]
            else:
                result[i] = b[i]

    return result


a = np.array([1, 1, 2, 3, 4], dtype=np.float32)
b = np.array([0, 5, 6, 7, 8], dtype=np.float32)

out = add(a, b)
assert np.array_equal(out, a + b)
```

Kernel arguments are pulled from the enclosing scope by name, so a name used inside the
`with` block must match a key in the type dictionary. Pass `debug=True` to print the
generated OpenCL C before launching:

```python
with STIMLang(types, global_size=n, local_size=(256,), debug=True) as lg:
    ...
```

---

## Types and address spaces

Base types come from `pyopencl.cltypes`, with Python's `int` and `float` kept as aliases
so annotations stay readable.

| Annotation | OpenCL C type |
| --- | --- |
| `cltypes.char` | `char` |
| `cltypes.uchar` | `uchar` |
| `cltypes.int`, `int` | `int` |
| `cltypes.uint` | `uint` |
| `cltypes.float`, `float` | `float` |

Address spaces and qualifiers are expressed with subscripted helpers:

| Annotation | OpenCL C type |
| --- | --- |
| `__global[float]` | `__global float *` |
| `__local[float]` | `__local float *` |
| `const[float]` | `const float` |
| `__global[const[float]]` | `__global const float *` |
| `__local[const[float]]` | `__local const float *` |

`__global` and `__local` produce pointers (`is_ptr=True`); `const` only sets the
qualifier. A bare base type such as `float` or `int` is a scalar argument.

```python
@kernel
def scale(a: __global[const[cltypes.uint]],
          out: __global[cltypes.float]):
    out[0] = a[0] / 2
```

```c
__kernel void scale(__global const uint *a, __global float *out) {
    out[0] = ((float)(a[0]) / 2);
}
```

Local buffers are passed as `pyopencl.LocalMemory` and cannot be read on the host.
Global buffers must be `numpy` arrays with a dtype matching the annotation, C-contiguous
and non-empty; writable (non-`const`) buffers must also be writeable and are copied back
to the host after the launch.

---

## Type promotion rules

Arithmetic follows the usual C/OpenCL conversions:

- `char` and `uchar` widen to `int` for arithmetic.
- A signed/unsigned mix resolves to the unsigned type.
- Any `float` operand wins.
- `/` always produces a `float`; when both operands are integers the left operand is
  cast first, e.g. `(float)(a[0]) / 2`.

The rules are exposed as `TYPE_PROMOTION` (a `(left, right) -> result` dictionary of
`cltypes` types) alongside `COMPARISON`, the supported comparison operator map, if you
want to inspect them:

```python
import pyopencl.cltypes as ct
from heluimcl import TYPE_PROMOTION

assert TYPE_PROMOTION[ct.int, ct.uint] is ct.uint
assert TYPE_PROMOTION[ct.uint, ct.float] is ct.float
```

---

## Supported Python subset

Inside a kernel body (`@kernel` function, or a `STIMLang` `with` block):

- `+`, `-`, `*`, `/` on scalars; no arithmetic on pointers.
- Comparisons `<`, `>`, `==`, `!=`, `<=`, `>=`; chained comparisons
  (`0 < i < n`) are rejected.
- `if` / `elif` / `else`.
- Assignment to a new local variable or to `name[index]`.
- Subscripting a pointer with an integer index, e.g. `a[i]`.
- Calls to the built-in helpers declared by `simt.py`:

  | Category | Functions |
  | --- | --- |
  | IDs and sizes | `get_global_id`, `get_local_id`, `get_group_id`, `get_global_size` |
  | Math | `sin`, `cos`, `sqrt`, `pow`, `log`, `exp` |

In `STIMLang` blocks, call these through the alias bound by the `with` statement
(`lg.get_global_id(0)`); the transformer strips the alias before code generation.

Assigning a `float` to an integer variable, modifying a `const` variable, assigning a
scalar to a pointer, and using a pointer as a condition or comparison operand all raise
`CompilerError`.

---

## Runtime requirements

`OpenCLRuntime` owns the context, command queue and a program cache keyed by source.

- `runtime.execute(...)` builds (or reuses) the program, verifies every argument, allocates
  buffers with `COPY_HOST_PTR`, launches the kernel, copies writable buffers back and
  releases all buffers in a `finally` block.
- Passing the same `numpy` array under several argument names reuses one buffer.
- `get_runtime()` returns a lazily created process-wide default runtime; `set_runtime()`
  installs your own. `clear_cache()` drops cached programs.

The default runtime calls `cl.create_some_context(interactive=False)`, so a platform must
be available without prompting. To select a device explicitly, construct the runtime and
pass it to `STIMLang`:

```python
import pyopencl as cl

from heluimcl import OpenCLRuntime

context = cl.Context(devices=cl.get_platforms()[0].get_devices())
rt = OpenCLRuntime(context)

with STIMLang(types, global_size=n, runtime=rt) as lg:
    ...
```

---

## API reference

| Name | Description |
| --- | --- |
| `@kernel` / `@kernel(complier=...)` | Compile a typed function into OpenCL C source. Also accepts the compiler class positionally: `@kernel(SITMLanguage)`. |
| `@runtime` | Rewrites a host function's `with STIMLang(...)` blocks into kernel launches. Rejects closures and `async def`. |
| `STIMLang(arguments, global_size, local_size=None, runtime=None, debug=False)` | Declares kernel arguments and launch geometry; work sizes accept an int or a 1–3 element sequence. |
| `SITMLanguage` | The default compiler class for SIMT kernels (registers the OpenCL built-ins). |
| `OpenCL_compiler` | The base `ast.NodeVisitor` that emits OpenCL C; subclass and override to add built-ins. |
| `OpenCLRuntime`, `get_runtime()`, `set_runtime()` | Context/queue management and program caching. |
| `CLType(base_type, space="", is_ptr=False, is_const=False)` | A typed value; `.to_c(name)` renders the C declaration. |
| `__global[...]`, `__local[...]`, `const[...]` | Annotation helpers for address spaces and qualifiers. |
| `TYPES`, `TYPE_PROMOTION`, `COMPARISON` | Exported lookup tables. |
| `CompilerError` | Raised for every unsupported construct or type error. |

`__all__` exports: `OpenCL_compiler`, `CompilerError`, `CLType`, `TYPES`, `kernel`,
`runtime`, `OpenCLRuntime`, `get_runtime`, `STIMLang`, `TYPE_PROMOTION`, `COMPARISON`,
`__global`, `__local`, `const`.

Note that the importable package name is `heluimcl` (matching `src/heluimcl/`), while
the project is branded **heliumCL**.

---

## Limitations

- Kernels are always `__kernel void`; kernels cannot `return` a value.
- No loop constructs (`for`, `while`) are handled by the compiler yet.
- Function calls are limited to the built-in table on `SITMLanguage`; user-defined helper
  functions are not supported.
- `bool`, strings, complex numbers and other Python literals are rejected.
- `@runtime` does not support closures or `async def`, and defaults/annotations on the
  host function are preserved without being re-evaluated.
- Local (`__local`) memory is passed as `pyopencl.LocalMemory` and is not validated for
  size against the kernel's expectations.

---

## License

See [`LICENSE`](LICENSE).
