import pyopencl.cltypes as ct

from heluimcl import __global, const, kernel
from heluimcl.helpers import TYPE_PROMOTION


@kernel
def uint_add(a: __global[const[ct.uint]],
             b: __global[const[ct.uint]],
             out: __global[ct.uint]):
    out[0] = a[0] + b[0]


@kernel
def char_copy(a: __global[const[ct.char]],
              out: __global[ct.char]):
    out[0] = a[0]


@kernel
def uchar_copy(a: __global[const[ct.uchar]],
               out: __global[ct.uchar]):
    out[0] = a[0]


@kernel
def uint_div(a: __global[const[ct.uint]],
             out: __global[ct.float]):
    out[0] = a[0] / 2


src = uint_add(1, 2, 3)
print(src)
assert "__global const uint *a" in src
assert "__global const uint *b" in src
assert "__global uint *out" in src
assert "out[0] = (a[0] + b[0]);" in src

src = char_copy(1, 2)
print(src)
assert "__global const char *a" in src
assert "__global char *out" in src

src = uchar_copy(1, 2)
print(src)
assert "__global const uchar *a" in src
assert "__global uchar *out" in src

# int / int division must cast to float
src = uint_div(1, 2)
print(src)
assert "(float)(a[0])" in src

# char/uchar widen to int, signed/unsigned binds to uint, float wins
assert TYPE_PROMOTION[ct.char, ct.uchar] is ct.int
assert TYPE_PROMOTION[ct.int, ct.uint] is ct.uint
assert TYPE_PROMOTION[ct.uint, ct.float] is ct.float

print("all new type checks passed")
