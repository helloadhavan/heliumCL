from heluimcl import __global, kernel, const

@kernel
def add(a: __global[const[int]],
        b: __global[const[int]],
        OUT: __global[int]):

    OUT[0] = a[0] + b[0]

print(add(1, 2, 3))