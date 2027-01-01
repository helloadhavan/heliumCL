import numpy as np

from heluimcl import (
    runtime,
    STIMLang,
    __global,
    const,
)

# Basic test to check if the basic features of HeliumCL work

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
        #debug=True,
    ) as lg:

        i = lg.get_global_id(0)

        if i < n:
            # test multiple if statements
            if a[i] < b[i]:
                result[i] = a[i] + b[i]
            else:
                result[i] = b[i]


    return result


a = np.array([1, 1, 2, 3, 4], dtype=np.float32)
b = np.array([0, 5, 6, 7, 8], dtype=np.float32)
expected = a + b

out = add(a, b)

assert isinstance(out, np.ndarray)
assert np.array_equal(out, expected)