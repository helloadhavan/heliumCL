from heluimcl import kernel, __global, const
from heluimcl.language.simt import SITMLanguage, get_global_id

@kernel(SITMLanguage)
def add(a: __global[int], b: __global[int], out: __global[int], n: const[int]):
    i = get_global_id(0)
    if i < n:
        out[i] = a[i] + b[i]

print(add(1, 2, 3, 4))