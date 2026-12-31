from heluimcl.opencl_complier import OpenCL_compiler

# dummy functions, opencl already has these functions
# the complier is smart enough to know that these functions are already implemented in opencl,
# so we don't need to implement them again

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
    """
    SITM (Single Instruction Thread Multiple) language definition for heliumCL
    also the main complier for this language, it is mostly same to opencl
    """

    def __init__(self, text: str, indent: int = 0, types=None, kernel=True,
                 return_type=None):
        super().__init__(text, indent, types, kernel, return_type)
        self.functions = (
            "get_global_id",
            "get_local_id",
            "get_group_id",
            "get_global_size",
            "sin", "cos",
            "sqrt", "pow",
            "log", "exp"
        )

