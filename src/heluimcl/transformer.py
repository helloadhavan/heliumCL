import ast
import inspect
import functools
import textwrap

from .helpers import CompilerError


class LanguageAttributeTransformer(ast.NodeTransformer):
    """
    Converts:
        lg.get_global_id(0)

    Into:
        get_global_id(0)
    """

    def __init__(self, alias):
        self.alias = alias

    def visit_Call(self, node):

        self.generic_visit(node)

        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == self.alias
        ):
            node.func = ast.copy_location(
                ast.Name(
                    id=node.func.attr,
                    ctx=ast.Load(),
                ),
                node.func,
            )

        return node


class RuntimeTransformer(ast.NodeTransformer):

    languages = {
        "STIMLang",
    }

    def visit_With(self, node):

        if len(node.items) != 1:
            return self.generic_visit(node)

        item = node.items[0]
        context = item.context_expr

        # Ignore ordinary Python context managers
        if not isinstance(context, ast.Call):
            return self.generic_visit(node)

        if isinstance(context.func, ast.Name):
            language = context.func.id

        elif isinstance(context.func, ast.Attribute):
            language = context.func.attr

        else:
            return self.generic_visit(node)

        if language not in self.languages:
            return self.generic_visit(node)

        if not isinstance(item.optional_vars, ast.Name):
            raise CompilerError(
                f"Expected 'with {language}(...) as lg' "
                f"@line {node.lineno}"
            )

        alias = item.optional_vars.id

        attribute_transformer = (
            LanguageAttributeTransformer(alias)
        )

        body = []

        for statement in node.body:
            statement = attribute_transformer.visit(
                statement
            )

            body.append(statement)

        module = ast.Module(
            body=body,
            type_ignores=[],
        )

        ast.fix_missing_locations(module)

        kernel_body = ast.unparse(module)

        # Generate:
        # STIMLang(...).launch(kernel_body, locals())

        launch = ast.Expr(
            value=ast.Call(
                func=ast.Attribute(
                    value=context,
                    attr="launch",
                    ctx=ast.Load(),
                ),
                args=[
                    ast.Constant(value=kernel_body),

                    ast.Call(
                        func=ast.Name(
                            id="locals",
                            ctx=ast.Load(),
                        ),
                        args=[],
                        keywords=[],
                    ),
                ],
                keywords=[],
            )
        )

        return ast.copy_location(launch, node)


def runtime(func):

    if func.__closure__:
        raise CompilerError(
            "@runtime does not yet support closures"
        )

    if inspect.iscoroutinefunction(func):
        raise CompilerError(
            "@runtime does not yet support async functions"
        )

    source = inspect.getsource(func)
    source = textwrap.dedent(source)

    tree = ast.parse(source)

    function = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == func.__name__
        ),
        None,
    )

    if function is None:
        raise CompilerError(
            f"Could not locate function '{func.__name__}'"
        )

    # Prevent recursive decoration
    function.decorator_list = []

    # Preserve the original default values without
    # evaluating their expressions a second time.
    function.args.defaults = []

    function.args.kw_defaults = [
        None for _ in function.args.kwonlyargs
    ]

    # Avoid re-evaluating annotations
    for arg in (
        function.args.posonlyargs
        + function.args.args
        + function.args.kwonlyargs
    ):
        arg.annotation = None

    if function.args.vararg:
        function.args.vararg.annotation = None

    if function.args.kwarg:
        function.args.kwarg.annotation = None

    function.returns = None

    transformer = RuntimeTransformer()

    tree = transformer.visit(tree)

    ast.fix_missing_locations(tree)

    filename = inspect.getsourcefile(func) or "<heliumcl>"

    code = compile(
        tree,
        filename=filename,
        mode="exec",
    )

    namespace = {}

    exec(
        code,
        func.__globals__,
        namespace,
    )

    transformed = namespace[func.__name__]

    transformed.__defaults__ = func.__defaults__
    transformed.__kwdefaults__ = func.__kwdefaults__

    return functools.update_wrapper(
        transformed,
        func,
    )