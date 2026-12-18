"""Branch hints for the compiler: which way a test of compiled code usually
goes, emitted as ``llvm.expect``.  Without them the compiler lays out the
blocks of a test that is rarely true inside a loop (see the kernel loop of
``kernel.build``)."""

from collections.abc import Callable
from typing import Any, cast

import numba as nb
from llvmlite import ir as llvm_ir
from numba.core import cgutils

from numpy_groupies.npg_numba.jit import intrinsic_stable


def _expect_rare_definition(typingctx: Any, condition: Any) -> tuple[Any, Callable[..., Any]]:
    """The typing and the code of ``expect_rare``."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        flag = llvm_ir.IntType(1)
        expect_type = llvm_ir.FunctionType(flag, [flag, flag])
        expect = cgutils.get_or_insert_function(builder.module, expect_type, "llvm.expect.i1")
        return builder.call(expect, [args[0], llvm_ir.Constant(flag, 0)])

    return nb.types.boolean(nb.types.boolean), codegen


# the condition, marked for the compiler as rarely true: the blocks it guards
# are laid out apart from the hot path of a loop.  (numba's annotation gives an
# intrinsic the signature of its definition, the typing context included)
expect_rare = cast("Callable[[bool], bool]", intrinsic_stable(_expect_rare_definition))
