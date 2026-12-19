"""Hints for the compiler.  The branch hint: which way a test of compiled code
usually goes, emitted as ``llvm.expect``; without it the compiler lays out the
blocks of a rarely true test inside a loop (see the kernel loop of
``kernel.build``).  The alignment hint: the enclosing function and its loops
start on a boundary of the fetch window, so their place in it no longer
depends on what is linked in front of them."""

import functools
from collections.abc import Callable
from typing import Any, cast

import numba as nb
from llvmlite import ir as llvm_ir
from numba.core import cgutils

from numpy_groupies.npg_numba.jit import intrinsic_stable


def _emit_expect(builder: Any, condition: Any, expected: bool) -> Any:
    """The condition, passed through ``llvm.expect`` with the value it usually has."""
    flag = llvm_ir.IntType(1)
    expect_type = llvm_ir.FunctionType(flag, [flag, flag])
    expect = cgutils.get_or_insert_function(builder.module, expect_type, "llvm.expect.i1")
    return builder.call(expect, [condition, llvm_ir.Constant(flag, int(expected))])


def _likely_definition(typingctx: Any, condition: Any) -> tuple[Any, Callable[..., Any]]:
    """The typing and the code of ``likely``."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        return _emit_expect(builder, args[0], True)

    return nb.types.boolean(nb.types.boolean), codegen


def _unlikely_definition(typingctx: Any, condition: Any) -> tuple[Any, Callable[..., Any]]:
    """The typing and the code of ``unlikely``."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        return _emit_expect(builder, args[0], False)

    return nb.types.boolean(nb.types.boolean), codegen


# the condition, marked for the compiler as usually or as rarely true: the
# blocks a rarely true condition guards are laid out apart from the hot path
# of a loop, the ones of a usually true condition in it.  (numba's annotation
# gives an intrinsic the signature of its definition, the typing context
# included)
likely = cast("Callable[[bool], bool]", intrinsic_stable(_likely_definition))
unlikely = cast("Callable[[bool], bool]", intrinsic_stable(_unlikely_definition))


# the bytes the front end of the processor fetches as one window: a loop that
# starts on such a boundary sits at the same place within the windows in every
# build, whatever is linked in front of its function
CODE_ALIGNMENT = 64


def _find_successors(terminator: llvm_ir.Instruction) -> list[llvm_ir.Block]:
    """The blocks a terminator can jump to: the operands of a branch, the
    default and the cases of a switch."""
    successors = [operand for operand in terminator.operands if isinstance(operand, llvm_ir.Block)]
    if isinstance(terminator, llvm_ir.SwitchInstr):
        successors += [terminator.default, *(block for _, block in terminator.cases)]
    return successors


def _find_back_edges(function: llvm_ir.Function) -> list[llvm_ir.Instruction]:
    """The branches of ``function`` that jump back to a block on the path to
    them from the entry: the latches of its loops (numba's control flow is
    reducible)."""
    successors = {block: _find_successors(block.terminator) for block in function.blocks}
    latches = []
    on_path = {function.entry_basic_block}
    seen = {function.entry_basic_block}
    stack = [(function.entry_basic_block, iter(successors[function.entry_basic_block]))]
    while stack:
        block, pending = stack[-1]
        target = next(pending, None)
        if target is None:
            stack.pop()
            on_path.discard(block)
        elif target in on_path:
            latches.append(block.terminator)
        elif target not in seen:
            seen.add(target)
            on_path.add(target)
            stack.append((target, iter(successors[target])))
    return latches


def _describe_aligned(function: llvm_ir.Function, describe: Callable[[list[str]], None], buf: list[str]) -> None:
    """The text of ``function`` with ``llvm.loop.align`` on the latch of each
    of its loops - attached when the text is made, the function is complete
    only then."""
    latches = [latch for latch in _find_back_edges(function) if "llvm.loop" not in latch.metadata]
    if latches:
        module = function.module
        alignment = module.add_metadata(
            [llvm_ir.MetaDataString(module, "llvm.loop.align"), llvm_ir.IntType(32)(CODE_ALIGNMENT)]
        )
        for latch in latches:
            # a loop's identity refers to itself; the name only keeps the node
            # apart from the equal ones of the module until then
            loop = module.add_metadata(
                [llvm_ir.MetaDataString(module, f"{function.name} {latch.parent.name}"), alignment]
            )
            loop.operands = (loop, alignment)
            latch.set_metadata("llvm.loop", loop)
    describe(buf)


def _align_function_and_loops_definition(typingctx: Any) -> tuple[Any, Callable[..., Any]]:
    """The enclosing function and its loops start on a boundary of
    ``CODE_ALIGNMENT`` bytes."""

    def codegen(context: Any, builder: Any, signature: Any, args: Any) -> Any:
        # llvmlite offers no alignment of a function and no loop metadata, so
        # both go through its internals: an llvmlite that no longer renders a
        # function through ``descr`` loses the loop alignment silently (the
        # tests see it); an LLVM that no longer takes ``align`` among the
        # attributes refuses to parse the kernel
        function = builder.function
        if not getattr(function, "is_aligned_by_hint", False):
            # ``align N`` among the attributes of a definition: the parser of
            # LLVM moves it to the alignment of the function (the attribute
            # set of llvmlite refuses the name, its ``add`` is bypassed)
            set.add(function.attributes, f"align {CODE_ALIGNMENT}")
            function.descr = functools.partial(_describe_aligned, function, function.descr)
            function.is_aligned_by_hint = True
        return context.get_dummy_value()

    return nb.types.none(), codegen


# the enclosing function and its loops, aligned to the fetch window: their
# speed no longer depends on what the linker puts in front
align_function_and_loops = cast("Callable[[], None]", intrinsic_stable(_align_function_and_loops_definition))
