"""Fixes of the memory numba and llvmlite hold on to while they compile,
patched into the running interpreter before the suite compiles anything.

The cold-cache suite compiles a few thousand specializations in every worker,
and what a compile leaves behind adds up to more than a CI runner holds.  The
fixes are reported upstream; each one is applied only where the bug is still
in place, so a release that fixes it makes its patch a no-op.  Loaded as a
pytest plugin (``-p numpy_groupies.tests.numba_patches`` in the ``addopts``),
so it runs in the controlling process and in every worker before the conftest
imports the package.

Not patched here, since it lives in the C++ of libllvmlite: every PassBuilder
leaks its PassInstrumentationCallbacks (numba/llvmlite#1524).
"""

import dis

from llvmlite import binding as ll
from llvmlite.binding import ffi, newpassmanagers
from numba.core import codegen


def patch_pass_manager_disposal() -> bool:
    """Whether the pass manager disposal was patched: where the installed llvmlite still has the no-op
    ``_dispose`` (numba/llvmlite#1518, fixed in llvmlite 0.51).  The module and the function
    pass manager inherit the no-op ``_dispose`` of ``ObjectRef`` instead of the
    one of ``NewPassManager``, so no pass manager is ever freed - the largest
    part of the memory a compile keeps."""
    patched = False
    for cls in (newpassmanagers.ModulePassManager, newpassmanagers.FunctionPassManager):
        if cls._dispose is ffi.ObjectRef._dispose:
            cls._dispose = newpassmanagers.NewPassManager._dispose
            patched = True
    return patched


def _get_module_for_linking(self: codegen.CPUCodeLibrary) -> ll.ModuleRef:
    """``CPUCodeLibrary._get_module_for_linking`` without keeping its clone:
    the clone is linked in with ``preserve=True``, which copies it again, so
    holding it for the lifetime of the library only doubles its IR."""
    self._ensure_finalized()
    if self._shared_module is not None:
        return self._shared_module
    mod = self._final_module
    to_fix = []
    nfuncs = 0
    for fn in mod.functions:
        nfuncs += 1
        if not fn.is_declaration and fn.linkage == ll.Linkage.external:
            to_fix.append(fn.name)
    if nfuncs == 0:
        raise RuntimeError(f"library unfit for linking: no available functions in {self}")
    if to_fix:
        mod = mod.clone()
        for name in to_fix:
            # (marks the symbol WEAK where serialized into an ELF file)
            mod.get_function(name).linkage = "linkonce_odr"
    return mod


def patch_shared_module() -> bool:
    """Whether the shared module was patched: where numba still stores a second copy of the optimized
    module of every library linked into a caller or written to the cache in ``_shared_module``
    (numba/numba#11052)."""
    method = codegen.CPUCodeLibrary._get_module_for_linking
    stores = {ins.argval for ins in dis.get_instructions(method) if ins.opname == "STORE_ATTR"}
    if "_shared_module" not in stores:
        return False
    codegen.CPUCodeLibrary._get_module_for_linking = _get_module_for_linking
    return True


# applied on import, before a single kernel is compiled; the header of the run
# says which of them were needed
_APPLIED = [
    name
    for name, patch in (
        ("llvmlite#1518 pass manager disposal", patch_pass_manager_disposal),
        ("numba#11052 shared module", patch_shared_module),
    )
    if patch()
]


def pytest_report_header() -> str:
    """The patches the installed numba and llvmlite needed."""
    return f"numba memory patches: {', '.join(_APPLIED) or 'none needed'}"
