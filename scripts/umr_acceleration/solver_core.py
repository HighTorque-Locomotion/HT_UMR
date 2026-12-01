"""Same Clarabel 0.11.1 algorithm and CSC inputs via a small native ABI.

Fresh constructor each call. No persistent scaling or structural-zero padding.
Only default settings with verbose=False and nonnegative/SOC cones use this
core build; other settings/cones retain the installed Python implementation.
"""

import ast, ctypes as ct, inspect, textwrap, linecache, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import clarabel

_LIBRARIES = {}
_default = clarabel.DefaultSettings()
_default.verbose = False
_DEFAULT_SIGNATURE = str(_default)


def library(root=None):
    root = Path(root) if root is not None else Path(__file__).parent / "clarabel_core"
    if clarabel.__version__ != "0.11.1":
        raise RuntimeError("Core adapter requires validated Clarabel 0.11.1")
    if str(root) not in _LIBRARIES:
        record = json.loads((root / "build.json").read_text())
        binary = root / record["library"]
        if record["clarabel_version"] != "0.11.1" or record["abi"] != 1:
            raise RuntimeError("Core build version mismatch")
        for name, digest in record["source_hashes"].items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Core source changed; rebuild and revalidate")
        if hashlib.sha256(binary.read_bytes()).hexdigest() != record["library_sha256"]:
            raise RuntimeError("Core binary changed; rebuild and revalidate")
        _LIB = ct.CDLL(str(binary))
        _LIB.hpx_new.argtypes = (
            [ct.c_size_t, ct.c_size_t]
            + [ct.c_void_p] * 8
            + [ct.c_size_t, ct.c_void_p, ct.c_void_p]
        )
        _LIB.hpx_new.restype = ct.c_void_p
        _LIB.hpx_solve.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]
        _LIB.hpx_solve.restype = ct.c_int
        _LIB.hpx_free.argtypes = [ct.c_void_p]
        _LIB.hpx_free.restype = None
        _LIBRARIES[str(root)] = _LIB
    return _LIBRARIES[str(root)]


class CoreSolver:
    load_library = staticmethod(library)

    def __init__(self, P, q, A, b, cones, settings):
        self.ptr = None
        if str(settings) != _DEFAULT_SIGNATURE:
            raise ValueError("Unsupported settings for native core")
        n = P.shape[0]
        m = A.shape[0]
        if (
            P.shape != (n, n)
            or A.shape[1] != n
            or np.shape(q) != (n,)
            or np.shape(b) != (m,)
            or sum(c.dim for c in cones) != m
        ):
            raise ValueError("Invalid QP dimensions")
        if P.format != "csc" or A.format != "csc":
            raise ValueError("CSC inputs required")
        P.check_format(full_check=True)
        A.check_format(full_check=True)
        self.lib = self.load_library()
        self.n = n
        arr = [
            np.ascontiguousarray(x, dtype=d)
            for x, d in [
                (P.indptr, np.uintp),
                (P.indices, np.uintp),
                (P.data, np.float64),
                (q, np.float64),
                (A.indptr, np.uintp),
                (A.indices, np.uintp),
                (A.data, np.float64),
                (b, np.float64),
            ]
        ]
        types = np.array(
            [
                {"NonnegativeConeT": 0, "SecondOrderConeT": 1}[type(c).__name__]
                for c in cones
            ],
            dtype=np.int32,
        )
        dims = np.array([c.dim for c in cones], dtype=np.uintp)
        self.ptr = self.lib.hpx_new(
            n,
            m,
            *[x.ctypes.data for x in arr],
            len(cones),
            types.ctypes.data,
            dims.ctypes.data,
        )
        if not self.ptr:
            raise RuntimeError("Clarabel core constructor failed")

    def solve(self):
        if not self.ptr:
            raise RuntimeError("Solver already closed")
        x = np.empty(self.n)
        iterations = ct.c_uint32()
        status = self.lib.hpx_solve(self.ptr, x.ctypes.data, ct.byref(iterations))
        return SimpleNamespace(
            x=x,
            status={0: "Solved", 1: "AlmostSolved"}.get(status, "CoreFailed"),
            iterations=iterations.value,
        )

    def close(self):
        if self.ptr:
            self.lib.hpx_free(self.ptr)
            self.ptr = None

    def __del__(self):
        if getattr(self, "ptr", None):
            self.close()


def get_solver(P, q, A, b, cones, settings):
    if (
        P.shape[0] > 35
        or str(settings) != _DEFAULT_SIGNATURE
        or any(
            type(c).__name__ not in ("NonnegativeConeT", "SecondOrderConeT")
            for c in cones
        )
    ):
        return clarabel.DefaultSolver(P, q, A, b, cones, settings)
    return CoreSolver(P, q, A, b, cones, settings)


def install(common):
    if getattr(common.solve_clarabel_qp_step, "engineering_core", False):
        return
    tree = ast.parse(textwrap.dedent(inspect.getsource(common.solve_clarabel_qp_step)))
    matches = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "clarabel.DefaultSolver"
    ]
    assert len(matches) == 1
    matches[0].func = ast.Name(id="_engineering_solver_core_get", ctx=ast.Load())
    source = ast.unparse(ast.fix_missing_locations(tree))
    filename = "<engineering-core>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    common.__dict__["_engineering_solver_core_get"] = get_solver
    exec(compile(source, filename, "exec"), common.__dict__)
    common.solve_clarabel_qp_step.engineering_conic = True
    common.solve_clarabel_qp_step.engineering_core = True
