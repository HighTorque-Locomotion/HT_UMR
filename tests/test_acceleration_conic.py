import ast, inspect, textwrap, unittest, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import smpl_surface_retarget_common as common
from umr_acceleration import conic as conic_fast


def native_assembly():
    tree = ast.parse(textwrap.dedent(inspect.getsource(common.solve_clarabel_qp_step)))
    f = tree.body[0]
    i = next(
        i
        for i, n in enumerate(f.body)
        if isinstance(n, ast.Assign) and ast.unparse(n).startswith("settings =")
    )
    f.body = f.body[:i] + ast.parse("return P_sparse,A_sparse,b,cones").body
    ns = dict(common.__dict__)
    exec(compile(ast.fix_missing_locations(tree), "<native-assembly>", "exec"), ns)
    return ns[f.name]


class ConicTests(unittest.TestCase):
    def test_exact_sparse_arrays(self):
        native = native_assembly()
        rng = np.random.default_rng(17)
        for count in [0, 1, 7, 128]:
            for groups in [[], [(np.array([0, 2, 2, 4, -1, 5]), 0.4, "g")]]:
                J = rng.normal(size=(20, 5))
                r = rng.normal(size=20)
                lo = np.array([-np.inf, -1, -2, -np.inf, -3.0])
                hi = np.array([np.inf, 1, 2, np.inf, 3.0])
                ineq = rng.normal(size=(count, 5))
                ineq[rng.random(ineq.shape) < 0.5] = 0
                b = rng.normal(size=count)
                expected = native(
                    J, r, 0.0, lo, hi, ineq_A=ineq, ineq_b=b, l2_step_limits=groups
                )
                actual = conic_fast.assemble_no_slack(J.T @ J, lo, hi, ineq, b, groups)
                for x, y in zip(actual[:2], expected[:2]):
                    np.testing.assert_array_equal(x.indptr, y.indptr)
                    np.testing.assert_array_equal(x.indices, y.indices)
                    np.testing.assert_array_equal(x.data, y.data)
                np.testing.assert_array_equal(actual[2], expected[2])
                self.assertEqual(
                    [str(c) for c in actual[3]], [str(c) for c in expected[3]]
                )

    def test_empty_problem_constraints(self):
        out = conic_fast.assemble_no_slack(
            np.zeros((3, 3)),
            np.full(3, -np.inf),
            np.full(3, np.inf),
            np.zeros((0, 3)),
            np.zeros(0),
            [],
        )
        self.assertEqual(out[0].nnz, 0)
        self.assertEqual(out[1].shape, (0, 3))
        self.assertEqual(len(out[3]), 0)


if __name__ == "__main__":
    unittest.main()


class SolverParityTests(unittest.TestCase):
    def test_installed_solver_matches_native_with_and_without_slacks(self):
        import types

        ns = types.SimpleNamespace(**common.__dict__)
        conic_fast.install(ns)
        rng = np.random.default_rng(21)
        for soft in [0.0, 100.0]:
            J = rng.normal(size=(30, 5))
            r = rng.normal(size=30)
            kw = dict(
                ineq_A=rng.normal(size=(7, 5)),
                ineq_b=np.ones(7) * 0.1,
                ineq_soft_cost=soft,
                l2_step_limits=[(np.arange(5), 0.4, "all")],
            )
            a = common.solve_clarabel_qp_step(
                J, r, 0.01, np.full(5, -1.0), np.ones(5), **kw
            )
            b = ns.solve_clarabel_qp_step(
                J, r, 0.01, np.full(5, -1.0), np.ones(5), **kw
            )
            np.testing.assert_array_equal(a, b)
