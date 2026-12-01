import unittest, sys
from pathlib import Path
import numpy as np
from scipy import sparse
import clarabel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from umr_acceleration.solver_core import CoreSolver, get_solver
except ImportError:
    CoreSolver = None



@unittest.skipUnless(
    (
        Path(__file__).resolve().parents[1]
        / "scripts/umr_acceleration/clarabel_core/build.json"
    ).exists(),
    "Build the optional native backend first",
)
class CoreTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            CoreSolver, "Verified same-version core adapter is not implemented"
        )

    def test_native_solution_exact_for_real_qp_forms(self):
        rng = np.random.default_rng(982)
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        for n in [2, 7, 28, 31, 35]:
            for scale in [1e-3, 1.0, 1e3]:
                J = rng.normal(size=(n * 3, n))
                P = sparse.csc_matrix(np.triu(J.T @ J) * scale)
                q = rng.normal(size=n) * scale
                A = sparse.vstack(
                    [
                        sparse.eye(n),
                        -sparse.eye(n),
                        sparse.csc_matrix((1, n)),
                        sparse.eye(n),
                    ],
                    format="csc",
                )
                b = np.r_[np.ones(2 * n), 0.4, np.zeros(n)]
                cones = [
                    clarabel.NonnegativeConeT(2 * n),
                    clarabel.SecondOrderConeT(n + 1),
                ]
                expected = clarabel.DefaultSolver(P, q, A, b, cones, settings).solve()
                solver = get_solver(P, q, A, b, cones, settings)
                actual = solver.solve()
                solver.close()
                self.assertEqual(str(actual.status), str(expected.status))
                np.testing.assert_array_equal(actual.x, expected.x)

    def test_piplus_sized_soft_constraints_match_native(self):
        from types import SimpleNamespace
        import smpl_surface_retarget_common as common
        from umr_acceleration import conic, solver_core

        ns = SimpleNamespace(**common.__dict__)
        conic.install(ns)
        solver_core.install(ns)
        rng = np.random.default_rng(23)
        n = 28
        J, r = rng.normal(size=(80, n)), rng.normal(size=80)
        kw = dict(
            ineq_A=rng.normal(size=(3, n)),
            ineq_b=np.full(3, 0.1),
            ineq_soft_cost=100.0,
            l2_step_limits=[(np.arange(n), 0.4, "all")],
        )
        args = (J, r, 0.01, np.full(n, -1.0), np.ones(n))
        np.testing.assert_array_equal(
            common.solve_clarabel_qp_step(*args, **kw),
            ns.solve_clarabel_qp_step(*args, **kw),
        )

    def test_changed_settings_fallback(self):
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 20
        args = (
            sparse.eye(2, format="csc"),
            np.ones(2),
            sparse.eye(2, format="csc"),
            np.ones(2),
            [clarabel.NonnegativeConeT(2)],
            settings,
        )
        solver = get_solver(*args)
        self.assertIsInstance(solver, clarabel.DefaultSolver)

    def test_larger_problem_uses_installed_solver(self):
        n = 36
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solver = get_solver(
            sparse.eye(n, format="csc"),
            np.ones(n),
            sparse.eye(n, format="csc"),
            np.ones(n),
            [clarabel.NonnegativeConeT(n)],
            settings,
        )
        self.assertIsInstance(solver, clarabel.DefaultSolver)

    def test_bad_dimensions_rejected_and_closed_handle_guarded(self):
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        P = sparse.eye(2, format="csc")
        A = P.copy()
        b = np.ones(2)
        cones = [clarabel.NonnegativeConeT(2)]
        with self.assertRaises(ValueError):
            CoreSolver(P, np.ones(3), A, b, cones, settings)
        s = CoreSolver(P, np.ones(2), A, b, cones, settings)
        s.close()
        s.close()
        with self.assertRaises(RuntimeError):
            s.solve()


if __name__ == "__main__":
    unittest.main()
