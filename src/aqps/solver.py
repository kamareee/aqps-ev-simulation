"""The single place where a CVXPY problem is handed to a solver."""

import warnings

import cvxpy as cp

OK = ("optimal", "optimal_inaccurate")


def solve_problem(problem: cp.Problem, solver: str, **options) -> str:
    """Solve in place and return the status; a solver crash becomes a status, not an exception."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            problem.solve(solver=solver, verbose=False, **options)
        except cp.SolverError as exc:
            return f"solver_error:{exc.__class__.__name__}"
    return problem.status
