"""Minimum-cost flow. Positive balances are bikes available for dispatch."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def solve(balance, origin, destination, distance):
    b = np.asarray(balance, dtype=float)
    c = np.asarray(distance, dtype=float)
    if not np.isfinite(b).all() or b.sum() != 0 or (b != np.rint(b)).any():
        raise ValueError("Need balanced whole-bike quantities")
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Invalid distances")
    edges = np.arange(len(c))
    matrix = coo_matrix(
        (np.repeat([1., -1.], len(c)), (np.r_[origin, destination], np.tile(edges, 2))),
        shape=(len(b), len(c)),
    ).tocsr()
    result = linprog(c, A_eq=matrix, b_eq=b, bounds=(0, None), method="highs-ds")
    if not result.success:
        raise ValueError(result.message)
    flow = np.rint(result.x).astype(int)
    if not np.array_equal(matrix @ flow, b) or not np.isclose(c @ flow, result.fun):
        raise ArithmeticError("Rounded flow failed verification")
    return flow
