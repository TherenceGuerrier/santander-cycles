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


def solve_limited(target, lower, upper, origin, destination, distance, miss_cost=1000.0):
    """Get as close to target as station limits allow, then minimise distance.

    lower and upper bound the net bikes leaving each station. Every bike of
    target left unserved costs miss_cost km, so by default distance only
    decides between plans that are equally close to the target.
    Returns (edge flow, net bikes leaving each station).
    """
    target, lower, upper = (np.asarray(x, dtype=float) for x in (target, lower, upper))
    c = np.asarray(distance, dtype=float)
    for x in (target, lower, upper):
        if not np.isfinite(x).all() or (x != np.rint(x)).any():
            raise ValueError("Need whole-bike quantities")
    if target.sum() != 0 or (lower > 0).any() or (upper < 0).any():
        raise ValueError("Need a balanced target and limits that allow doing nothing")
    if not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("Invalid distances")
    n, m = len(target), len(c)
    allowed = np.clip(target, lower, upper)
    # Net outflow = allowed + extra - missed. Clipping alone may not sum to zero.
    edges, nodes = np.arange(m), np.arange(n)
    matrix = coo_matrix(
        (np.concatenate([np.ones(m), -np.ones(m), -np.ones(n), np.ones(n)]),
         (np.concatenate([origin, destination, nodes, nodes]),
          np.concatenate([edges, edges, m + nodes, m + n + nodes]))),
        shape=(n, m + 2 * n),
    ).tocsr()
    cost = np.concatenate([c, np.full(2 * n, miss_cost / 2)])
    high = np.concatenate([np.full(m, np.inf), upper - allowed, allowed - lower])
    result = linprog(cost, A_eq=matrix, b_eq=allowed,
                     bounds=np.column_stack([np.zeros(m + 2 * n), high]), method="highs-ds")
    if not result.success:
        raise ValueError(result.message)
    x = np.rint(result.x).astype(int)
    if not np.array_equal(matrix @ x, allowed) or not np.isclose(cost @ x, result.fun):
        raise ArithmeticError("Rounded flow failed verification")
    flow = x[:m]
    net = np.bincount(origin, flow, minlength=n) - np.bincount(destination, flow, minlength=n)
    net = np.rint(net).astype(int)
    if (net < lower).any() or (net > upper).any():
        raise ArithmeticError("Plan breaks a station limit")
    return flow, net
