"""Reconstruct net station balances from the saved directed edge flows."""
import numpy as np


def balances(routes):
    u, v, q = routes.origin_id, routes.destination_id, routes.bikes
    n = int(max(u.max(), v.max())) + 1
    return np.bincount(u, q, minlength=n) - np.bincount(v, q, minlength=n)
