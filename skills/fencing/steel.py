"""An alarm for the one glitch a fast blade could cause: jumping through the other blade.

A blade is a chain of five points from the guard to the tip. Two pieces have passed
through each other if the signed gap between them changes its sign from one moment to
the next while the nearest points lie inside both pieces. Slipping off at the end of a
blade is not a pass, because then the nearest points leave the piece.
"""

import numpy as np


def signed_gaps(a, b):
    """a and b hold chains shaped (..., 5, 3). Returns the gap and both positions per pair of pieces."""
    p, q = a[..., :-1, None, :], b[..., None, :-1, :]
    u, v = np.diff(a, axis=-2)[..., :, None, :], np.diff(b, axis=-2)[..., None, :, :]
    w = p - q
    uu, vv, uv = (u * u).sum(-1), (v * v).sum(-1), (u * v).sum(-1)
    uw, vw = (u * w).sum(-1), (v * w).sum(-1)
    det = np.maximum(uu * vv - uv**2, 1e-12)
    s, t = (uv * vw - vv * uw) / det, (uu * vw - uv * uw) / det
    normal = np.cross(np.broadcast_to(u, np.broadcast_shapes(u.shape, v.shape)), v)
    size = np.linalg.norm(normal, axis=-1)
    gap = (w * normal).sum(-1) / np.maximum(size, 1e-12)
    crossing = size > 0.05 * np.sqrt(uu * vv)  # nearly parallel pieces have no clear side
    return gap, s, t, crossing


def passed_through(before, after, edge=0.0):
    """before and after are pairs of chains. True where any two pieces jumped through each other."""
    gap0, s0, t0, ok0 = signed_gaps(*before)
    gap1, s1, t1, ok1 = signed_gaps(*after)
    inside = ok0 & ok1
    for value in (s0, t0, s1, t1):
        inside &= (value > edge) & (value < 1.0 - edge)
    return (inside & (gap0 * gap1 < 0.0)).any(axis=(-1, -2))
