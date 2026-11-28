"""Dense PNGF algebra for supplied linear systems; does not build Maxwell models."""
import numpy as np


def precompute(A, B, excitations, observations):
    """For A e + B j = b: return Green matrix, incident fields and outputs.

    Observations map full state e to output; complex transpose is *not* added.
    Each excitation is a column. Matrices may represent any linear system.
    """
    A, B, b, O = map(lambda a: np.asarray(a, dtype=complex), (A, B, excitations, observations))
    if b.ndim == 1: b = b[:, None]
    if A.ndim != 2 or A.shape[0] != A.shape[1] or B.ndim != 2 or B.shape[0] != A.shape[0] or b.shape[0] != A.shape[0] or O.ndim != 2 or O.shape[1] != A.shape[0]:
        raise ValueError('Incompatible matrix dimensions')
    X = np.linalg.solve(A, np.column_stack((B, b)))
    n = B.shape[1]; transfer, incident = X[:, :n], X[:, n:]
    return B.T @ transfer, B.T @ incident, O @ transfer, O @ incident


def system_matrix(G, mask):
    mask = np.asarray(mask)
    if mask.ndim != 1 or G.shape != (mask.size, mask.size) or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Expected binary mask matching G')
    return np.eye(mask.size, dtype=complex) + mask[:, None] * (G - np.eye(mask.size))


def evaluate(G, incident, output_green, output_incident, mask):
    mask = np.asarray(mask)
    C = system_matrix(G, mask)
    j = np.linalg.solve(C, mask[:, None] * incident)
    return j, output_incident - output_green @ j


def update_inverse(G, mask_before, mask_after, inverse):
    """Woodbury update for changed rows; raises if update system is singular."""
    old, new = np.asarray(mask_before), np.asarray(mask_after)
    C_old, C_new = system_matrix(G, old), system_matrix(G, new)
    indices = np.flatnonzero(old != new)
    if not indices.size: return np.array(inverse, copy=True)
    U = np.eye(len(old), dtype=complex)[:, indices]
    V = (C_new - C_old)[indices, :]
    left = inverse @ U
    return inverse - left @ np.linalg.solve(np.eye(len(indices)) + V @ left, V @ inverse)
