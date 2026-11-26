"""Transverse event response used by production sensitivity trajectories."""
import numpy as np


def event_sensitivity(psi_y, psi_parameter, F, S, psi_t=0.0, transversality_rtol=1e-10):
    """Return dt_event/dlambda; S is fixed-time sensitivity, shape (n,p).

    Partial psi_parameter is at fixed state AND fixed time. A tangential event
    is rejected instead of manufacturing a finite derivative.
    """
    psi_y, F = np.asarray(psi_y), np.asarray(F)
    denominator = psi_t + psi_y @ F
    scale = abs(psi_t) + np.linalg.norm(psi_y) * np.linalg.norm(F)
    if not np.isfinite(denominator) or scale == 0 or abs(denominator) <= transversality_rtol * scale:
        raise ValueError("Event is not sufficiently transverse")
    return -(psi_y @ np.asarray(S) + np.asarray(psi_parameter)) / denominator

