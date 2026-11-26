"""Five-coordinate eccentric metrics and aligned template-bank caches.

Coordinates are (ln M, ln q, spin1z, spin2z, eccentricity), with q >= 1.
Mismatch is delta.T @ g @ delta, including the factor of 1/2.
"""
import json
import logging

import numpy as np

PARAMETERS = ("ln_M", "ln_q", "spin1z", "spin2z", "eccentricity")
CACHE_GROUP = "gwsamplegen_metrics"
CACHE_SCHEMA = 2
MISMATCH_CONVENTION = "delta.T @ g(template) @ delta; factor 1/2 included"
LOG = logging.getLogger(__name__)
_CACHE_ATTRIBUTES = dict(
    schema_version=CACHE_SCHEMA, mismatch_convention=MISMATCH_CONVENTION,
    physical_mass_units="Msun", mass_frame="detector",
    projection="amplitude, global phase, time",
)


def metric_coordinates(parameters):
    """Convert physical points (..., 5) to metric coordinates; masses in Msun.

    Order component masses and their associated spins together. Mass cuts and
    waveform-region selection belong to the caller, so this also works for
    future low-mass providers.
    """
    points = np.asarray(parameters, dtype=float)
    if points.ndim == 0 or points.shape[-1] != 5:
        raise ValueError("Expected mass1, mass2, spin1z, spin2z, eccentricity")
    if not np.all(np.isfinite(points)) or np.any(points[..., :2] <= 0):
        raise ValueError("Parameters must be finite and masses must be positive")

    mass1, mass2, spin1, spin2, eccentricity = np.moveaxis(points, -1, 0)
    swap = mass2 > mass1
    return np.stack([
        np.log(mass1 + mass2),
        np.abs(np.log(mass1 / mass2)),
        np.where(swap, spin2, spin1),
        np.where(swap, spin1, spin2),
        eccentricity,
    ], axis=-1)


def bank_coordinates(templates):
    """Read GWSamplegen bank rows: Mc, m1, m2, s1z, s2z, f_lower, e.

    Keep the row order so distances refer to the existing template IDs.
    """
    templates = np.asarray(templates, dtype=float)
    if templates.ndim != 2 or templates.shape[1] != 7:
        raise ValueError("Expected a seven-column eccentric GWSamplegen bank")
    return metric_coordinates(templates[:, [1, 2, 3, 4, 6]])


def coordinates_match(stored, templates):
    """Check stored coordinates against the bank rows, allowing roundoff.

    np.log differs by a few ULP between CPU types (AVX-512 Turin vs Milan
    nodes), so exact equality would reject correctly paired rows.
    """
    stored = np.asarray(stored, dtype=float)
    computed = bank_coordinates(templates)
    return stored.shape == computed.shape and np.allclose(stored, computed, rtol=1e-12, atol=1e-12)


def get_point_distance(bank_coords, point, metric):
    """Evaluate the template-centered quadratic mismatch, clipping roundoff."""
    delta = np.asarray(bank_coords, dtype=float) - metric_coordinates(point)
    distances = np.einsum("...i,...ij,...j->...", delta, np.asarray(metric, dtype=float), delta)
    return np.maximum(distances, 0)


def metric_from_tangents(h, dh, psd, delta_f, f_lower=20.0, f_upper=1024.0):
    """Build a metric from a Fourier waveform and its five coordinate tangents.

    Arrays start at zero Hz. Only bins in [f_lower, f_upper) are used. The PSD
    is fixed; normalization, phase and time directions are projected out.
    This algebra also accepts future analytic waveform tangents.
    """
    h = np.asarray(h, dtype=complex)
    dh = np.asarray(dh, dtype=complex)
    noise = np.asarray(psd, dtype=float)
    low = int(np.ceil(f_lower / delta_f))
    high = int(np.ceil(f_upper / delta_f))

    h, dh, noise = h[low:high], dh[:, low:high], noise[low:high]
    if not np.isfinite(h).all() or not np.isfinite(dh).all():
        raise ValueError("Waveform and tangents must be finite in the analysis band")

    weight = np.sqrt(4 * delta_f / noise)
    norm = np.linalg.norm(h * weight)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Waveform has zero or nonfinite norm")
    waveform = h * weight / norm
    derivatives = dh * weight / norm
    derivatives -= np.real(derivatives @ waveform.conj())[:, None] * waveform

    frequencies = np.arange(low, high) * delta_f
    mean = np.sum(np.abs(waveform)**2 * frequencies)
    spread = np.sqrt(np.sum(np.abs(waveform)**2 * (frequencies - mean)**2))
    nuisance = [1j * waveform]
    if spread > 1e-12 * max(float(frequencies[-1]), 1.0):
        nuisance.append(-1j * (frequencies - mean) * waveform / spread)

    # Work in a real inner-product space, then remove phase and time by SVD.
    nuisance = np.asarray(nuisance)
    nuisance = np.concatenate([nuisance.real, nuisance.imag], axis=1)
    derivatives = np.concatenate([derivatives.real, derivatives.imag], axis=1)
    _, values, basis = np.linalg.svd(nuisance, full_matrices=False)
    rank = int(np.sum(values > 1e-12 * values[0]))
    basis = basis[:rank]
    derivatives -= (derivatives @ basis.T) @ basis
    metric = 0.5 * derivatives @ derivatives.T
    return metric, dict(norm=float(norm), nuisance_rank=rank, kmin=low, kmax=high,
                        eigenvalues=np.linalg.eigvalsh(metric).tolist())


def build_metric(point, psd, approximant="SEOBNRv5EHM", *, f_lower=20.0,
                 f_upper=1024.0, delta_f=None, f_final=2048.0,
                 rtol=1e-11, atol=1e-13, source_root=None, analysis_lower=None):
    """Solve forward sensitivities once, project, and validate the new matrix."""
    if approximant != "SEOBNRv5EHM":
        raise NotImplementedError(f"No metric builder for {approximant}")
    point = np.asarray(point, dtype=float)
    theta = metric_coordinates(point)
    noise = np.asarray(psd, dtype=float)
    if delta_f is None:
        delta_f = getattr(psd, "delta_f", None)
        if delta_f is None:
            raise ValueError("Supply delta_f or a PSD FrequencySeries")
    lower = f_lower if analysis_lower is None else analysis_lower
    from ._metric.forward_sensitivity import frequency_domain_tangents

    h, dh, _ = frequency_domain_tangents(
        theta, source_root=source_root,
        physical_masses=tuple(sorted(point[:2], reverse=True)),
        delta_f=delta_f, f_lower=f_lower, f_upper=f_upper, f_final=f_final,
        rtol=rtol, atol=atol, rel_anomaly=0.0, conditioning=1,
        inclination=0.0, phi_ref=0.0, distance=100.0, f_ref=f_lower,
    )
    matrix, info = metric_from_tangents(h, dh, noise, delta_f, lower, f_upper)
    validate_matrix(matrix)
    info.update(analysis_lower=float(lower), derivative_method="sensitivity", production_ready=False)
    return matrix, info


def validate_matrix(matrix):
    """Reject nonfinite, nonsymmetric or indefinite five-coordinate metrics."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (5, 5) or not np.isfinite(matrix).all():
        raise ValueError('Expected a finite metric (5, 5)')
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError('Metric is not symmetric')
    eigenvalues = np.linalg.eigvalsh(matrix)
    if eigenvalues[0] < -1e-10 * max(1., float(np.max(abs(eigenvalues)))):
        raise ValueError('Metric is not positive semidefinite')
    return eigenvalues


def waveform_settings_match(recorded, active):
    """Compare the fixed conventions and analysis band.

    Frequency grid and sample rate may differ: the metric only ranks candidates,
    and the actual matches use the runtime settings and PSD.
    """
    fixed = dict(
        approximant="SEOBNRv5EHM", f_lower=20.0, f_ref=20.0,
        eccentricity_ref=20.0, spin1x=0.0, spin1y=0.0, spin2x=0.0,
        spin2y=0.0, rel_anomaly=0.0, inclination=0.0, coa_phase=0.0,
        polarization="plus", mode_selection="default", conditioning=1, distance=100.0,
    )
    for name, value in fixed.items():
        if recorded.get(name, value) != value or active.get(name, value) != value:
            return False
    for name in ("f_upper", "rtol", "atol"):
        if recorded[name] != active[name]:
            return False
    return recorded.get("analysis_lower", recorded["f_lower"]) == active.get("analysis_lower", active["f_lower"])


def create_metric_group(handle, templates, template_ids, waveform=None, psd=None):
    """Write aligned metric rows; unavailable matrices remain NaN."""
    import h5py

    group = handle.create_group(CACHE_GROUP)
    count = len(templates)
    group.attrs.update(_CACHE_ATTRIBUTES, parameters=json.dumps(PARAMETERS))
    if waveform is not None:
        group.attrs["waveform"] = json.dumps(waveform)
    group.create_dataset("coordinates", data=bank_coordinates(templates))
    group.create_dataset("template_ids", data=np.asarray(template_ids, dtype=np.int64))
    group.create_dataset("matrices", shape=(count, 5, 5), dtype="f8", fillvalue=np.nan)
    group.create_dataset("valid", data=np.zeros(count, bool))
    group.create_dataset("completed", data=np.zeros(count, bool))
    text = h5py.string_dtype("utf-8")
    group.create_dataset("status", data=["pending"] * count, dtype=text)
    group.create_dataset("errors", data=[""] * count, dtype=text)
    group.create_dataset("seconds", data=np.zeros(count))
    if psd is not None:
        group.create_dataset("psd", data=np.asarray(psd, float))
        group.attrs["delta_f"] = waveform["delta_f"]
    return group


class MetricCache:
    """Arrays paired under the current bank permutation and subset."""

    def __init__(self, matrices, coordinates, valid, status, template_ids, waveform, noise=None):
        self.matrices = matrices
        self.coordinates = coordinates
        self.valid = valid
        self.status = status
        self.template_ids = template_ids
        self.waveform = waveform
        self.noise = noise

    def subset(self, indices):
        return MetricCache(
            self.matrices[indices], self.coordinates[indices], self.valid[indices],
            self.status[indices], self.template_ids[indices], self.waveform, self.noise,
        )

    def distances(self, point):
        if not self.valid.all():
            raise ValueError("Partially valid cache: use legacy selection for this query")
        return get_point_distance(self.coordinates, point, self.matrices)


def _cache_mismatch(cache, templates, settings=None, psd=None):
    """Shared checks for loading a bank and activating it after PSD loading.

    The runtime PSD is not compared with the cached one (psd is kept for the
    call signature): ranking uses the cached metric, matches use the runtime PSD.
    """
    recorded = cache.waveform
    if not waveform_settings_match(recorded, recorded if settings is None else settings):
        return "unsupported or different waveform/analysis settings"
    if not coordinates_match(cache.coordinates, templates):
        return "metric coordinates do not match template row order"
    return None


def load_metric_cache(handle, templates, indices=None, expected=None, psd=None):
    """Load aligned metric arrays, preserving the existing fallback interface."""
    if CACHE_GROUP not in handle:
        return None, "bank has no cached metrics"
    try:
        group = handle[CACHE_GROUP]
        if (any(group.attrs[name] != value for name, value in _CACHE_ATTRIBUTES.items())
                or json.loads(group.attrs["parameters"]) != list(PARAMETERS)):
            return None, "incompatible metric metadata"
        settings = (json.loads(group.attrs["waveform"]) if "waveform" in group.attrs
                    else json.loads(group.attrs["provenance"])["waveform"])
        if "approximant" in handle and not np.all(handle["approximant"].asstr()[:] == "SEOBNRv5EHM"):
            return None, "unsupported bank approximants"
        if not (settings["delta_f"] > 0
                and settings["f_lower"] <= settings.get("analysis_lower", settings["f_lower"])
                < settings["f_upper"] <= settings["f_final"]):
            return None, "invalid cached frequency settings"
        noise = group["psd"][:]
        low = int(np.ceil(settings.get("analysis_lower", settings["f_lower"]) / settings["delta_f"]))
        high = int(np.ceil(settings["f_upper"] / settings["delta_f"]))
        if (noise.ndim != 1 or len(noise) < high
                or not np.isfinite(noise[low:high]).all() or np.any(noise[low:high] <= 0)):
            return None, "cached PSD does not cover the analysis band"
        count = len(handle["mass1"])
        if (group["matrices"].shape != (count, 5, 5) or group["coordinates"].shape != (count, 5)
                or any(group[name].shape != (count,) for name in ("valid", "completed", "status", "template_ids"))):
            return None, "metric array shapes/counts differ from bank"
        cache = MetricCache(
            group["matrices"][:], group["coordinates"][:], group["valid"][:] & group["completed"][:],
            group["status"].asstr()[:], group["template_ids"][:], settings, noise,
        )
        if indices is not None:
            cache = cache.subset(indices)
        if templates.shape != (len(cache.valid), 7):
            return None, "metrics require the seven-column eccentric bank layout"
        if not np.all(templates[:, 5] == settings["f_lower"]):
            return None, "template waveform start frequencies differ"
        reason = _cache_mismatch(cache, templates, expected, psd)
        if reason:
            return None, reason
        available = np.count_nonzero(cache.valid)
        if not cache.valid.all():
            return cache, f"{available}/{len(cache.valid)} metrics available; legacy fallback for whole queries"
        return cache, f"{available} cached template metrics available (experimental)"
    except (KeyError, ValueError, TypeError, OSError, IndexError) as error:
        return None, f"invalid metric cache: {error}"


def activate_metric_cache(cache, templates, settings, psd, td_approximants, fd_approximants, enabled=True):
    """Check runtime inputs once after PSD loading; keep legacy fallback."""
    td_names = set(td_approximants.values()) if isinstance(td_approximants, dict) else {td_approximants}
    fd_names = set(fd_approximants.values()) if isinstance(fd_approximants, dict) else {fd_approximants}
    if not enabled:
        reason = "disabled by configuration"
    elif cache is None:
        reason = "no compatible stored metrics"
    elif td_names != {"SEOBNRv5EHM"} or fd_names != {"SEOBNRv5EHM"}:
        reason = "mixed or unsupported approximants"
    elif cache.noise is None or psd is None:
        reason = "active PSD is unavailable"
    else:
        reason = _cache_mismatch(cache, templates, settings, psd)
        if reason is None and not cache.valid.all():
            reason = f"partially valid cache ({np.count_nonzero(cache.valid)}/{len(cache.valid)}); whole-query legacy fallback"
    if reason:
        LOG.warning("Cached metric selection: legacy fallback: %s", reason)
        return None
    LOG.warning("Cached metric selection: %d experimental template metrics loaded", len(cache.valid))
    return cache
