"""Stochastic eccentric placement and accepted-template metrics.

Each task owns one tau0 shard, for placement or for its metrics; a shard's
metrics start as soon as its placement finishes. Run stages sequentially locally
or with scheduler dependencies; do not overlap controllers for an output directory.
With existing_bank set, that bank's rows become finished shards: no placement,
only metrics and finalize.
"""
from pathlib import Path
import argparse
import json
import logging
import os
import shlex
import signal
import shutil
import subprocess
import sys
import time
import traceback

import h5py
import numpy as np

from .metric_utils import CACHE_GROUP, build_metric, coordinates_match, create_metric_group

LOG = logging.getLogger(__name__)
FIELDS = ("mass1", "mass2", "spin1z", "spin2z", "eccentricity")
STAGES = ("place", "metric", "finalize")
METRIC_FIELDS = ("matrices", "valid", "completed", "status", "errors", "seconds")
# SEOBNRv5EHM conventions and ODE tolerances shared by placement and metrics.
WAVEFORM_DEFAULTS = dict(
    approximant="SEOBNRv5EHM", f_lower=20.0, analysis_lower=20.0,
    f_ref=20.0, eccentricity_ref=20.0, f_upper=1024.0, f_final=2048.0,
    delta_f=1/128, sample_rate=4096.0, spin1x=0.0, spin1y=0.0,
    spin2x=0.0, spin2y=0.0, rel_anomaly=0.0, inclination=0.0,
    coa_phase=0.0, polarization="plus", mode_selection="default",
    conditioning=1, distance=100.0, rtol=1e-11, atol=1e-13,
)


def waveform_settings(config):
    """Use one lower frequency for evolution, eccentricity and matching."""
    lower = config["f_lower_hz"]
    return dict(WAVEFORM_DEFAULTS, f_lower=lower, f_ref=lower, eccentricity_ref=lower, analysis_lower=lower, f_upper=config["analysis_upper_hz"], delta_f=config["delta_f_hz"], sample_rate=config["sample_rate_hz"], f_final=config["sample_rate_hz"] / 2)


def mass_vertices(config):
    """Vertices of m1/m2 bounds, m2<=m1, and total-mass cuts, in Msun."""
    first, second, total = (config['mass1_msun'], config['mass2_msun'], config['total_mass_msun'])
    lines = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [-1, 1], [1, 1], [-1, -1]], float)
    bounds = np.array([first[1], -first[0], second[1], -second[0], 0, total[1], -total[0]])
    vertices = []
    for i in range(len(lines)):
        for j in range(i):
            matrix = lines[[i, j]]
            if abs(np.linalg.det(matrix)) < 1e-12:
                continue
            point = np.linalg.solve(matrix, bounds[[i, j]])
            if np.all(lines @ point <= bounds + 1e-10):
                vertices.append(point)
    if not vertices:
        raise ValueError('Mass constraints have no feasible domain')
    vertices = np.unique(np.round(vertices, 12), axis=0)
    if len(vertices) < 3:
        raise ValueError('Mass domain must have nonzero area')
    return vertices


def tau0_partitions(config):
    """Find feasible extrema and overlapping intervals with reproducible seeds."""
    from pycbc.conversions import tau0_from_mass1_mass2

    candidates = mass_vertices(config).tolist()
    for total in config["total_mass_msun"]:
        mass = total / 2
        if (config["mass1_msun"][0] <= mass <= config["mass1_msun"][1]
                and config["mass2_msun"][0] <= mass <= config["mass2_msun"][1]):
            candidates.append([mass, mass])
    candidates = np.asarray(candidates)
    values = np.asarray(tau0_from_mass1_mass2(candidates[:, 0], candidates[:, 1], config["f_lower_hz"]))
    low, high = float(values.min()), float(values.max())
    count = config["tau0_shards"]
    edges = np.linspace(low, high, count + 1)
    seeds = np.random.SeedSequence(config["seed"]).spawn(count)
    shards = []
    for index in range(count):
        width = edges[index+1] - edges[index]
        left = max(low, edges[index] - config["tau0_overlap_fraction"] * width)
        right = min(high, edges[index+1] + config["tau0_overlap_fraction"] * width)
        # The installed sampler uses strict inequalities, including at extrema.
        shards.append(dict(
            interval=[float(np.nextafter(left, -np.inf)), float(np.nextafter(right, np.inf))],
            seed=int(seeds[index].generate_state(1)[0]),
        ))
    return dict(extrema=[low, high], shards=shards)


def load_psd_spec(config, waveform):
    """Read two text columns, frequency in Hz and PSD in strain squared/Hz."""
    from pycbc.types import FrequencySeries

    frequencies, values = np.loadtxt(config["psd_file"], unpack=True)
    lower, upper, spacing = waveform["analysis_lower"], waveform["f_upper"], waveform["delta_f"]
    if not np.isfinite(frequencies).all() or np.any(frequencies < 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError("PSD frequencies must be finite and increasing")
    if frequencies[0] > lower or frequencies[-1] < upper:
        raise ValueError("PSD does not cover the analysis band")
    first = max(0, np.searchsorted(frequencies, lower) - 1)
    last = min(len(frequencies), np.searchsorted(frequencies, upper) + 1)
    frequencies, values = frequencies[first:last], values[first:last]
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("PSD must be positive and finite through the analysis band")
    grid = np.arange(round(waveform["sample_rate"] / 2 / spacing) + 1) * spacing
    band = (grid >= lower) & (grid < upper)
    noise = np.ones(len(grid))
    noise[band] = np.interp(grid[band], frequencies, values)
    metadata = dict(interpretation="PSD", frequency_units="Hz", output_units="strain^2/Hz", analysis_lower=lower, analysis_upper=upper, delta_f=spacing)
    return FrequencySeries(noise, delta_f=spacing), metadata


def read_bank_rows(handle):
    """Read the explicit seven-column eccentric runtime layout."""
    from pycbc.conversions import mchirp_from_mass1_mass2

    return np.column_stack([
        mchirp_from_mass1_mass2(handle["mass1"][:], handle["mass2"][:]),
        *[handle[name][:] for name in ("mass1", "mass2", "spin1z", "spin2z", "f_lower", "eccentricity")],
    ])


def write_parameter_bank(path, params, attributes=None):
    """Atomically write PyCBC parameter datasets and small metadata."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(temporary, "w") as handle:
        for name, values in params.items():
            data = np.asarray(values)
            if data.dtype.kind == "U":
                data = data.astype("S")
            handle.create_dataset(name, data=data)
        handle.attrs.update(attributes or {})
    os.replace(temporary, path)


def production_waveform(point, settings):
    """Use the installed PyCBC plugin with explicit production settings.

    Tolerances must be forwarded around a pyseobnr 0.3.6 API omission. Guard
    LAL's resize before FFT: keep at least two complete signal lengths to
    avoid cropping and circular-correlation aliasing.
    This process-local context is safe in separate worker processes.
    """
    import importlib
    from unittest.mock import patch
    from pycbc.waveform import get_fd_waveform
    import lal
    from . import waveform_utils  # install the checkout's existing EHM retry policy
    gw = importlib.import_module('pyseobnr.generate_waveform')
    original, resize = gw.generate_modes_opt, lal.ResizeREAL8TimeSeries
    def modes(*args, **kwargs):
        if kwargs.get('approximant') == 'SEOBNRv5EHM':
            kwargs['settings'] = dict(kwargs.get('settings') or {}, rtol=settings['rtol'], atol=settings['atol'])
        return original(*args, **kwargs)
    def checked_resize(series, first, length):
        if 2*series.data.length > length:
            raise ValueError(f'Waveform buffer would crop or time-alias {series.data.length} samples in a {length}-sample FFT; decrease delta_f')
        return resize(series, first, length)
    point = np.asarray(point, float)
    if point[1] > point[0]:
        point = point[[1,0,3,2,4]]
    with patch.object(gw, 'generate_modes_opt', modes), patch.object(lal, 'ResizeREAL8TimeSeries', checked_resize):
        hp, _ = get_fd_waveform(approximant=settings['approximant'], mass1=float(point[0]), mass2=float(point[1]), spin1z=float(point[2]), spin2z=float(point[3]), eccentricity=float(point[4]), spin1x=0., spin1y=0., spin2x=0., spin2y=0., f_lower=settings['f_lower'], f_ref=settings['f_ref'], deltaT=1.0/settings['sample_rate'], delta_f=settings['delta_f'], f_final=settings['f_final'], rel_anomaly=settings['rel_anomaly'], inclination=settings['inclination'], coa_phase=settings['coa_phase'], conditioning=settings['conditioning'], distance=settings['distance'])
    if not np.isfinite(np.asarray(hp)).all() or not np.any(np.asarray(hp)):
        raise ValueError('Production waveform is empty or nonfinite')
    return hp


def resolve_config(path):
    """Read one flat JSON file and check the supported physical domain."""
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for name in ("output_dir", "psd_file", "metric_source_dir", "seed_bank", "existing_bank"):
        if config.get(name) is not None:
            target = Path(config[name]).expanduser()
            config[name] = str((target if target.is_absolute() else path.parent / target).resolve())
    if config.get("seed_bank") and config.get("existing_bank"):
        raise ValueError("Use seed_bank (placement) or existing_bank (metrics only), not both")
    for name, lower, upper in (
        ("mass1_msun", 10, 100), ("mass2_msun", 10, 100),
        ("total_mass_msun", 20, 200), ("spin1z", -0.99, 0.99),
        ("spin2z", -0.99, 0.99), ("eccentricity_at_20hz", 0, 0.5),
    ):
        values = np.asarray(config[name], float)
        if values.shape != (2,) or not np.isfinite(values).all() or not lower <= values[0] < values[1] <= upper:
            raise ValueError(f"Unsupported physical range: {name}")
    settings = waveform_settings(config)
    # The existing bank/backend convention defines eccentricity at 20 Hz.
    if settings["f_lower"] != 20:
        raise ValueError("This bank defines eccentricity at 20 Hz; f_lower_hz must be 20")
    if not 0 < settings["analysis_lower"] < settings["f_upper"] <= settings["f_final"] or settings["delta_f"] <= 0:
        raise ValueError("Require lower < upper <= Nyquist and positive delta_f")
    for name in ("tau0_shards", "metric_cpus"):
        if config[name] < 1:
            raise ValueError(f"Require positive {name}")
    if not 0 < config["minimal_match"] < 1 or not 0 < config["acceptance_fraction"] < 1:
        raise ValueError("Match and acceptance fraction must lie between zero and one")
    if not 0 <= config["tau0_overlap_fraction"] <= 1:
        raise ValueError("Tau0 overlap fraction must lie between zero and one")
    tau0_partitions(config)
    load_psd_spec(config, settings)
    config["engine_path"] = shutil.which("pycbc_brute_bank")
    if config["engine_path"] is None:
        raise FileNotFoundError("pycbc_brute_bank is not in the active environment")
    return config


def work_dir(config):
    return Path(config["output_dir"]) / "work"


def prior_ini(config):
    """Write the installed PyCBC priors and component/total-mass constraints."""
    sections = [
        "[variable_params]\n" + "\n".join(name + " =" for name in FIELDS),
        "[static_params]\nspin1x = 0\nspin1y = 0\nspin2x = 0\nspin2y = 0",
    ]
    bounds = (config["mass1_msun"], config["mass2_msun"], config["spin1z"],
              config["spin2z"], config["eccentricity_at_20hz"])
    for name, (lower, upper) in zip(FIELDS, bounds):
        sections.append(f'[prior-{name}]\nname = uniform\nmin-{name} = {lower}\nmax-{name} = {upper}')
    lower, upper = config["total_mass_msun"]
    sections.append(f"[constraint-masses]\nname = custom\nconstraint_arg = (mass1 >= mass2) & (mass1 + mass2 >= {lower}) & (mass1 + mass2 <= {upper})")
    return "\n\n".join(sections) + "\n"


def prepare(config, resume=False):
    """Freeze physical inputs and reuse only compatible unfinished work."""
    root = Path(config["output_dir"])
    work = work_dir(config)
    destination = root / "bank.hdf"
    noise, psd_metadata = load_psd_spec(config, waveform_settings(config))
    partitions = tau0_partitions(config)
    seed_parameters = {}
    if config.get("seed_bank"):
        with h5py.File(config["seed_bank"], "r") as seed:
            for name in (*FIELDS, "f_lower", "approximant", "spin1x", "spin1y", "spin2x", "spin2y", "rel_anomaly", "inclination", "coa_phase"):
                if name in seed:
                    values = seed[name][:]
                    seed_parameters[name] = values.astype("S") if values.dtype.kind == "U" else values
    if destination.exists() or work.exists():
        if not resume:
            raise ValueError("Output already exists; use --resume or another output directory")
        state_path = destination if destination.exists() else work / "run.hdf"
        with h5py.File(state_path, "r") as state:
            published = state_path == destination
            if published and not state.attrs.get("complete", False):
                raise ValueError("Existing bank is incomplete; choose another output directory")
            saved = json.loads(state.attrs["effective_config" if published else "config"])
            physical_keys = (
                "mass1_msun", "mass2_msun", "total_mass_msun", "spin1z", "spin2z",
                "eccentricity_at_20hz", "f_lower_hz", "analysis_upper_hz",
                "delta_f_hz", "sample_rate_hz", "minimal_match", "seed", "seed_bank",
                "tau0_shards", "tau0_overlap_fraction", "acceptance_fraction", "existing_bank",
            )
            for name in physical_keys:
                if saved.get(name) != config.get(name):
                    raise ValueError(f"Resume settings differ: {name}")
            stored_noise = state[CACHE_GROUP]["psd"] if published else state["psd"]
            lower = round(config["f_lower_hz"] / config["delta_f_hz"])
            upper = round(config["analysis_upper_hz"] / config["delta_f_hz"])
            if not np.array_equal(stored_noise[lower:upper], np.asarray(noise)[lower:upper]):
                raise ValueError("Resume numerical PSD differs")
            if json.loads(state.attrs["partitions"]) != partitions:
                raise ValueError("Resume tau0 partitioning differs")
            if not published:
                stored_seed = state.get("seed_bank", {})
                if set(stored_seed) != set(seed_parameters) or any(
                    not np.array_equal(stored_seed[name][:], values) for name, values in seed_parameters.items()
                ):
                    raise ValueError("Resume seed-bank parameters differ")
        if not published:
            # Resource settings may change; physical inputs and chunk ownership stay fixed.
            with h5py.File(state_path, "r+") as state:
                state.attrs["config"] = json.dumps(config)
        return not published
    root.mkdir(parents=True, exist_ok=True)
    work.mkdir()
    if config.get("existing_bank"):
        # Before run.hdf, so a run state never exists with missing shards.
        _write_existing_shards(config, work)
    temporary = work / "run.tmp"
    with h5py.File(temporary, "w") as state:
        state.attrs.update(
            config=json.dumps(config), partitions=json.dumps(partitions),
            psd_metadata=json.dumps(psd_metadata), started=time.time(),
        )
        state.create_dataset("psd", data=np.asarray(noise))
        if seed_parameters:
            seed = state.create_group("seed_bank")
            for name, values in seed_parameters.items():
                seed.create_dataset(name, data=values)
    os.replace(temporary, work / "run.hdf")
    (work / "prior.ini").write_text(prior_ini(config))
    return True


def _write_existing_shards(config, work):
    """Split an existing bank into finished shards, interleaved so shard costs are similar."""
    with h5py.File(config["existing_bank"], "r") as bank:
        rows = read_bank_rows(bank)
    if not np.all(rows[:, 5] == config["f_lower_hz"]):
        raise ValueError("Existing bank f_lower differs from f_lower_hz")
    bounds = (config["mass1_msun"], config["mass2_msun"], config["spin1z"],
              config["spin2z"], config["eccentricity_at_20hz"])
    for name, column, (lower, upper) in zip(FIELDS, (1, 2, 3, 4, 6), bounds):
        if np.any(rows[:, column] < lower) or np.any(rows[:, column] > upper):
            raise ValueError(f"Existing bank {name} lies outside the configured range")
    count = config["tau0_shards"]
    for index in range(count):
        part = rows[index::count]
        params = {name: part[:, column] for name, column in zip(
            ("mass1", "mass2", "spin1z", "spin2z", "f_lower", "eccentricity"), (1, 2, 3, 4, 5, 6),
        )}
        state = dict(shard=index, finished=True, existing_bank=config["existing_bank"], templates=len(part))
        write_parameter_bank(work / f"shard_{index:04d}.hdf", params, dict(state=json.dumps(state)))


def _read_run(path):
    with h5py.File(path, "r") as state:
        return json.loads(state.attrs["config"])


def _stored_psd(config):
    from pycbc.types import FrequencySeries

    with h5py.File(work_dir(config) / "run.hdf", "r") as state:
        return FrequencySeries(state["psd"][:], delta_f=config["delta_f_hz"])


def merge_shards(config):
    """Pair each shard row with its metric, then deduplicate exact parameters and stably sort once."""
    work = work_dir(config)
    rows, metrics = [], {name: [] for name in METRIC_FIELDS}
    for index in range(config["tau0_shards"]):
        with h5py.File(work / f"shard_{index:04d}.hdf", "r") as shard:
            if not json.loads(shard.attrs["state"])["finished"]:
                raise ValueError(f"Placement shard {index} is incomplete; resume first")
            shard_rows = read_bank_rows(shard)
        with h5py.File(work / f"metric_{index:04d}.hdf", "r") as chunk:
            source = chunk[CACHE_GROUP]
            if (not np.array_equal(chunk["indices"][:], np.arange(len(shard_rows)))
                    or not coordinates_match(source["coordinates"][:], shard_rows)):
                raise ValueError(f"Metric rows lost template pairing in shard {index}")
            if not source["completed"][:].all():
                raise ValueError(f"Incomplete metric chunk for shard {index}; work/ retained")
            if _retryable(source).any():
                raise ValueError(f"Untried metric nudges in shard {index}; resubmit with --resume")
            for name in METRIC_FIELDS:
                metrics[name].append(source[name][:])
        rows.append(shard_rows)
    rows = np.concatenate(rows)
    if not len(rows):
        raise ValueError("Placement produced no valid templates")
    _, first = np.unique(rows[:, [1, 2, 3, 4, 5, 6]], axis=0, return_index=True)
    keep = np.sort(first)
    keep = keep[np.argsort(rows[keep, 0], kind="stable")]
    return rows[keep], {name: np.concatenate(values)[keep] for name, values in metrics.items()}


_METRIC_WORKER = None


def _initialize_metric_worker(config):
    global _METRIC_WORKER
    from ._metric.forward_sensitivity import verify_source

    verify_source(config["metric_source_dir"])
    logging.getLogger("pyseobnr").setLevel(logging.ERROR)
    spin_limit = min(max(abs(v) for v in config[name]) for name in ("spin1z", "spin2z"))
    _METRIC_WORKER = (waveform_settings(config), config["metric_source_dir"], _stored_psd(config), spin_limit)


METRIC_ERRORS = (ValueError, RuntimeError, TypeError, ArithmeticError, np.linalg.LinAlgError)
# Failures at a branch boundary that a small move can step off.
NUDGEABLE = ("ringdown_time integer truncation", "nearest-stencil selection is near a tie")
# Error prefix for rows whose nudges were tried and failed; these are not retried.
NUDGE_FAILED = "nudges failed; "
# (metric coordinate, step), soft directions first: spin2z, ln_q, spin1z.
METRIC_NUDGES = ((3, .02), (3, -.02), (1, .01), (1, -.01), (2, .02), (2, -.02))


def _row_metric(point, settings, source_root, psd):
    matrix, _ = build_metric(
        point, psd, f_lower=settings["f_lower"], f_upper=settings["f_upper"],
        delta_f=settings["delta_f"], f_final=settings["f_final"],
        rtol=settings["rtol"], atol=settings["atol"], source_root=source_root,
        analysis_lower=settings["analysis_lower"],
    )
    return matrix


def _production_branch(point, settings):
    """(r_start_min, eccentric stopping condition) used by the production waveform."""
    from unittest.mock import patch
    import pyseobnr.models.SEOBNRv5EHM as ehm
    from . import waveform_utils

    record = {}
    original_modes, original_dynamics = waveform_utils._original_generate_modes, ehm.compute_dynamics_ecc_opt

    def modes(*args, **kwargs):
        record["r_start_min"] = (kwargs.get("settings") or {}).get("r_start_min", 10.0)
        return original_modes(*args, **kwargs)

    def dynamics(*args, **kwargs):
        result = original_dynamics(*args, **kwargs)
        record["stop"] = kwargs["params"].ecc_params.stopping_condition
        return result

    with patch.object(waveform_utils, "_original_generate_modes", modes), patch.object(ehm, "compute_dynamics_ecc_opt", dynamics):
        production_waveform(point, settings)
    return record.get("r_start_min"), record.get("stop")


def _nudged_metric(point, settings, source_root, psd, spin_limit):
    """Metric at the first nudged point on the template's production branch."""
    from .metric_utils import PARAMETERS, metric_coordinates

    theta = metric_coordinates(point)
    branch = _production_branch(point, settings)
    for coordinate, step in METRIC_NUDGES:
        nudged = theta.copy()
        nudged[coordinate] += step
        if nudged[1] < 0 or max(abs(nudged[2]), abs(nudged[3])) > spin_limit:
            continue
        total, ratio = np.exp(nudged[:2])
        candidate = [total*ratio/(1+ratio), total/(1+ratio), nudged[2], nudged[3], nudged[4]]
        try:
            matrix = _row_metric(candidate, settings, source_root, psd)
            if _production_branch(candidate, settings) == branch:
                return matrix, f"{PARAMETERS[coordinate]}{step:+g}"
        except METRIC_ERRORS:
            continue
    return None, ""


def _metric_row(task):
    index, point = task
    settings, source_root, psd, spin_limit = _METRIC_WORKER
    start = time.perf_counter()
    try:
        matrix = _row_metric(point, settings, source_root, psd)
        return index, matrix, "available_experimental", "", time.perf_counter()-start
    except METRIC_ERRORS as error:
        message = f"{type(error).__name__}: {error}"
        stored = str(error)
        if any(text in stored for text in NUDGEABLE):
            matrix, nudge = _nudged_metric(point, settings, source_root, psd, spin_limit)
            if matrix is not None:
                logging.warning("Metric row %d nudged %s", index, nudge)
                return index, matrix, "available_experimental_nudged", f"nudged {nudge}; original {message}"[:2000], time.perf_counter()-start
            stored = NUDGE_FAILED + stored
        # One line per failure; the full message is stored in the checkpoint.
        logging.error("Metric row %d failed: %s", index, message[:200])
        return index, None, "failed:" + type(error).__name__, stored[:2000], time.perf_counter()-start


def _retryable(group):
    """Failed rows with a nudgeable error whose nudges were never tried (older code)."""
    errors = group["errors"].asstr()[:]
    untried = np.array([not text.startswith(NUDGE_FAILED) and any(t in text for t in NUDGEABLE) for text in errors], bool)
    return group["completed"][:] & ~group["valid"][:] & untried


def generate_metrics(config, index=0, resume=False):
    """Metrics for one finished placement shard, skipping completed attempts on resume."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    work = work_dir(config)
    path = work / f"metric_{index:04d}.hdf"
    with h5py.File(work / f"shard_{index:04d}.hdf", "r") as shard:
        if not json.loads(shard.attrs["state"])["finished"]:
            raise ValueError(f"Placement shard {index} is incomplete")
        rows = read_bank_rows(shard)
    indices = np.arange(len(rows))
    if path.exists() and not resume:
        raise ValueError("Metric checkpoint exists; use --resume")
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        with h5py.File(temporary, "w") as chunk:
            create_metric_group(chunk, rows, indices)
            chunk.create_dataset("indices", data=indices)
        os.replace(temporary, path)
    with h5py.File(path, "r+") as chunk:
        group = chunk[CACHE_GROUP]
        if (not np.array_equal(chunk["indices"][:], indices)
                or not coordinates_match(group["coordinates"][:], rows)):
            raise ValueError("Metric checkpoint rows differ")
        pending = np.flatnonzero(~group["completed"][:] | _retryable(group))
        tasks = [(int(row), rows[row, [1, 2, 3, 4, 6]].tolist()) for row in pending]

        def save(result):
            row, matrix, status, error, seconds = result
            if matrix is not None:
                group["matrices"][row] = matrix
            group["valid"][row] = matrix is not None
            group["status"][row] = status
            group["errors"][row] = error
            group["seconds"][row] = seconds
            chunk.flush()
            group["completed"][row] = True
            chunk.flush()

        if tasks and config["metric_cpus"] == 1:
            _initialize_metric_worker(config)
            for task in tasks:
                save(_metric_row(task))
        elif tasks:
            with ProcessPoolExecutor(
                config["metric_cpus"], mp_context=mp.get_context("spawn"),
                initializer=_initialize_metric_worker, initargs=(config,),
            ) as pool:
                for result in pool.map(_metric_row, tasks, chunksize=1):
                    save(result)


def _consolidate_logs(config):
    """Append task logs once, after successful publication and before cleanup."""
    root = Path(config["output_dir"])
    for suffix, name in (("log", "bank.log"), ("err", "bank.err")):
        with (root / name).open("ab") as destination:
            for path in sorted(work_dir(config).glob("*." + suffix)):
                if path.stat().st_size:
                    destination.write(("\n[" + path.name + "]\n").encode())
                    with path.open("rb") as source:
                        shutil.copyfileobj(source, destination)
        if not (root / name).stat().st_size:
            (root / name).unlink()


def finalize_metrics(config):
    """Merge shards with their metrics, publish atomically, consolidate logs, clean up."""
    root = Path(config["output_dir"])
    work = work_dir(config)
    destination = root / "bank.hdf"
    if destination.exists():
        with h5py.File(destination, "r") as published:
            if not published.attrs.get("complete", False):
                raise ValueError("Published bank is incomplete; work/ retained")
    else:
        rows, metrics = merge_shards(config)
        settings = waveform_settings(config)
        params = {name: rows[:, column] for name, column in zip(
            ("mass1", "mass2", "spin1z", "spin2z", "f_lower", "eccentricity"), (1, 2, 3, 4, 5, 6),
        )}
        params["approximant"] = np.full(len(rows), settings["approximant"])
        params.update({name: np.zeros(len(rows)) for name in ("spin1x", "spin1y", "spin2x", "spin2y")})
        with h5py.File(work / "run.hdf", "r") as state:
            started = state.attrs["started"]
            attributes = dict(
                partitions=state.attrs["partitions"], psd_metadata=state.attrs["psd_metadata"],
                complete=False, coverage_validated=False,
            )
        temporary = work / "bank.finalizing.hdf"
        write_parameter_bank(temporary, params, attributes)
        with h5py.File(temporary, "r+") as merged:
            target = create_metric_group(merged, rows, np.arange(len(rows)), settings, _stored_psd(config))
            for name, values in metrics.items():
                target[name][:] = values
            if not target["completed"][:].all():
                raise ValueError("Unfinished metric attempts")
            merged.attrs.update(
                complete=True, templates=len(rows), available_metrics=int(target["valid"][:].sum()),
                production_ready=False, elapsed_seconds=time.time()-started,
                effective_config=json.dumps(config),
            )
        os.replace(temporary, destination)
    _consolidate_logs(config)
    shutil.rmtree(work)
    return destination


def thread_environment():
    return {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def stage_command(config, stage, index=0):
    return [sys.executable, str(Path(__file__).resolve().parent.parent / "share/build_eccentric_bank.py"),
            str(work_dir(config) / "run.hdf"), "--_stage", stage, "--_index", str(index)]


CLAIM_HEARTBEAT = 600       # seconds between lock refreshes
CLAIM_STALE = 3600          # a lock untouched this long belongs to a dead slot
CLAIM_MAX_FAILURES = 2


def _shard_finished(config, index):
    path = work_dir(config) / f"shard_{index:04d}.hdf"
    if not path.exists():
        return False
    with h5py.File(path, "r") as shard:
        return json.loads(shard.attrs["state"])["finished"]


def _claim_shard(claims, index):
    """Atomically claim a shard; take over a lock whose heartbeat stopped."""
    lock = claims / f"shard_{index:04d}.lock"
    for _ in range(2):
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime < CLAIM_STALE:
                    return None
                os.rename(lock, lock.with_suffix(f".stale.{os.getpid()}"))  # only one taker succeeds
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(descriptor, "w") as handle:
            handle.write(f'{os.environ.get("SLURM_JOB_ID", "local")} {os.uname().nodename} {os.getpid()}\n')
        return lock
    return None


def place_slot(config, slot):
    """Run unfinished shards one at a time, each in its own process, until none are left.

    Shards are claimed through lock files, largest tau0 index first, so a
    job's cores stay busy while unfinished shards remain anywhere.
    """
    work = work_dir(config)
    claims = work / "claims"
    claims.mkdir(exist_ok=True)
    failed_any = False
    while True:
        lock = None
        for index in reversed(range(config["tau0_shards"])):
            failures = claims / f"shard_{index:04d}.failed"
            if failures.exists() and len(failures.read_text().split()) >= CLAIM_MAX_FAILURES:
                continue
            if _shard_finished(config, index):
                continue
            lock = _claim_shard(claims, index)
            if lock is not None:
                break
        if lock is None:
            return not failed_any
        if _shard_finished(config, index):   # finished between the check and the claim
            lock.unlink(missing_ok=True)
            continue
        LOG.info("slot %d claimed shard %d", slot, index)
        log = work / f"place_shard_{index:04d}"
        with open(f"{log}.log", "ab") as out, open(f"{log}.err", "ab") as err:
            process = subprocess.Popen(stage_command(config, "place", index), stdout=out, stderr=err)
            while process.poll() is None:
                os.utime(lock)
                try:
                    process.wait(CLAIM_HEARTBEAT)
                except subprocess.TimeoutExpired:
                    pass
        if process.returncode != 0:
            failed_any = True
            with (claims / f"shard_{index:04d}.failed").open("a") as handle:
                handle.write(f"{process.returncode}\n")
            LOG.info("slot %d: shard %d exited with %d", slot, index, process.returncode)
        lock.unlink(missing_ok=True)


def _worker(config, stage, index):
    if stage == "place_slot":
        LOG.info("place slot %d started", index)
        if not place_slot(config, index):
            raise RuntimeError("A placement shard failed; see work/claims/*.failed")
        LOG.info("place slot %d finished", index)
        return
    count = config["tau0_shards"] if stage in ("place", "metric") else 1
    if not 0 <= index < count:
        raise ValueError("Worker index out of range")
    LOG.info("%s %d started", stage, index)
    if stage == "place":
        from .brute_bank_adapter import place_shard

        place_shard(config, index, resume=True)
    elif stage == "metric":
        generate_metrics(config, index, resume=True)
    else:
        finalize_metrics(config)
    LOG.info("%s %d finished", stage, index)
    if stage == "finalize":
        LOG.info(_summary(config))


def _execute(command, stdout=None, stderr=None):
    """Wait for a local task, stopping its process group on interruption."""
    with subprocess.Popen(
        command, env=dict(os.environ, **thread_environment()), start_new_session=True,
        stdout=stdout, stderr=stderr,
    ) as task:
        try:
            code = task.wait()
        except BaseException:
            try:
                os.killpg(task.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            task.wait()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def run_local(config):
    for stage, count in (("place", config["tau0_shards"]), ("metric", config["tau0_shards"]), ("finalize", 1)):
        for index in range(count):
            directory = Path(config["output_dir"]) if stage == "finalize" else work_dir(config)
            name = "bank" if stage == "finalize" else f"{stage}_{index:04d}"
            with (directory / (name + ".log")).open("a") as out, (directory / (name + ".err")).open("a") as err:
                _execute(stage_command(config, stage, index), stdout=out, stderr=err)


def _metric_finished(config, index):
    path = work_dir(config) / f"metric_{index:04d}.hdf"
    if not path.exists():
        return False
    with h5py.File(path, "r") as chunk:
        group = chunk[CACHE_GROUP]
        return bool(group["completed"][:].all() and not _retryable(group).any())


def _active_jobs(config):
    """Queued or running jobs of this run, including the retired merge stage."""
    names = ",".join(f'{config["job_name"]}_{stage}' for stage in ("place", "merge", "metric", "finalize"))
    return subprocess.check_output(["squeue", "--me", "-h", "-n", names, "-o", "%i"], text=True).split()


def submit(config):
    """Submit only unfinished work; each shard's metrics start once that shard is placed."""
    active = _active_jobs(config)
    if active:
        raise RuntimeError(f'Jobs for {config["job_name"]} are still queued or running ({" ".join(active)}); '
                           "wait for them to end or cancel them before resubmitting")
    work = work_dir(config)
    root = Path(config["output_dir"])
    bundle = config.get("placement_bundle", 1)
    scripts = {}
    for stage in STAGES:
        prefix = "placement" if stage == "place" else "metric"
        # Placement is single-threaded; extra cores only spread its memory request.
        cpus = {"metric": config["metric_cpus"], "place": config.get("placement_cpus", 1)}.get(stage, 1)
        output = root / "bank.log" if stage == "finalize" else work / f"{stage}_%A_%a.log"
        error = root / "bank.err" if stage == "finalize" else work / f"{stage}_%A_%a.err"
        lines = [
            "#!/bin/bash", f'#SBATCH --account={config["account"]}',
            f'#SBATCH --job-name={config["job_name"]}_{stage}',
            "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpus}",
            f'#SBATCH --mem={config[prefix + "_memory"]}', f'#SBATCH --time={config[prefix + "_wall_time"]}',
            f"#SBATCH --output={shlex.quote(str(output))}", f"#SBATCH --error={shlex.quote(str(error))}",
            "#SBATCH --open-mode=append",
        ]
        # placement_bundle slots per job keep the number of jobs under per-user
        # limits. Slots claim unfinished shards (place_slot), so cores stay busy
        # as shards converge, whichever job they belong to.
        command = stage_command(config, stage)
        if stage == "place" and bundle > 1:
            slot = stage_command(config, "place_slot")
            worker = "\n".join([
                "pids=()",
                f"for k in $(seq 0 {bundle-1}); do",
                f'  {shlex.join(slot[:-1])} "$((SLURM_ARRAY_TASK_ID*{bundle} + k))" &',
                "  pids+=($!)",
                "done",
                'status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done',
                "exit $status",
            ])
        else:
            worker = (shlex.join(command[:-1]) + ' "$SLURM_ARRAY_TASK_ID"'
                      if stage in ("place", "metric") else shlex.join(command))
        lines.extend(["set -euo pipefail", *[f"export {name}=1" for name in thread_environment()], worker])
        scripts[stage] = work / (stage + ".sbatch")
        scripts[stage].write_text("\n".join(lines) + "\n")

    jobs = []

    def launch(stage, shards=None, dependency=None):
        arguments = ["sbatch", "--parsable"]
        if shards is not None:
            arguments.append("--array=" + ",".join(map(str, shards)))
        if dependency:
            arguments.append("--dependency=" + dependency)
        job_id = subprocess.check_output([*arguments, str(scripts[stage])], text=True).strip().split(";")[0]
        jobs.append(dict(stage=stage, job_id=job_id))
        message = f"Submitted {stage}: {job_id}" + (f" ({len(shards)} tasks)" if shards is not None else "")
        with (root / "bank.log").open("a") as log:
            log.write(message + "\n")
        print(message, flush=True)
        return job_id

    unfinished = [index for index in range(config["tau0_shards"]) if not _shard_finished(config, index)]
    if unfinished and config.get("existing_bank"):
        raise RuntimeError("Existing-bank shards are missing; set up a new output directory")
    placed = [index for index in range(config["tau0_shards"])
              if index not in unfinished and not _metric_finished(config, index)]
    metric_jobs = []
    if placed:
        metric_jobs.append(launch("metric", placed))
    if unfinished:
        if bundle > 1:
            # Slots claim arbitrary shards, so metrics wait for the whole array.
            place = launch("place", range(config.get("placement_jobs", config["tau0_shards"])))
            metric_jobs.append(launch("metric", unfinished, "afterok:" + place))
        else:
            # Task ID = shard index: metric task i starts when placement task i succeeds.
            place = launch("place", unfinished)
            metric_jobs.append(launch("metric", unfinished, "aftercorr:" + place))
    launch("finalize", dependency="afterok:" + ":".join(metric_jobs) if metric_jobs else None)
    return jobs


def _summary(config):
    path = Path(config["output_dir"]) / "bank.hdf"
    with h5py.File(path, "r") as bank:
        return (f'{bank.attrs["templates"]} templates, {bank.attrs["available_metrics"]} metrics available, '
                f'{bank.attrs["elapsed_seconds"]:.1f} s; {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Flat JSON configuration")
    mode = parser.add_mutually_exclusive_group(required=False)
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--_stage", choices=(*STAGES, "place_slot"), help=argparse.SUPPRESS)
    parser.add_argument("--_index", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    handler = logging.StreamHandler(sys.stdout)
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    try:
        if args._stage:
            _worker(_read_run(args.config), args._stage, args._index)
            return 0
        if not (args.submit or args.local or args.dry_run):
            parser.error("choose --submit, --local or --dry-run")
        config = resolve_config(args.config)
        if args.dry_run:
            print(f'Settings accepted; output {config["output_dir"]}', flush=True)
            return 0
        if not prepare(config, resume=args.resume):
            if work_dir(config).exists():
                finalize_metrics(config)
            print(_summary(config))
        elif args.submit:
            submit(config)
        else:
            run_local(config)
            print(_summary(config))
        return 0
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
        return 1
    finally:
        LOG.removeHandler(handler)
