from GWSamplegen.waveform_utils import (
    maximum_f_lower,
    t_at_f,
    select_approximant,
    fast_point_distance,
    chirp_mass,
)

from pycbc.waveform import (get_td_waveform, get_fd_waveform, td_approximants, fd_approximants)

from pycbc.filter import matchedfilter


import numpy as np
import gc
import h5py
import logging

LOG = logging.getLogger(__name__)


def as_float(x):
    if hasattr(x, "value"):
        return float(x.value)

    return float(x)

def cfac(e):
    #a correction factor: when searching for circular templates for an eccentric waveform,
    #adjust the template mass by this factor. Tested on BNS signals.
    return e/20 + 1

def seobnr_ehm_model(approximant):
    return approximant in ["SEOBNRv5EHM", "SEOBNRv6EHM"]


def template_eccentricity(template):
    """Read eccentricity from the explicit seven-column bank layout."""
    if len(template) != 7:
        raise ValueError(
            "Eccentric templates require seven columns: "
            "chirp_mass, mass1, mass2, spin1z, spin2z, f_lower, eccentricity. "
            "Regenerate template_params.npy from the eccentric HDF bank."
        )
    eccentricity = as_float(template[6])
    if not np.isfinite(eccentricity) or not 0 <= eccentricity < 1:
        raise ValueError(f"Invalid template eccentricity: {eccentricity}")
    return eccentricity


def load_pycbc_templates_from_hdf(hdf_file, return_metrics=False):
    """Load and sort a bank; column 5 is f_lower, optional column 6 is eccentricity."""
    with h5py.File(hdf_file, "r") as f:
        has_eccentricity = "eccentricity" in f
        templates = np.zeros((len(f["mass1"]), 7 if has_eccentricity else 6))
        for column, name in enumerate(("mass1", "mass2", "spin1z", "spin2z", "f_lower"), 1):
            templates[:, column] = f[name][()]
        templates[:, 0] = chirp_mass(templates[:, 1], templates[:, 2])
        if has_eccentricity:
            templates[:, 6] = f["eccentricity"][()]
        order = np.argsort(templates[:, 0], kind="stable" if "gwsamplegen_metrics" in f else "quicksort")
        templates = templates[order]
        if return_metrics:
            from GWSamplegen.metric_utils import CACHE_GROUP, load_metric_cache
            cache = None
            reason = "bank has no cached metrics"
            if CACHE_GROUP in f and has_eccentricity:
                cache, reason = load_metric_cache(f, templates, indices=order)
            LOG.info("Bank metric cache: %s; active settings checked after PSD loading", reason)
            return templates, cache
    return templates


def find_templates(
    waveform,
    args,
    futile_limit=100,
    match_target=None,
    required_templates=10,
    acceptable_thresh=20,
):
    """
    Check up to futile_limit metric-ranked candidates and return the best.

    acceptable_thresh is the number of consecutive matches that do not improve
    the running best before stopping. match_target is ignored and retained for
    existing callers; there is no minimum-match requirement.

    Template-bank column order:

        0: chirp mass
        1: mass1
        2: mass2
        3: spin1z
        4: spin2z
        5: f_lower
        6: eccentricity (present for eccentric banks)
    """

    overlaps = []

    ranked_indices = rank_template_candidates(waveform, args, limit=futile_limit)
    if args.get("cached_metrics") is not None and args["cached_metrics"].valid.all():
        return match_cached_candidates(waveform, args, ranked_indices, futile_limit, match_target, required_templates, acceptable_thresh)

    temp_td_approximant = select_approximant(
        waveform["mass1"],
        waveform["mass2"],
        args["td_approximant"],
        domain="time",
    )

    # Choose the starting frequency for the injection waveform.
    if (
        temp_td_approximant != "SpinTaylorT4"
        and t_at_f(waveform["mass1"], waveform["mass2"], 10)
        > 100
    ):
        temp_f_lower = 20
    else:
        temp_f_lower = 10

    temp_f_lower = min(temp_f_lower, maximum_f_lower(waveform["mass1"], waveform["mass2"]))

    if temp_td_approximant in ["TaylorF2Ecc", "EccentricFD", "EccentricTD"]:
        print("Eccentric approximant detected. " "Using f_lower = 20 Hz.")

        temp_f_lower = min(20, maximum_f_lower(waveform["mass1"], waveform["mass2"]))

    if seobnr_ehm_model(temp_td_approximant):
        temp_f_lower = 20

    # Initially generate the waveform at a high sample rate.
    temp_delta_t = 1 / (8 * 2048)

    if temp_td_approximant == "IMRPhenomXPHM":
        if waveform["mass1"] + waveform["mass2"] < 4:
            temp_f_lower = 25
            temp_delta_t = 1 / 2048
        else:
            temp_f_lower = 15

    hp = None

    # ============================================================
    # GENERATE THE INJECTION WAVEFORM
    # ============================================================

    if temp_td_approximant in td_approximants():
        try:
            if seobnr_ehm_model(temp_td_approximant):
                # Eccentric aligned-spin SEOBNR waveform.
                hp, _ = get_td_waveform(
                    approximant=temp_td_approximant,
                    mass1=as_float(waveform["mass1"]),
                    mass2=as_float(waveform["mass2"]),
                    spin1z=as_float(waveform["spin1z"]),
                    spin2z=as_float(waveform["spin2z"]),
                    eccentricity=as_float(waveform["eccentricity"]),
                    f_lower=as_float(temp_f_lower),
                    delta_t=temp_delta_t,
                )

            elif temp_td_approximant == "EccentricTD":
                hp, _ = get_td_waveform(
                    approximant=temp_td_approximant,
                    mass1=as_float(waveform["mass1"]),
                    mass2=as_float(waveform["mass2"]),
                    eccentricity=as_float(waveform["eccentricity"]),
                    f_lower=as_float(temp_f_lower),
                    delta_t=temp_delta_t,
                )

            else:
                hp, _ = get_td_waveform(
                    approximant=temp_td_approximant,
                    mass1=as_float(waveform["mass1"]),
                    mass2=as_float(waveform["mass2"]),
                    spin1x=as_float(waveform["spin1x"]),
                    spin1y=as_float(waveform["spin1y"]),
                    spin1z=as_float(waveform["spin1z"]),
                    spin2x=as_float(waveform["spin2x"]),
                    spin2y=as_float(waveform["spin2y"]),
                    spin2z=as_float(waveform["spin2z"]),
                    f_lower=as_float(temp_f_lower),
                    delta_t=temp_delta_t,
                )

        except Exception as error:
            print("Failed to generate waveform for injection. " "Parameters:", waveform, flush=True)

            print("Error:", repr(error), flush=True)

            raise

        # Reduce the waveform to a 2048 Hz sample rate.
        hp = hp.resample(1 / 2048)

        if -hp.sample_times[0] > args["duration"]:
            print("Shortening sample.")

            chop = np.argmin(np.abs(hp.sample_times + args["duration"] - 10))

            hp = hp[chop:]

        hp_f = hp.to_frequencyseries(delta_f=1 / args["duration"])

    elif temp_td_approximant in fd_approximants():
        injection_kwargs = {
            "approximant": temp_td_approximant,
            "mass1": as_float(waveform["mass1"]),
            "mass2": as_float(waveform["mass2"]),
            "spin1z": as_float(waveform["spin1z"]),
            "spin2z": as_float(waveform["spin2z"]),
            "f_lower": as_float(temp_f_lower),
            "f_final": 1024,
            "delta_f": 1 / args["duration"],
        }

        if temp_td_approximant in ["TaylorF2Ecc", "EccentricFD"]:
            injection_kwargs["eccentricity"] = as_float(waveform["eccentricity"])

        hp_f, _ = get_fd_waveform(**injection_kwargs)

    else:
        raise ValueError(
            f"Approximant {temp_td_approximant} "
            "is not available in either the time "
            "or frequency domain."
        )

    # ============================================================
    # GENERATE AND MATCH THE CANDIDATE TEMPLATES
    # ============================================================

    number_to_test = min(futile_limit, len(ranked_indices))

    tested_indices = ranked_indices[:number_to_test]

    hp_norm = matchedfilter.sigmasq(
        hp_f, psd=args["psds"]["L1"],
        low_frequency_cutoff=args["f_lower"], high_frequency_cutoff=1024,
    )
    best_overlap = -np.inf
    without_improvement = 0

    for template_index in tested_indices:
        template = args["template_bank_params"][template_index]

        temp_fd_approximant = select_approximant(
            template[1],
            template[2],
            args["fd_approximant"],
            domain="frequency",
        )

        temp_f_final = 1024

        if seobnr_ehm_model(temp_fd_approximant):
            temp_f_final = 2048

        template_kwargs = {
            "approximant": temp_fd_approximant,
            "mass1": as_float(template[1]),
            "mass2": as_float(template[2]),
            "spin1z": as_float(template[3]),
            "spin2z": as_float(template[4]),
            "f_lower": as_float(temp_f_lower),
            "f_final": temp_f_final,
            "delta_f": 1 / args["duration"],
        }

        if seobnr_ehm_model(temp_fd_approximant) or temp_fd_approximant in [
            "TaylorF2Ecc", "EccentricFD",
        ]:
            template_kwargs["eccentricity"] = template_eccentricity(template)

        hpt_f, _ = get_fd_waveform(**template_kwargs)

        hpt_f.resize(len(hp_f))

        overlap = matchedfilter.match(
            hp_f,
            hpt_f,
            psd=args["psds"]["L1"],
            low_frequency_cutoff=args["f_lower"],
            high_frequency_cutoff=1024,
            v1_norm=hp_norm,
        )[0]

        overlaps.append(overlap)

        del hpt_f

        if overlap > best_overlap:
            best_overlap = overlap
            without_improvement = 0
        else:
            without_improvement += 1
        if without_improvement >= acceptable_thresh and len(overlaps) >= required_templates:
            break

    # ============================================================
    # RETURN THE BEST TESTED TEMPLATES
    # ============================================================

    overlaps = np.asarray(overlaps)

    if len(overlaps) == 0:
        raise RuntimeError("No templates were tested.")

    LOG.debug("Best match %.6f after %d candidates", best_overlap, len(overlaps))

    # If the loop stopped early, keep only indices that
    # actually had their exact overlaps calculated.
    tested_indices = tested_indices[:len(overlaps)]

    best_order = np.argsort(overlaps)[::-1][:required_templates]

    best_overlaps = overlaps[best_order]

    best_template_indices = tested_indices[best_order]

    del hp_f
    del hp

    gc.collect()

    return (best_overlaps, best_template_indices)


def rank_template_candidates(waveform, args, legacy_distances=None, limit=100):
    """Select the nearest candidates using every stored template metric."""
    cache = args.get("cached_metrics")
    if cache is not None and cache.valid.all():
        point = [as_float(waveform[name]) for name in ("mass1","mass2","spin1z","spin2z","eccentricity")]
        distances = cache.distances(point)
        count = min(limit, len(distances))
        nearest = np.argpartition(distances, count - 1)[:count]
        return nearest[np.argsort(distances[nearest], kind="stable")]

    if legacy_distances is None:
        legacy_distances = fast_point_distance(args["aXis"], [waveform[name] for name in ("mass1","mass2","spin1z","spin2z")], args["metricParams"])
    return np.argsort(legacy_distances, kind="stable")[:limit]


def match_cached_candidates(waveform, args, ranking, limit, target, required, acceptable):
    """Match ranked candidates, stopping after consecutive non-improvements.

    target is ignored, as in find_templates. Keep the existing call signature.
    """
    from GWSamplegen.bank_utils import production_waveform
    settings = args["metric_waveform"]
    lower = settings.get("analysis_lower", settings["f_lower"])
    psd = args["psds"]["L1"]
    point = [as_float(waveform[name]) for name in
             ("mass1", "mass2", "spin1z", "spin2z", "eccentricity")]
    hp = production_waveform(point, settings)
    hp_norm = matchedfilter.sigmasq(
        hp, psd=psd, low_frequency_cutoff=lower,
        high_frequency_cutoff=settings["f_upper"],
    )
    overlaps, tested = [], []
    best_overlap = -np.inf
    without_improvement = 0
    for index in ranking[:limit]:
        row = args["template_bank_params"][index]
        other = production_waveform(row[[1, 2, 3, 4, 6]], settings)
        value = matchedfilter.match(
            hp, other, psd=psd, low_frequency_cutoff=lower,
            high_frequency_cutoff=settings["f_upper"],
            v1_norm=hp_norm, subsample_interpolation=True,
        )[0]
        overlaps.append(value)
        tested.append(index)
        if value > best_overlap:
            best_overlap = value
            without_improvement = 0
        else:
            without_improvement += 1
        if without_improvement >= acceptable and len(tested) >= required:
            break
    if not tested:
        raise RuntimeError("No templates were tested")
    best = np.argsort(overlaps,kind="stable")[::-1][:required]
    return np.asarray(overlaps)[best], np.asarray(tested)[best]


_TEMPLATE_WORKER_ARGS = None


def initialize_template_worker(args):
    """Initialize shared read-only bank/cache inputs once per worker."""
    global _TEMPLATE_WORKER_ARGS
    _TEMPLATE_WORKER_ARGS = args
    for value in args.values():
        if isinstance(value,np.ndarray):
            value.setflags(write=False)
    cache = args.get("cached_metrics")
    if cache is not None:
        for name in ("matrices","coordinates","valid","status","template_ids","noise"):
            value = getattr(cache,name,None)
            if isinstance(value,np.ndarray):
                value.setflags(write=False)


def find_templates_worker(task):
    waveform, futile, target, required, acceptable = task
    return find_templates(waveform,_TEMPLATE_WORKER_ARGS,futile,target,required,acceptable)


from copy import deepcopy
import pyseobnr.generate_waveform as waveform


# Keep the original function.
_original_generate_modes = waveform.generate_modes_opt


def generate_modes_with_retry(*args, **kwargs):

    if kwargs.get("approximant") != "SEOBNRv5EHM":
        return _original_generate_modes(*args, **kwargs)

    original_kwargs = deepcopy(kwargs)
    settings = original_kwargs.get("settings") or {}

    # None means the normal, unchanged first attempt.
    thresholds = [None]

    if settings.get("secular_bwd_int", True):
        thresholds += [
            r for r in (15.0, 20.0)
            if r > settings.get("r_start_min", 10.0)
        ]

    for r_start_min in thresholds:

        # Restart from the original inputs on every attempt.
        attempt = deepcopy(original_kwargs)

        if r_start_min is not None:
            attempt["settings"] = dict(
                settings,
                r_start_min=r_start_min,
                secular_bwd_int=True,
            )

            LOG.debug("Retrying SEOBNRv5EHM with r_start_min = %s M", r_start_min)

        try:
            return _original_generate_modes(*args, **attempt)

        except (ValueError, RuntimeError) as error:
            message = str(error).lower()

            initialization_error = any(
                text in message
                for text in (
                    "x_avg_computed",
                    "starting orbit-averaged frequency",
                    "initial condition",
                    "initial separation",
                    "starting separation",
                )
            )

            # Stop for unrelated errors or after the final attempt.
            if not initialization_error or r_start_min == thresholds[-1]:
                raise

            LOG.debug("Waveform initialization failed: %s", error)


# Route subsequent waveform generation through the retry function.
waveform.generate_modes_opt = generate_modes_with_retry
