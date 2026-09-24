from GWSamplegen.waveform_utils import (
    maximum_f_lower,
    t_at_f,
    select_approximant,
    fast_point_distance,
    chirp_mass,
)

from pycbc.waveform import (get_td_waveform, get_fd_waveform, td_approximants, fd_approximants)

from pycbc.filter import matchedfilter

#only for seobnrv5ehm
import GWSamplegen.seobnr_retry

import numpy as np
import gc
import h5py


def as_float(x):
    if hasattr(x, "value"):
        return float(x.value)

    return float(x)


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


def load_pycbc_templates_from_hdf(hdf_file):
    """Load and sort a bank; column 5 is f_lower, optional column 6 is eccentricity."""
    with h5py.File(hdf_file, "r") as f:
        has_eccentricity = "eccentricity" in f
        templates = np.zeros((len(f["mass1"]), 7 if has_eccentricity else 6))
        for column, name in enumerate(("mass1", "mass2", "spin1z", "spin2z", "f_lower"), 1):
            templates[:, column] = f[name][()]
        templates[:, 0] = chirp_mass(templates[:, 1], templates[:, 2])
        if has_eccentricity:
            templates[:, 6] = f["eccentricity"][()]
    return templates[templates[:, 0].argsort()]


def find_templates(
    waveform,
    args,
    futile_limit=10,
    match_target=0.9,
    required_templates=10,
    acceptable_thresh=10,
):
    """
    Select candidate templates using the smart-match metric,
    calculate their exact overlaps, and return the best templates.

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

    # No eccentric chirp-mass correction for now.
    a = 1.0

    smart_distances = fast_point_distance(
        args["aXis"],
        (waveform["mass1"] * a, waveform["mass2"] * a, waveform["spin1z"], waveform["spin2z"]),
        args["metricParams"],
    )

    # Template indices ranked by smart-match distance.
    ranked_indices = np.argsort(smart_distances)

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

    for j, template_index in enumerate(tested_indices):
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
        )[0]

        overlaps.append(overlap)

        del hpt_f

        # Stop once a sufficiently good match has been found,
        # after testing at least acceptable_thresh templates.
        if (np.max(overlaps) > match_target and (j + 1) >= acceptable_thresh):
            break

    # ============================================================
    # RETURN THE BEST TESTED TEMPLATES
    # ============================================================

    overlaps = np.asarray(overlaps)

    if len(overlaps) == 0:
        raise Runtimeucnor("No templates were tested.")

    if np.max(overlaps) < match_target:
        print(
            "Failed to find a good match for injection. "
            "Best overlap was",
            np.max(overlaps),
            ". m1, m2 were:",
            waveform["mass1"],
            waveform["mass2"],
        )

    else:
        print("Found a good match for injection. " "Best overlap was", np.max(overlaps))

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
