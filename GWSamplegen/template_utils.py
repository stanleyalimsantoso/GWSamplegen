from GWSamplegen.waveform_utils import maximum_f_lower, t_at_f, select_approximant, fast_point_distance, chirp_mass
from GWSamplegen.metric_utils import CACHE_GROUP, load_metric_cache, get_point_distance
from pycbc.waveform import get_td_waveform, get_fd_waveform, td_approximants, fd_approximants
import numpy as np
from pycbc.filter import matchedfilter
import gc
import h5py

def cfac(e):
    #a correction factor: when searching for circular templates for an eccentric waveform,
    #adjust the template mass by this factor. Tested on BNS signals.
    return e/20 + 1


def as_float(x):
    if hasattr(x, "value"):
        return float(x.value)

    return float(x)


def seobnr_ehm_model(approximant):
    #approximant: a name, or a dict of names by mass range
    names = approximant.values() if isinstance(approximant, dict) else [approximant]
    return any(name in ["SEOBNRv5EHM", "SEOBNRv6EHM"] for name in names)


def template_eccentricity(template):
    #eccentricity is column 6 of the seven-column bank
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


def find_templates(waveform, args, futile_limit = 10, match_target = 0.9, required_templates = 10, acceptable_thresh = 10):
    #waveform is a dictionary containing the waveform parameters

    cache = args.get("cached_metrics")
    if cache is not None:
        #cached SEOBNR metrics: rank the whole bank by metric distance, match the futile_limit nearest
        point = [as_float(waveform[name]) for name in ("mass1", "mass2", "spin1z", "spin2z", "eccentricity")]
        distances = get_point_distance(cache["coordinates"], point, cache["matrices"])
        count = min(futile_limit, len(distances))
        nearest = np.argpartition(distances, count - 1)[:count]
        return match_cached_candidates(waveform, args, nearest[np.argsort(distances[nearest], kind="stable")], required_templates, acceptable_thresh)

    #print("f_lower: ", f_lower)
    #used to be parameters, templates, psd, futile_limit = 10, match_target = 0.9, required_templates = 10, acceptable_thresh = 10
    olaps = []

    if "eccentricity" in waveform:
        #a = (eccentric_masses_to_circular(waveform['eccentricity']) -1) /8 + 1
        a = cfac(waveform['eccentricity'])
    else: 
        a = 1

    idx = np.argsort(fast_point_distance(args["aXis"], (waveform['mass1'] * a, waveform['mass2'] * a, 
                                            waveform['spin1z'], waveform['spin2z']), args["metricParams"]))
    
    temp_td_approximant = select_approximant(waveform['mass1'], waveform['mass2'], args["td_approximant"], domain='time')
    if seobnr_ehm_model(temp_td_approximant):
        #eccentric SEOBNR templates: rank without the cfac mass correction, stable order for equal distances
        idx = np.argsort(fast_point_distance(args["aXis"], (waveform['mass1'], waveform['mass2'],
                                            waveform['spin1z'], waveform['spin2z']), args["metricParams"]), kind="stable")

    #note: approximant for hp_f was IMRPhenomPv2
    #this waveform should be fast FD waveform that's accurate (for BBH that's IMRPhenomPv2)
    #hp_f, _ = get_fd_waveform(mass1 = waveform['mass1'], mass2 = waveform['mass2'],
    #        spin1z = waveform['spin1z'], spin2z = waveform['spin2z'],
    #        f_lower = 10, delta_f = 1/1024, f_final = 2048*4, approximant = waveform_approximant)

    #temp_f_lower = min(10, maximum_f_lower(waveform['mass1'], waveform['mass2']))
    if temp_td_approximant != "SpinTaylorT4" and t_at_f(waveform['mass1'], waveform['mass2'], 10) > 100:
        temp_f_lower = 20
    else:
        temp_f_lower = 10
    temp_f_lower = min(temp_f_lower, maximum_f_lower(waveform['mass1'], waveform['mass2']))

    if temp_td_approximant in ["TaylorF2Ecc", "EccentricFD", "EccentricTD"]:
        print("Eccentric approximant detected. Using f_lower = 20 Hz.")
        temp_f_lower = 20
    if seobnr_ehm_model(temp_td_approximant):
        temp_f_lower = 20
    temp_delta_t = 1/(8*2048)
    if temp_td_approximant == "IMRPhenomXPHM":
        if waveform['mass1'] + waveform['mass2'] < 4:
            temp_f_lower = 25
            temp_delta_t = 1/2048
        else:
            temp_f_lower = 15
    hp = None
    if seobnr_ehm_model(temp_td_approximant):
        try:
            hp, _ = get_td_waveform(approximant=temp_td_approximant, mass1=as_float(waveform["mass1"]), mass2=as_float(waveform["mass2"]),
                                    spin1z=as_float(waveform["spin1z"]), spin2z=as_float(waveform["spin2z"]),
                                    eccentricity=as_float(waveform["eccentricity"]), f_lower=as_float(temp_f_lower), delta_t=temp_delta_t)
        except Exception:
            print("Failed to generate waveform for injection. Parameters:", waveform, flush=True)
            raise
        hp = hp.resample(1 / 2048)

        if -hp.sample_times[0] > args["duration"]:
            print("Shortening sample.")
            chop = np.argmin(np.abs(hp.sample_times + args["duration"] - 10))
            hp = hp[chop:]

        hp_f = hp.to_frequencyseries(delta_f=1 / args["duration"])

    elif temp_td_approximant in td_approximants():
        try:
            hp,_ = get_td_waveform(approximant=temp_td_approximant, mass1=waveform['mass1'], mass2=waveform['mass2'],
                                spin1x=waveform['spin1x'], spin2x=waveform['spin2x'],
                                spin1y=waveform['spin1y'], spin2y=waveform['spin2y'],
                                spin1z=waveform['spin1z'], spin2z=waveform['spin2z'],
                                f_lower=temp_f_lower, delta_t=temp_delta_t)
        except:
            print("Failed to generate waveform for injection. Parameters:", waveform, flush=True)
            hp,_ = get_td_waveform(approximant=temp_td_approximant, mass1=waveform['mass1'], mass2=waveform['mass2'],
                    f_lower=temp_f_lower, delta_t=temp_delta_t)
        hp = hp.resample(1/2048)

        if -hp.sample_times[0] > args["duration"]:
            print("shortening sample")
            chop = np.argmin(np.abs(hp.sample_times + args["duration"]-10))
            hp.start_time = hp.sample_times[chop]
            hp.data = hp.data[chop:]
            print("New sample delta f is ", 1/hp.delta_f)

        #print("trying to convert to frequency series")
        hp_f = hp.to_frequencyseries(delta_f=1/args["duration"])

    elif args["td_approximant"] not in td_approximants() and args["td_approximant"] in fd_approximants():
        print("TD approximant is FD only. No need to convert.")
        hp_f, _ = get_fd_waveform(waveform, approximant = args["td_approximant"], f_lower = temp_f_lower, delta_f = 1/args["duration"])

    if seobnr_ehm_model(temp_td_approximant):
        #injection norm computed once for all template matches
        hp_norm = matchedfilter.sigmasq(hp_f, psd=args["psds"]['L1'], low_frequency_cutoff=args["f_lower"], high_frequency_cutoff=1024)
        best_overlap = -np.inf
        without_improvement = 0

    for j in range(futile_limit):
        #note: approximant for hpt_f was SEOBNRv4_ROM
        #this waveform should be the template bank waveform. Should NOT include precession etc. 
        #unless the bank was generated with it.
        temp_fd_approximant = select_approximant(args["template_bank_params"][idx[j]][1], args["template_bank_params"][idx[j]][2], args["fd_approximant"], domain='frequency')
        if seobnr_ehm_model(temp_fd_approximant):
            template = args["template_bank_params"][idx[j]]
            hpt_f, _ = get_fd_waveform(approximant=temp_fd_approximant, mass1=as_float(template[1]), mass2=as_float(template[2]),
                                    spin1z=as_float(template[3]), spin2z=as_float(template[4]), eccentricity=template_eccentricity(template),
                                    f_lower=as_float(temp_f_lower), f_final=2048, delta_f=1 / args["duration"])
        else:
            hpt_f, _ = get_fd_waveform(mass1 = args["template_bank_params"][idx[j]][1], mass2 = args["template_bank_params"][idx[j]][2],
                                spin1z = args["template_bank_params"][idx[j]][3], spin2z = args["template_bank_params"][idx[j]][4],
                                f_lower = temp_f_lower, delta_f = 1/1024, f_final = 2048*4, approximant = temp_fd_approximant)
        
        hpt_f.resize(len(hp_f))
        if seobnr_ehm_model(temp_td_approximant):
            olap = matchedfilter.match(hp_f, hpt_f, psd=args["psds"]['L1'], low_frequency_cutoff=args["f_lower"], high_frequency_cutoff=1024, v1_norm=hp_norm)[0]
        else:
            olap = matchedfilter.match(hp_f, hpt_f, psd=args["psds"]['L1'], low_frequency_cutoff=args["f_lower"], high_frequency_cutoff=1024)[0]
        #olap = get_overlap_nsbh_mp((hp_f, args["template_bank_params"][idx[j]], args["template_bank_params"][idx[j],5]))
        olaps.append(olap)
        #if olap > match_target:
        #    print("found a match for injection ", n)
        del hpt_f

        if seobnr_ehm_model(temp_td_approximant):
            #stop after acceptable_thresh consecutive non-improvements once required_templates are tested
            if olap > best_overlap:
                best_overlap = olap
                without_improvement = 0
            else:
                without_improvement += 1
            if without_improvement >= acceptable_thresh and len(olaps) >= required_templates:
                break
        else:
            if np.max(olaps) > match_target and j == acceptable_thresh:
                #print("found good enough matches for injection ", n, "best was ", np.max(olaps))
                break
    olaps = np.array(olaps)
    if not seobnr_ehm_model(temp_td_approximant):
        if np.max(olaps) < match_target:
            print("failed to find a good match for injection. best was ", np.max(olaps), ". m1, m2 were: ", waveform['mass1'], waveform['mass2'])
        else:
            print("found a good match for injection. best was ", np.max(olaps))
    #argsort the olaps and return the template ids
    del hp_f, hp
    #run garbage collection
    gc.collect()
    return olaps[np.argsort(olaps)[::-1][:required_templates]], idx[np.argsort(olaps)[::-1][:required_templates]] 


def match_cached_candidates(waveform, args, ranking, required, acceptable):
    #same stopping rule as find_templates, on production waveforms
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
    for index in ranking:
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
    best = np.argsort(overlaps,kind="stable")[::-1][:required]
    return np.asarray(overlaps)[best], np.asarray(tested)[best]


_TEMPLATE_WORKER_ARGS = None


def initialize_template_worker(args):
    #set once per worker so the bank is not pickled with every task
    global _TEMPLATE_WORKER_ARGS
    _TEMPLATE_WORKER_ARGS = args


def find_templates_worker(task):
    waveform, futile, target, required, acceptable = task
    return find_templates(waveform, _TEMPLATE_WORKER_ARGS, futile, target, required, acceptable)


def load_pycbc_templates_from_hdf(hdf_file, return_metrics=False):
    #load templates from a pycbc hdf file produced by brute_bank, uberbank etc.

    f = h5py.File(hdf_file, 'r')
    templates = np.zeros((len(f['mass1']),6))
    templates[:,1] = f['mass1'][()]
    templates[:,2] = f['mass2'][()]
    templates[:,3] = f['spin1z'][()]
    templates[:,4] = f['spin2z'][()]
    templates[:,5] = f['f_lower'][()]
    templates[:,0] = chirp_mass(templates[:,1], templates[:,2])
    if return_metrics and 'eccentricity' in f:
        #eccentric banks in SEOBNR runs: column 6 is eccentricity
        templates = np.column_stack((templates, f['eccentricity'][()]))
    
    if CACHE_GROUP in f:
        #metric banks: stable sort, cached metric rows follow the same order
        order = np.argsort(templates[:,0], kind="stable")
        templates = templates[order]
    else:
        templates = templates[templates[:,0].argsort()]
    if return_metrics:
        cache = None
        reason = "bank has no cached metrics"
        if CACHE_GROUP in f and 'eccentricity' in f:
            cache, reason = load_metric_cache(f, templates, indices=order)
        print("Bank metric cache:", reason)
        return templates, cache
    return templates