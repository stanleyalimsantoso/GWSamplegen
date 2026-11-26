"""Adapter for the installed PyCBC 2.2.1 brute-bank definitions.

Reuse its TriangleBank insertion, check_params, KDE draws, and PyCBC priors.
Draw uniform proposals within each tau0 shard with a flat component-mass prior.
Replace restricted-lag matching/heuristic pruning with full PyCBC matches,
set the actual analysis band, and checkpoint the stochastic batches. No
site-packages edits and no metric acceptance or tau0 distance shortcut.
"""
import ast
import sys
import traceback
import json
from pathlib import Path
from types import SimpleNamespace
import logging
import time

import h5py
import numpy as np

LOG = logging.getLogger(__name__)


def draw_uniform_in_shard(config, interval, size):
    """Draw the configured uniform prior conditional on this tau0 interval.

    Tau0 fixes a chirp-mass range. Draw within that range and the feasible
    mass ratios, with Jacobian weighting to keep the prior flat in mass1/mass2.
    Spin and eccentricity priors are independent of the mass constraints.
    """
    from scipy.optimize import brentq
    from pycbc.conversions import mchirp_from_mass1_mass2, mass1_from_mchirp_q, mass2_from_mchirp_q, tau0_from_mass1_mass2
    from .bank_utils import mass_vertices

    vertices = mass_vertices(config)
    ratios = vertices[:, 0] / vertices[:, 1]
    ratio_lower, ratio_upper = ratios.min(), ratios.max()
    unit_chirp_mass = mchirp_from_mass1_mass2(1.0, 1.0)
    unit_tau0 = tau0_from_mass1_mass2(1.0, 1.0, config['f_lower_hz'])
    chirp_lower, chirp_upper = unit_chirp_mass * (unit_tau0 / np.asarray(interval)[::-1])**(3/5)
    mass_bounds = np.asarray([config['mass1_msun'], config['mass2_msun'], config['total_mass_msun']])

    def mass_scales(ratio):
        """Component and total masses for unit chirp mass at this ratio."""
        primary = mass1_from_mchirp_q(1.0, ratio)
        secondary = mass2_from_mchirp_q(1.0, ratio)
        return np.array([primary, secondary, primary + secondary])

    # Primary and total mass increase with ratio; secondary mass decreases.
    # Invert the mass cuts to avoid drawing ratios outside this shard's support.
    for column, increasing in enumerate((True, False, True)):
        scale_lower = mass_bounds[column, 0] / chirp_upper
        scale_upper = mass_bounds[column, 1] / chirp_lower
        def scale(ratio):
            return mass_scales(ratio)[column]
        if increasing:
            if scale(ratio_lower) < scale_lower:
                ratio_lower = brentq(lambda ratio: scale(ratio) - scale_lower, ratio_lower, ratio_upper)
            if scale(ratio_upper) > scale_upper:
                ratio_upper = brentq(lambda ratio: scale(ratio) - scale_upper, ratio_lower, ratio_upper)
        else:
            if scale(ratio_lower) > scale_upper:
                ratio_lower = brentq(lambda ratio: scale(ratio) - scale_upper, ratio_lower, ratio_upper)
            if scale(ratio_upper) < scale_lower:
                ratio_upper = brentq(lambda ratio: scale(ratio) - scale_lower, ratio_lower, ratio_upper)

    # |d(mass1,mass2)/d(chirp_mass,ratio)| = chirp_mass * (1+ratio)**(2/5) / ratio**(6/5).
    # Drawing chirp_mass squared uniformly supplies its chirp_mass factor.
    envelope = (chirp_upper**2 - chirp_lower**2) * (1 + ratio_lower)**(2/5) / ratio_lower**(6/5)
    batches = []
    remaining = size
    while remaining:
        ratio = np.random.uniform(ratio_lower, ratio_upper, max(32, 2*remaining))
        scales = mass_scales(ratio)
        lower = np.maximum(chirp_lower, np.max(mass_bounds[:, 0, None] / scales, axis=0))
        upper = np.minimum(chirp_upper, np.min(mass_bounds[:, 1, None] / scales, axis=0))
        weight = np.maximum(0.0, upper**2 - lower**2) * (1 + ratio)**(2/5) / ratio**(6/5)
        keep = np.random.uniform(0.0, envelope, len(ratio)) < weight
        chirp_mass = np.sqrt(np.random.uniform(lower[keep]**2, upper[keep]**2))
        masses = (scales[:2, keep] * chirp_mass).T[:remaining]
        batches.append(masses)
        remaining -= len(masses)
    masses = np.concatenate(batches)
    params = dict(mass1=masses[:, 0], mass2=masses[:, 1])
    for name, bounds in (('spin1z', config['spin1z']), ('spin2z', config['spin2z']), ('eccentricity', config['eccentricity_at_20hz'])):
        params[name] = np.random.uniform(*bounds, size=size)
    return params


def load_engine(config):
    """Compile installed definitions only; exclude its CLI and unguarded loop."""
    import pycbc
    import pycbc.waveform, pycbc.filter, pycbc.types, pycbc.psd, pycbc.fft, pycbc.conversions
    from pycbc import transforms
    from pycbc.distributions import read_params_from_config
    from pycbc.distributions.utils import draw_samples_from_config, prior_from_config
    from scipy.stats import gaussian_kde
    root = Path(config['output_dir'])/'work'
    cp = pycbc.types.config.InterpolatingConfigParser()
    cp.read(str(root/'prior.ini'))
    variable_args, static_args = read_params_from_config(cp, prior_section='prior', vargs_section='variable_params', sargs_section='static_params')
    args = SimpleNamespace(input_config=str(root/'prior.ini'), approximant='SEOBNRv5EHM', tau0_cutoff_frequency=config['f_lower_hz'], enable_sigma_bound=False, tau0_threshold=None)
    names = {'Shrinker', 'TriangleBank', 'GenUniformWaveform', 'draw', 'cdraw'}
    source = ast.parse(Path(config['engine_path']).read_text())
    definitions = [node for node in source.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if len(definitions) != len(names):
        raise ValueError('Could not find the required PyCBC brute-bank definitions')
    engine_logger = logging.getLogger('pycbc.brute_bank')
    engine_logger.setLevel(logging.WARNING)
    logging.getLogger('pyseobnr').setLevel(logging.ERROR)
    namespace = dict(numpy=np, h5py=h5py, logging=engine_logger, pycbc=pycbc, transforms=transforms, gaussian_kde=gaussian_kde, draw_samples_from_config=draw_samples_from_config, variable_args=variable_args, static_args=static_args, waveform_transforms=None, dists_joint=prior_from_config(cp=cp), args=args, fdict={}, size=int(1/config['acceptance_fraction']))
    exec(compile(ast.Module(body=definitions, type_ignores=[]), config['engine_path'], 'exec'), namespace)
    return namespace


def _band_waveform(point, settings, band):
    """Production waveform cut to the analysis band, built in a worker process.

    The C-level temporaries of waveform generation fragment the heap of a
    long-lived process (~9 MB per stored template, outside Python's view).
    A recycled worker keeps that out of the placement process.
    """
    from .bank_utils import production_waveform
    full = production_waveform(point, settings)
    return np.array(np.asarray(full)[:band]), float(full.delta_f), float(full.epoch)


def _quiet_worker():
    logging.getLogger('pyseobnr').setLevel(logging.ERROR)


def place_shard(config, index, resume=False):
    from .bank_utils import (FIELDS, _stored_psd, production_waveform,
                             tau0_partitions, waveform_settings, write_parameter_bank)
    from pycbc.filter import match, sigmasq
    from pycbc.types import FrequencySeries
    from pycbc.conversions import tau0_from_mass1_mass2
    root = Path(config['output_dir'])/'work'
    shard = tau0_partitions(config)['shards'][index]
    path = root/f'shard_{index:04d}.hdf'
    settings = waveform_settings(config)
    fresh = not path.exists()
    engine = load_engine(config)
    noise = _stored_psd(config)
    # Matches use only [analysis_lower, f_upper]. Store waveforms in that band
    # (4x less memory than the f_final band) and pad back to the full length
    # only for matches near the threshold, so every decision is unchanged.
    band = int(np.ceil(settings['f_upper']/noise.delta_f)) + 1
    noise_band = noise[:band]
    lo, hi = int(np.ceil(settings['analysis_lower']/noise.delta_f)), band - 1
    weight = 1/np.sqrt(np.asarray(noise[lo:hi], float))
    import atexit
    import multiprocessing
    worker = multiprocessing.get_context('spawn').Pool(1, initializer=_quiet_worker, maxtasksperchild=200)
    atexit.register(worker.terminate)
    failure_types = {}
    class Generator:
        """Full-band overlap provider for installed TriangleBank.check_params."""
        fatal = None
        def generate(self, **params):
            point = [params[name] for name in FIELDS]
            try:
                # Only the band array crosses back: a full series (or a slice view,
                # or .copy()) keeps the full buffer and other cached data alive.
                data, delta_f, epoch = worker.apply(_band_waveform, (point, settings, band))
                hp = FrequencySeries(data, delta_f=delta_f, epoch=epoch)
                # The stock engine stores normalized waveforms. Its custom
                # views/IFFT are bypassed by full PyCBC match below.
                hp.s = float(sigmasq(hp, psd=noise_band, low_frequency_cutoff=settings['analysis_lower'], high_frequency_cutoff=settings['f_upper']))
                if not np.isfinite(hp.s) or hp.s <= 0:
                    raise ValueError('Nonfinite/empty in-band waveform norm')
                # Unit-norm whitened amplitude: sum(a*b) bounds the match.
                amplitude = np.abs(np.asarray(hp[lo:hi])) * weight
                hp.amplitude = (amplitude / np.linalg.norm(amplitude)).astype(np.float32)
                hp.params = {name:float(params[name]) for name in FIELDS}
                hp.params.update(approximant=settings['approximant'],spin1x=0.,spin1y=0.,spin2x=0.,spin2y=0.)
                hp.params['f_lower'] = settings['f_lower']
                hp.tau0 = float(tau0_from_mass1_mass2(point[0], point[1], settings['f_lower']))
                hp.tbin = 0
                return hp
            except Exception as error:
                kind=type(error).__name__
                state['waveform_failures'] += 1
                if kind not in failure_types:
                    traceback.print_exc(file=sys.stderr)
                failure_types[kind]=failure_types.get(kind,0)+1
                if 'buffer would crop' in str(error):
                    self.fatal = error
                raise
        def match(self, first, second, full_length=False):
            if full_length:
                first, second = first.copy(), second.copy()
                first.resize(len(noise)); second.resize(len(noise))
            psd = noise if full_length else noise_band
            return float(match(first, second, psd=psd, low_frequency_cutoff=settings['analysis_lower'], high_frequency_cutoff=settings['f_upper'], subsample_interpolation=True)[0])
    # Replace only membership pruning with exhaustive installed-provider matches.
    # Skip pairs whose amplitude bound (>= match) is below threshold; recheck
    # band-limited matches within 5e-4 of it at full time resolution.
    def full_membership(bank, hp):
        for other in reversed(bank.waveforms):
            if float(hp.amplitude @ other.amplitude) < hp.threshold - 1e-6:
                state['bound_skipped'] = state.get('bound_skipped', 0) + 1
                continue
            value = hp.gen.match(hp, other)
            state['matches'] = state.get('matches', 0) + 1
            if abs(value - hp.threshold) < 5e-4:
                value = hp.gen.match(hp, other, full_length=True)
                state['full_length_rechecks'] = state.get('full_length_rechecks', 0) + 1
            if value > hp.threshold:
                return True
        return False
    engine['TriangleBank'].__contains__ = full_membership
    bank = engine['TriangleBank']()
    engine['bank'] = bank
    gen = Generator()
    state = dict(shard=index, rounds=0, proposals=0, finished=False, convergence=False, waveform_failures=0)
    np.random.seed(shard['seed'])
    if path.exists():
        if not resume:
            raise ValueError(f'{path} exists; use --resume')
        with h5py.File(path, 'r') as handle:
            state = json.loads(handle.attrs['state'])
            if state['finished']:
                LOG.debug('Shard %d already finished, skipping', index)
                return path
            for row in range(len(handle['mass1'])):
                hp = gen.generate(**{key:(value[row].decode() if value.dtype.kind == 'S' else value[row]) for key,value in handle.items()})
                hp.gen, hp.threshold = gen, config['minimal_match']
                bank.insert(hp)  # preserve acceptance rows, do not re-place seeds
        rng = state['rng']
        np.random.set_state((rng[0], np.asarray(rng[1], dtype='uint32'), rng[2], rng[3], rng[4]))
    def checkpoint():
        rng = np.random.get_state()
        state['rng'] = [rng[0], rng[1].tolist(), rng[2], rng[3], rng[4]]
        state['templates'] = len(bank)
        if len(bank):
            params = {key:bank.key(key) for key in bank.keys()}
            params['f_lower'] = np.full(len(bank), settings['f_lower'])
        else:
            params = {key:np.array([], dtype=float) for key in (*FIELDS, 'f_lower')}
            params['approximant'] = np.array([], dtype='S16')
        write_parameter_bank(path, params, dict(state=json.dumps(state)))
    if fresh and config.get('seed_bank'):
        seed_path = Path(config['seed_bank'])
        with h5py.File(seed_path,'r') as source:
            if any(name not in source for name in (*FIELDS,'f_lower')):
                raise ValueError('Eccentric seeds require five physical fields plus explicit f_lower=20 Hz')
            count = len(source['mass1'])
            params = {name:(data.asstr()[:] if data.dtype.kind in ('S','O','U') else data[:]) for name,data in source.items() if isinstance(data,h5py.Dataset) and data.ndim == 1 and name not in ('template_id',)}
        if any(len(values) != count for values in params.values()):
            raise ValueError('Seed parameter datasets have different row counts')
        if not np.all(params['f_lower'] == settings['f_lower']):
            raise ValueError('Seed eccentricity/start frequency must be 20 Hz; no eccentricity-reference conversion is assumed')
        if 'approximant' in params and not np.all(params['approximant'] == settings['approximant']):
            raise ValueError('Seed approximants differ from configured SEOBNRv5EHM')
        if any(name in params and np.any(params[name] != 0) for name in ('spin1x','spin1y','spin2x','spin2y','rel_anomaly','inclination','coa_phase')):
            raise ValueError('Seed extrinsic/in-plane settings differ from the configured fixed waveform')
        points = np.column_stack([params[name] for name in FIELDS])
        if not np.isfinite(points).all():
            raise ValueError('Seed physical parameters must be finite')
        keep = points[:,0] >= points[:,1]
        bounds = (config['mass1_msun'], config['mass2_msun'], config['spin1z'],
                  config['spin2z'], config['eccentricity_at_20hz'])
        for column, (low, high) in enumerate(bounds):
            keep &= (points[:,column] >= low) & (points[:,column] <= high)
        total = points[:,:2].sum(axis=1)
        keep &= (total >= config['total_mass_msun'][0]) & (total <= config['total_mass_msun'][1])
        tau0 = tau0_from_mass1_mass2(points[:,0],points[:,1],settings['f_lower'])
        keep &= (tau0 > shard['interval'][0]) & (tau0 < shard['interval'][1])
        seen = set()
        for row in np.flatnonzero(keep):
            key = tuple(points[row])
            if key in seen:
                continue
            seed = {name:values[row] for name,values in params.items()}
            seed['approximant'] = settings['approximant']
            hp = gen.generate(**seed)
            hp.gen,hp.threshold = gen,config['minimal_match']
            bank.insert(hp)  # retain accepted seeds; no overlap-based removal
            seen.add(key)
        state['seed_templates_added'] = len(bank)
        state['seed_rows_outside_shard_or_domain'] = int(count-np.count_nonzero(keep))
        LOG.debug('Shard %d restored %d eccentric seed templates',index,len(bank))
        checkpoint()
    start = time.perf_counter()
    # Preserve the existing 11-round warm-up; uniform acceptance ends placement.
    # Scheduler wall time bounds each attempt, with every batch checkpointed.
    while not state['finished']:
        # Reuse PyCBC's local KDE proposals; uniform draws target this shard.
        kind = 'kde' if len(bank) > 10 and state['rounds'] % 2 else 'uniform'
        if kind == 'kde':
            try:
                params = engine['cdraw'](kind, *shard['interval'])
            except np.linalg.LinAlgError:
                params = None
            if params is None or len(next(iter(params.values()))) < engine['size']:
                kind = 'uniform'
        if kind == 'uniform':
            params = draw_uniform_in_shard(config, shard['interval'], engine['size'])
            params.update({key:np.full(engine['size'], value) for key,value in (engine['static_args'] or {}).items()})
            params['approximant'] = np.full(engine['size'], engine['args'].approximant)
        params = {key:values[:engine['size']] for key,values in params.items()}
        count = engine['size']
        engine['bank'], fraction = bank.check_params(gen, params, config['minimal_match'])
        if gen.fatal is not None:
            checkpoint()
            raise gen.fatal
        state['rounds'] += 1
        state['proposals'] += count
        state['last_acceptance_fraction'] = fraction
        state['convergence'] = kind == 'uniform' and state['rounds'] >= 11 and fraction <= config['acceptance_fraction']
        state['finished'] = state['convergence']
        state['elapsed_seconds'] = state.get('elapsed_seconds',0.) + time.perf_counter()-start
        start = time.perf_counter()
        checkpoint()
    LOG.debug('Shard %d finished: %d templates, %d proposals, %d waveform failures; no global coverage claim', index, len(bank), state['proposals'], state['waveform_failures'])
    return path
