"""
Web interface for absorption spectra of two parabolic bands.

Start it with ``python -m apps.app`` (or ``pysbe-app`` once installed) and
open http://127.0.0.1:5000. The page sends the simulation and material
parameters as YAML to ``/api/run`` and renders the returned Bokeh figures.
"""
import argparse
import logging
import threading
import time
import webbrowser

import numpy as np
import yaml
from bokeh.embed import json_item
from bokeh.resources import INLINE
from flask import Flask, jsonify, render_template, request

import sbe.constants as const
from sbe.semiconductors import BandStructure2D, BandStructure3D, SemicondYAML
from scripts.absorption_gaas import absorption
from apps.graphics import make_figures

DEFAULT_CONFIG = """# --- model ---
dim: 3            # 3 bulk, 2 quantum well
coulomb: true     # excitonic effects
damp: 0.003       # dephasing, eV
tempr: 1          # temperature, K

# --- k grid ---
l_k: 300          # number of k points
k_max: 1.0e+9     # cutoff, 1/m

# --- spectrum ---
l_f: 2000         # number of points
f_min: 1.45       # lower limit, eV
f_max: 1.60       # upper limit, eV

# --- pump pulse ---
pulse_width: 5.0  # fs
pulse_delay: 100  # in pulse widths
pulse_amp: 5e-5   # amplitude
e_phot: 0         # carrier, in band gaps
"""

DEFAULT_MATERIAL = """# GaAs, Vurgaftman et al. (2001)

# --- band structure ---
Eg: 1.519         # band gap at 0 K, eV
Eso: -0.341       # spin-orbit split-off, eV
gamma1: 6.98      # Luttinger parameters
gamma2: 2.06
gamma3: 2.93
me: 0.0665        # electron mass, m0
mso: 0.172        # split-off hole mass, m0

# --- dielectric ---
eps: 12.93        # dielectric constant
n_reff: 3.61      # refractive index

# --- Varshni law ---
alpha: 0.605      # meV/K
betha: 204        # K
"""

# simulation parameters: name -> (type, lower bound, upper bound)
CONFIG_PARAMS = {
    'damp': (float, 1e-6, 1.0),
    'tempr': (float, 1e-3, 2000.0),
    'l_k': (int, 16, 600),
    'k_max': (float, 1e7, 1e11),
    'l_f': (int, 10, 5000),
    'f_min': (float, 0.0, 20.0),
    'f_max': (float, 0.0, 20.0),
    'pulse_width': (float, 0.01, 1e4),
    'pulse_delay': (float, 0.0, 1e4),
    'pulse_amp': (float, 0.0, 1e10),
    'e_phot': (float, -10.0, 10.0),
}

MATERIAL_PARAMS = ('Eg', 'Eso', 'gamma1', 'gamma2', 'gamma3', 'me', 'mso',
                   'eps', 'n_reff', 'alpha', 'betha')

MAX_HELD_CURVES = 5

app = Flask(__name__)
# Bokeh documents define each model where it first appears and refer to it by
# id afterwards, so the key order of json_item() output must be preserved.
app.json.sort_keys = False
_run_lock = threading.Lock()


class InputError(ValueError):
    """Invalid user input, reported back to the page."""


def _parse_yaml(text, name):

    try:
        data = yaml.safe_load(text or '') or {}
    except yaml.YAMLError as exc:
        raise InputError('{}: {}'.format(name, exc))

    if not isinstance(data, dict):
        raise InputError('{} must be a list of "key: value" lines'.format(name))

    return data


def _number(value, key, kind=float):

    if isinstance(value, bool):
        raise InputError('{} must be a number'.format(key))

    try:
        # YAML reads exponents without a dot, such as 5e-5, as strings
        number = float(value)
    except (TypeError, ValueError):
        raise InputError('{} must be a number, got "{}"'.format(key, value))

    if kind is int:
        if number != int(number):
            raise InputError('{} must be an integer'.format(key))
        number = int(number)

    return number


def parse_inputs(config_text, material_text):
    """
    Validates the YAML inputs of the page

    :param config_text:    simulation parameters
    :param material_text:  material parameters
    :return:               keyword arguments of absorption(), material
                           parameters, dimensionality and Coulomb switch
    """

    config = _parse_yaml(config_text, 'Simulation')
    material = _parse_yaml(material_text, 'Material')

    unknown = sorted(set(config) - set(CONFIG_PARAMS) - {'dim', 'coulomb'})
    if unknown:
        raise InputError('Unknown simulation parameter: ' + ', '.join(unknown))

    unknown = sorted(set(material) - set(MATERIAL_PARAMS))
    if unknown:
        raise InputError('Unknown material parameter: ' + ', '.join(unknown))

    params = {}
    for key, (kind, low, high) in CONFIG_PARAMS.items():
        if key not in config:
            raise InputError('Missing simulation parameter: ' + key)
        value = _number(config[key], key, kind)
        if not low <= value <= high:
            raise InputError('{} must be between {:g} and {:g}'.format(key, low, high))
        params[key] = value

    if params['f_min'] >= params['f_max']:
        raise InputError('f_min must be smaller than f_max')

    dim = _number(config.get('dim', 3), 'dim', int)
    if dim not in (2, 3):
        raise InputError('dim must be 2 or 3')

    coulomb = config.get('coulomb', True)
    if not isinstance(coulomb, bool):
        raise InputError('coulomb must be true or false')

    mat_params = {key: _number(value, key) for key, value in material.items()}

    return params, mat_params, dim, coulomb


def _held_curves(held):

    curves = []
    for item in (held or [])[-MAX_HELD_CURVES:]:
        try:
            energy = np.asarray(item['energy'], dtype=float)
            absorb = np.asarray(item['absorption'], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if energy.shape == absorb.shape and energy.ndim == 1:
            curves.append({'label': str(item.get('label', ''))[:40], 'energy': energy, 'absorption': absorb})

    return curves


@app.route('/')
def index():
    return render_template('index.html', config=DEFAULT_CONFIG, material=DEFAULT_MATERIAL,
                           bokeh_js=INLINE.render_js())


@app.post('/api/run')
def run():

    payload = request.get_json(silent=True) or {}

    try:
        params, mat_params, dim, coulomb = parse_inputs(payload.get('config'), payload.get('material'))
    except InputError as exc:
        return jsonify(error=str(exc)), 400

    if not _run_lock.acquire(blocking=False):
        return jsonify(error='A simulation is already running.'), 409

    try:
        start = time.perf_counter()
        mat = SemicondYAML(tempr=params['tempr'], **mat_params)
        band_structure = BandStructure3D if dim == 3 else BandStructure2D
        energy, spectrum, data = absorption(band_structure(material=mat), cc=coulomb, verbosity=False, **params)
        elapsed = time.perf_counter() - start

        spectrum = np.nan_to_num(spectrum)
        spectrum = spectrum / max(np.max(np.abs(spectrum)), np.finfo(float).tiny)
        e_gap = mat.Eg / const.e

        figures = make_figures(energy, spectrum, e_gap, _held_curves(payload.get('held')), data)
    except Exception as exc:
        logging.exception('Simulation failed')
        return jsonify(error='Simulation failed: {}'.format(exc)), 500
    finally:
        _run_lock.release()

    rydberg = const.h ** 2 / (2 * mat.mr * mat.a_0 ** 2) / const.e
    peak = float(energy[np.argmax(spectrum)])

    return jsonify(
        figures={name: json_item(fig) for name, fig in figures.items()},
        summary={
            'band_gap': e_gap,
            'rydberg': rydberg * 1e3,
            'bohr_radius': mat.a_0 * 1e9,
            'peak': peak,
            'peak_shift': (peak - e_gap) * 1e3,
            # a maximum on the window boundary is not a resonance
            'peak_at_edge': bool(np.argmax(spectrum) in (0, len(spectrum) - 1)),
            'elapsed': elapsed,
            'dim': dim,
            'coulomb': coulomb,
        },
        curve={'energy': energy.tolist(), 'absorption': spectrum.tolist()},
    )


def main():

    parser = argparse.ArgumentParser(description='pySBE web interface')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--no-browser', action='store_true', help='do not open a browser window')
    args = parser.parse_args()

    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, ['http://{}:{}/'.format(args.host, args.port)]).start()

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == '__main__':
    main()
