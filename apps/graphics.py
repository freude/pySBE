"""
Bokeh figures of the web interface.

Text, axis and grid colors are left neutral here; the page restyles them to
match its light or dark theme.
"""
import numpy as np
from bokeh.layouts import column
from bokeh.models import (BasicTicker, ColorBar, HoverTool, Label, LinearColorMapper,
                          PrintfTickFormatter, Range1d, Span)
from bokeh.palettes import RdBu11, Viridis256
from bokeh.plotting import figure

ACCENT = '#3b82f6'
SECOND = '#f59e0b'
HELD_COLORS = ('#94a3b8', '#10b981', '#ec4899', '#8b5cf6', '#f97316')
TOOLS = 'pan,box_zoom,wheel_zoom,reset,save'


def _figure(**kwargs):

    fig = figure(tools=TOOLS, toolbar_location='above', sizing_mode='stretch_width', **kwargs)
    fig.toolbar.logo = None
    fig.toolbar.autohide = True
    fig.background_fill_color = None
    fig.border_fill_color = None
    fig.outline_line_color = None
    fig.min_border_left = 56
    fig.axis.axis_label_text_font_style = 'normal'
    fig.axis.axis_label_text_font_size = '12px'
    fig.axis.major_label_text_font_size = '11px'
    fig.axis.minor_tick_line_color = None
    fig.grid.grid_line_alpha = 0.6
    return fig


def _legend(fig):

    fig.legend.location = 'top_left'
    fig.legend.click_policy = 'hide'
    fig.legend.background_fill_alpha = 0.85
    fig.legend.border_line_color = None
    fig.legend.label_text_font_size = '11px'


def _time_window(t, *signals, threshold=1e-2):
    """Time interval in which any of the normalized signals is noticeable"""

    active = np.zeros(t.shape, dtype=bool)
    for signal in signals:
        active |= np.abs(signal) > threshold * np.max(np.abs(signal))

    if not np.any(active):
        return t[0], t[-1]

    first, last = t[np.argmax(active)], t[len(t) - 1 - np.argmax(active[::-1])]
    margin = 0.15 * (last - first) + 2 * (t[1] - t[0])
    return max(t[0], first - margin), min(t[-1], last + margin)


def spectrum_figure(energy, spectrum, e_gap, held):

    fig = _figure(height=360, x_axis_label='Photon energy (eV)', y_axis_label='Absorption (normalized)')

    for color, curve in zip(HELD_COLORS, held):
        fig.line(curve['energy'], curve['absorption'], line_color=color, line_width=1.5,
                 line_dash='dashed', legend_label=curve['label'] or 'previous run')

    legend = {'legend_label': 'this run'} if held else {}
    current = fig.line(energy, spectrum, line_color=ACCENT, line_width=2.2, **legend)

    fig.add_layout(Span(location=e_gap, dimension='height', line_dash='dotted', line_width=1.2,
                        line_color='#9aa1ab'))
    fig.add_layout(Label(x=e_gap, y=0, y_units='screen', x_offset=4, y_offset=6, text='Eg',
                         text_font_size='11px', text_color='#9aa1ab'))

    fig.add_tools(HoverTool(renderers=[current], mode='vline',
                            tooltips=[('E', '@x{0.0000} eV'), ('α', '@y{0.000}')]))
    fig.x_range = Range1d(float(energy[0]), float(energy[-1]))

    if held:
        _legend(fig)

    return fig


def time_figure(t, real_sig, imag_sig, real_pol, imag_pol):

    t_lo, t_hi = _time_window(t, real_sig + 1j * imag_sig, real_pol + 1j * imag_pol)
    x_range = Range1d(t_lo, t_hi)

    pump = _figure(height=170, x_range=x_range, y_axis_label='Pump (norm.)')
    if np.any(imag_sig):
        # shade the envelope of a pulse with a carrier frequency
        envelope = np.abs(real_sig + 1j * imag_sig)
        pump.varea(t, -envelope, envelope, fill_color=SECOND, fill_alpha=0.15)
    pump.line(t, real_sig, line_color=SECOND, line_width=1.8)
    pump.xaxis.major_label_text_font_size = '0px'

    pol = _figure(height=200, x_range=x_range, x_axis_label='Time (ps)', y_axis_label='P(t) (norm.)')
    pol.line(t, real_pol, line_color=ACCENT, line_width=1.8, legend_label='Re P')
    pol.line(t, imag_pol, line_color=ACCENT, line_width=1.5, line_dash='dashed', legend_label='Im P')
    _legend(pol)
    pol.legend.location = 'top_right'

    return column(pump, pol, sizing_mode='stretch_width')


def map_figure(values, t, k_max, title, diverging=False):

    if diverging:
        bound = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
        mapper = LinearColorMapper(palette=RdBu11[::-1], low=-bound, high=bound)
    else:
        low, high = float(np.min(values)), float(np.max(values))
        mapper = LinearColorMapper(palette=Viridis256, low=low, high=max(high, low + np.finfo(float).tiny))

    t_lo, t_hi = _time_window(t, np.max(np.abs(values), axis=1), threshold=2e-2)

    fig = _figure(height=300, x_axis_label='Wave vector (nm⁻¹)', y_axis_label='Time (ps)',
                  x_range=Range1d(0, k_max), y_range=Range1d(t_lo, t_hi))
    fig.grid.visible = False
    image = fig.image(image=[values], x=0, y=t[0], dw=k_max, dh=t[-1] - t[0] + (t[1] - t[0]),
                      color_mapper=mapper)
    fig.add_tools(HoverTool(renderers=[image],
                            tooltips=[('k', '$x{0.000} nm⁻¹'), ('t', '$y{0.000} ps'), (title, '@image{0.00e}')]))

    color_bar = ColorBar(color_mapper=mapper, ticker=BasicTicker(desired_num_ticks=5),
                         formatter=PrintfTickFormatter(format='%.1e'), width=10,
                         background_fill_color=None, major_label_text_font_size='10px')
    fig.add_layout(color_bar, 'right')

    return fig


def make_figures(energy, spectrum, e_gap, held, data):
    """
    Figures of one run

    :param energy:    photon energies in eV
    :param spectrum:  normalized absorption spectrum
    :param e_gap:     band gap in eV
    :param held:      earlier spectra to overlay, dicts with label, energy and absorption
    :param data:      time-domain data returned by absorption()
    :return:          dictionary of Bokeh models
    """

    t, _, k_max, _, real_sig, imag_sig, real_pol, imag_pol, pp, ne_k, _ = data
    # the maps hold every step-th time sample
    t_maps = t[::len(t) // pp.shape[0]][:pp.shape[0]]

    return {
        'spectrum': spectrum_figure(energy, spectrum, e_gap, held),
        'time': time_figure(t, real_sig, imag_sig, real_pol, imag_pol),
        'polarization': map_figure(pp, t_maps, k_max, 'Re p', diverging=True),
        'density': map_figure(ne_k - ne_k[0], t_maps, k_max, 'Δn'),
    }
