'use strict';

const $ = (id) => document.getElementById(id);

const editors = {config: $('config'), material: $('material')};
const defaults = {config: editors.config.value, material: editors.material.value};
const runButton = $('run');
const holdBox = $('hold');
const clearButton = $('clear');
const statusBox = $('status');
const results = document.querySelector('.results');

const MAX_HELD = 5;
let busy = false;
let runCount = 0;
let history = [];  // spectra of earlier runs, overlaid while "hold" is checked

/* --------------------------------- tabs ---------------------------------- */

const tabs = Array.from(document.querySelectorAll('[role="tab"]'));

function selectTab(tab) {
    for (const other of tabs) {
        const selected = other === tab;
        other.setAttribute('aria-selected', String(selected));
        other.tabIndex = selected ? 0 : -1;
        $(other.getAttribute('aria-controls')).hidden = !selected;
    }
}

tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (event) => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        const next = tabs[(index + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
        selectTab(next);
        next.focus();
    });
});

/* --------------------------------- theme --------------------------------- */

function currentTheme() {
    const explicit = document.documentElement.dataset.theme;
    if (explicit) return explicit;
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

$('theme-toggle').addEventListener('click', () => {
    const theme = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try {
        localStorage.setItem('pysbe-theme', theme);
    } catch (e) {
        // the choice is simply not remembered
    }
    stylePlots();
});

matchMedia('(prefers-color-scheme: dark)').addEventListener('change', stylePlots);

/** Restyles text, axes and grids of all Bokeh plots to the page theme. */
function stylePlots() {
    if (!window.Bokeh) return;
    const css = getComputedStyle(document.documentElement);
    const color = (name) => css.getPropertyValue(name).trim();
    const text = color('--plot-text');
    const axis = color('--plot-axis');
    const grid = color('--plot-grid');
    const panel = color('--panel');

    for (const doc of Bokeh.documents) {
        for (const model of doc.all_models) {
            const type = model.type || '';
            const update = {};
            const set = (key, value) => {
                if (key in model) update[key] = value;
            };
            set('axis_label_text_color', text);
            set('major_label_text_color', text);
            set('title_text_color', text);
            set('axis_line_color', axis);
            set('major_tick_line_color', axis);
            if (type.endsWith('Grid')) set('grid_line_color', grid);
            if (type.endsWith('Legend')) {
                set('label_text_color', text);
                set('background_fill_color', panel);
            }
            if (type.endsWith('Span')) set('line_color', axis);
            if (type.endsWith('Label')) set('text_color', text);
            if (Object.keys(update).length) model.setv(update);
        }
    }
}

/* -------------------------------- running -------------------------------- */

function setStatus(message, kind = '') {
    statusBox.textContent = message;
    statusBox.className = 'status' + (kind ? ' ' + kind : '');
}

function setBusy(state) {
    busy = state;
    runButton.disabled = state;
    runButton.classList.toggle('busy', state);
    runButton.querySelector('.label').textContent = state ? 'Running…' : 'Run simulation';
    results.classList.toggle('loading', state);
}

const format = (value, digits) => Number(value).toFixed(digits);

function showSummary(summary) {
    $('stat-gap').innerHTML = `${format(summary.band_gap, 4)}<small>eV</small>`;
    $('stat-rydberg').innerHTML = `${format(summary.rydberg, 2)}<small>meV</small>`;
    $('stat-bohr').innerHTML = `${format(summary.bohr_radius, 1)}<small>nm</small>`;
    const shift = summary.peak_shift;
    $('stat-peak').innerHTML = summary.peak_at_edge
        ? '—<small>none in window</small>'
        : `${format(summary.peak, 4)}<small>eV · ${shift >= 0 ? '+' : '−'}${format(Math.abs(shift), 1)} meV</small>`;
    $('stat-time').innerHTML = `${format(summary.elapsed, 1)}<small>s</small>`;
}

async function embed(item, id) {
    const target = $(id);
    target.replaceChildren();
    await Bokeh.embed.embed_item(item, id);
}

async function run() {
    if (busy) return;
    setBusy(true);
    setStatus('Solving the Bloch equations…');

    try {
        let response;
        try {
            response = await fetch('/api/run', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    config: editors.config.value,
                    material: editors.material.value,
                    held: holdBox.checked ? history : [],
                }),
            });
        } catch (e) {
            throw new Error('Could not reach the server. Is "python -m apps.app" still running?');
        }

        let body;
        try {
            body = await response.json();
        } catch (e) {
            throw new Error(`Server error (${response.status})`);
        }
        if (!response.ok) throw new Error(body.error || `Server error (${response.status})`);

        runCount += 1;
        const {figures, summary, curve} = body;
        await Promise.all([
            embed(figures.spectrum, 'plot-spectrum'),
            embed(figures.time, 'plot-time'),
            embed(figures.polarization, 'plot-polarization'),
            embed(figures.density, 'plot-density'),
        ]);
        stylePlots();
        showSummary(summary);

        const description = `${summary.dim}D · Coulomb ${summary.coulomb ? 'on' : 'off'}`;
        $('meta-spectrum').textContent = `Run ${runCount} · ${description}`;

        const entry = {label: `Run ${runCount} (${description})`, ...curve};
        history = holdBox.checked ? [...history, entry].slice(-MAX_HELD) : [entry];
        clearButton.hidden = !holdBox.checked;

        setStatus(`Finished in ${format(summary.elapsed, 1)} s.`, 'ok');
    } catch (error) {
        setStatus(error.message, 'error');
    } finally {
        setBusy(false);
    }
}

runButton.addEventListener('click', run);

for (const editor of Object.values(editors)) {
    editor.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
            event.preventDefault();
            run();
        }
    });
}

$('reset').addEventListener('click', () => {
    editors.config.value = defaults.config;
    editors.material.value = defaults.material;
    setStatus('Default parameters restored.');
});

holdBox.addEventListener('change', () => {
    if (!holdBox.checked) history = history.slice(-1);
    clearButton.hidden = !holdBox.checked;
});

clearButton.addEventListener('click', () => {
    history = [];
    setStatus('Overlays cleared; the next run starts a new comparison.');
});

run();
