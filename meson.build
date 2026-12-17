project(
  'pySBE',
  'c', 'fortran',
  version: '1.0.0',
  license: 'MIT',
  meson_version: '>=1.1.0',
)

py = import('python').find_installation(pure: false)
py_dep = py.dependency()

incdir_numpy = run_command(py,
  ['-c', 'import numpy; print(numpy.get_include())'],
  check: true,
).stdout().strip()

incdir_f2py = run_command(py,
  ['-c', 'import numpy.f2py; print(numpy.f2py.get_include())'],
  check: true,
).stdout().strip()

inc_np = include_directories(incdir_numpy, incdir_f2py)
fortranobject_c = incdir_f2py / 'fortranobject.c'

# ------------------ f2py extensions (installed as sbe.<name>) ------------------

foreach name : ['P_loop', 'fft_loop', 'oscillators']
  f90 = 'src' / name + '.f90'

  wrappers = custom_target(name + '_f2py',
    input: f90,
    output: [name + 'module.c', name + '-f2pywrappers.f'],
    command: [py, '-m', 'numpy.f2py', '@INPUT@', '-m', name, '--lower',
              '--build-dir', '@OUTDIR@'],
  )

  py.extension_module(name,
    [f90, wrappers, fortranobject_c],
    include_directories: inc_np,
    dependencies: py_dep,
    install: true,
    subdir: 'sbe',
  )
endforeach

# ----------------------------- pure Python sources -----------------------------

py.install_sources(
  [
    'sbe/__init__.py',
    'sbe/Pol_FFT_f2py.py',
    'sbe/absorption_spectrum_f2py.py',
    'sbe/absorption_spectrum_vec.py',
    'sbe/abstract_interfaces.py',
    'sbe/aux_functions.py',
    'sbe/c.py',
    'sbe/constants.py',
    'sbe/int_matrix.py',
    'sbe/oscillators_ensamble.py',
    'sbe/polarization.py',
    'sbe/polarization_f2py.py',
    'sbe/polarization_vec.py',
    'sbe/semiconductors.py',
    'sbe/stationary.py',
  ],
  subdir: 'sbe',
)

py.install_sources(
  [
    'scripts/__init__.py',
    'scripts/absorption_gaas.py',
    'scripts/absorption_graphene.py',
    'scripts/absorption_spectrum_f2py.py',
    'scripts/test.py',
  ],
  subdir: 'scripts',
)

py.install_sources(
  ['apps/__init__.py', 'apps/app.py', 'apps/graphics.py'],
  subdir: 'apps',
)

install_subdir('apps/templates', install_dir: py.get_install_dir() / 'apps')
install_subdir('apps/static', install_dir: py.get_install_dir() / 'apps')
