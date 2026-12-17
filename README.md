# pySBE

Python library providing solver for the semiconductor Bloch equations [1,2].

Below is an axample of the absorption spectrum computed for the bulk GaAs at T=10 K using the library.

<img src="https://user-images.githubusercontent.com/4588093/66798142-d454d280-ef58-11e9-8a61-f6a585f7eab1.png" width="300">

## Installation

The Fortran kernels are compiled with f2py during installation, so a Fortran compiler (e.g. `gfortran`) must be on the `PATH`.

```bash
pip install .
```

The kernels are parallelized with OpenMP when the compiler supports it; set the number of threads with `OMP_NUM_THREADS`. Grids with fewer than 256 k points run serially, since there the thread synchronization costs more than it saves. To build without OpenMP:

```bash
pip install . -Csetup-args=-Dopenmp=disabled
```

Add the `app` extra to install the dependencies of the web interface:

```bash
pip install ".[app]"
```

For an editable install, install the build requirements first and disable build isolation:

```bash
pip install meson-python meson ninja numpy
pip install --no-build-isolation -e .
```

## References

1. Koch S.W., Chow W.W., Semiconductor-Laser Fundamentals: Physics of the Gain Materials, Springer (1999)
2. Haug H., Koch S.W., Quantum Theory of the Optical and Electronic Properties of Semiconductors, World Scientific (2009)
