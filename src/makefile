PYTHON ?= python3
F2PY = $(PYTHON) -m numpy.f2py

compile :
	rm -f *.so
	rm -f ../sbe/*.so
	$(F2PY) -c P_loop.f90 -m P_loop
	$(F2PY) -c fft_loop.f90 -m fft_loop
	$(F2PY) -c oscillators.f90 -m oscillators
	cp *.so ../sbe/
clean: 
	rm -f *.so
	rm -f ../sbe/*.so

