! Created by  on 6/2/21.
subroutine oscillators(t, l_t, k, l_k, omega, ne, nh, mu, damp, V, pulse_d, pulse_w, pulse_a, e_phot, p, pp, ne_k, nh_k)

    ! Ensemble of coupled two-level oscillators driven by a Gaussian pulse.
    ! The time loop is serial; the loops over k at a fixed time step are
    ! parallelized with OpenMP when compiled with -fopenmp.
    implicit none

    ! --------------- input variables -----------------
    integer, parameter :: dp = 8
    integer, parameter :: dim = 3                         ! dimensions
    integer, intent(in) :: l_t, l_k                    ! number of points
    real(dp), intent(in) :: t(l_t)                     ! time array
    real(dp), intent(in) :: k(l_k)                     ! wave vector array
    real(dp), intent(in) :: omega(l_k)                 ! frequencies
    real(dp), intent(in) :: ne(l_k), nh(l_k)           ! distribution functions
    complex(dp), intent(in) :: mu(l_k)                 ! dipole matrix elements
    real(dp), intent(in) :: damp                       ! damping
    real(dp), intent(in) :: V(l_k, l_k)                ! interaction Matrix
    real(dp), intent(in) :: pulse_d, pulse_w, pulse_a  ! external pulse parameters
    real(dp), intent(in) :: e_phot                     ! external pulse parameters

    ! --------------- output variables -----------------
    complex(dp), intent(out) :: pp(l_t, l_k)
    complex(dp), intent(out) :: p(l_t)
    real(dp), intent(out) :: ne_k(l_t, l_k)
    real(dp), intent(out) :: nh_k(l_t, l_k)

    !f2py intent(in) t, k, omega, ne, nh, mu, damp, V, pulse_d, pulse_w, pulse_a, e_phot
    !f2py intent(out) p, pp, ne_k, nh_k
    !f2py depend(l_t) t, p
    !f2py depend(l_k) k, omega, ne, nh, mu, V
    !f2py depend(l_t, l_k) pp, ne_k, nh_k

    ! --------------- local variables -----------------

    real(dp), parameter :: h = 1.054e-34_dp
    real(dp), parameter :: pi = 3.141592653589793_dp
    complex(dp), parameter :: j_cmplx = (0.0_dp, -1.0_dp)

    real(dp) :: stk                                    ! step of wave-vector array
    real(dp) :: stt                                    ! step of time array
    integer :: j1, j2, jj                              ! indices
    ! integration temporary quantities
    integer, parameter :: omp_min_lk = 256             ! smallest k grid that runs in parallel
    complex(dp) :: kk1, kk2, kk3, kk4, A_j1
    real(dp) :: mm1, mm2, mm3, mm4, dn
    complex(dp) :: Ef1, Ef2, Ef4
    complex(dp) :: f1, f2, f4
    real(dp) :: weight

    if (size(k) == 1) then
        stk = 1.0_dp
    else
        stk = k(3) - k(2)
    end if

    stt = t(3) - t(2)

    ! initial conditions
    pp = (0.0_dp, 0.0_dp)
    p = (0.0_dp, 0.0_dp)

    do j1 = 1, l_k
        ne_k(1, j1) = ne(j1)
        nh_k(1, j1) = nh(j1)
    end do

    select case (dim)
    case (1)
        weight = 1.0_dp / pi
    case (2)
        weight = 1.0_dp / (2.0_dp * pi)
    case (3)
        weight = 1.0_dp / (2.0_dp * pi ** 2)
    case default
        weight = 0.0_dp
    end select

    ! The threads are started once for the whole time loop and synchronized
    ! only at the end of every time step (see P_loop.f90).

    !$omp parallel if(l_k >= omp_min_lk) &
    !$omp private(j2, jj, A_j1, Ef1, Ef2, Ef4, kk1, kk2, kk3, kk4, mm1, mm2, mm3, mm4, dn, f1, f2, f4)
    do j2 = 2, l_t

        !-------------------- external field ---------------------

        Ef1 = pulse_a * Exp(-((t(j2 - 1) - pulse_d) ** 2) / (2.0_dp * pulse_w ** 2)) * &
                Exp(j_cmplx * e_phot * t(j2 - 1))
        Ef2 = pulse_a * Exp(-((t(j2 - 1) + stt / 2.0_dp - pulse_d) ** 2) / (2.0_dp * pulse_w ** 2)) * &
                Exp(j_cmplx * e_phot * (t(j2 - 1) + stt / 2.0_dp))
        Ef4 = pulse_a * Exp(-((t(j2 - 1) + stt - pulse_d) ** 2) / (2.0_dp * pulse_w ** 2)) * &
                Exp(j_cmplx * e_phot * (t(j2 - 1) + stt))

        !$omp do schedule(static)
        do j1 = 1, l_k

            !-------------------- Coulomb term -----------------------

            A_j1 = (0.0_dp, 0.0_dp)
            do jj = 1, l_k
                A_j1 = A_j1 + V(j1, jj) * pp(j2 - 1, jj)
            end do
            A_j1 = A_j1 * stk

            f1 = mu(j1) * Ef1 + A_j1
            f2 = mu(j1) * Ef2 + A_j1
            f4 = mu(j1) * Ef4 + A_j1

            !---------------  Runge-Kutta expressions ----------------
            ! Electrons and holes obey the same equation, so the hole
            ! increments reuse the electron ones.

            kk1 = j_cmplx * omega(j1) * pp(j2 - 1, j1) &
                    + j_cmplx * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) - 1.0_dp) * f1 / h &
                    - damp * pp(j2 - 1, j1)
            mm1 = 2.0_dp * aimag(pp(j2 - 1, j1) * conjg(f1 / h))

            kk2 = j_cmplx * omega(j1) * (pp(j2 - 1, j1) + stt * kk1 / 2.0_dp) &
                    + j_cmplx * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + stt * mm1 - 1.0_dp) * f2 / h &
                    - damp * (pp(j2 - 1, j1) + stt * kk1 / 2.0_dp)
            mm2 = 2.0_dp * aimag((pp(j2 - 1, j1) + stt * kk1 / 2.0_dp) * conjg(f2 / h))

            kk3 = j_cmplx * omega(j1) * (pp(j2 - 1, j1) + stt * kk2 / 2.0_dp) &
                    + j_cmplx * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + stt * mm2 - 1.0_dp) * f2 / h &
                    - damp * (pp(j2 - 1, j1) + stt * kk2 / 2.0_dp)
            mm3 = 2.0_dp * aimag((pp(j2 - 1, j1) + stt * kk2 / 2.0_dp) * conjg(f2 / h))

            kk4 = j_cmplx * omega(j1) * (pp(j2 - 1, j1) + stt * kk3) &
                    + j_cmplx * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + 2.0_dp * stt * mm3 - 1.0_dp) * f4 / h &
                    - damp * (pp(j2 - 1, j1) + stt * kk3)
            mm4 = 2.0_dp * aimag((pp(j2 - 1, j1) + stt * kk3) * conjg(f4 / h))

            !-------------------  polarization -----------------------

            pp(j2, j1) = pp(j2 - 1, j1) + (stt / 6.0_dp) * (kk1 + 2.0_dp * kk2 + 2.0_dp * kk3 + kk4)

            !------------------- electron and hole densities ---------

            dn = (stt / 6.0_dp) * (mm1 + 2.0_dp * mm2 + 2.0_dp * mm3 + mm4)
            ne_k(j2, j1) = ne_k(j2 - 1, j1) + dn
            nh_k(j2, j1) = nh_k(j2 - 1, j1) + dn

        end do
        !$omp end do

    end do
    !$omp end parallel

    !------------------ macroscopic polarization -------------

    !$omp parallel do if(l_k >= omp_min_lk) private(j1) schedule(static)
    do j2 = 2, l_t
        do j1 = 1, l_k
            p(j2) = p(j2) + weight * k(j1) ** (dim - 1) * mu(j1) * pp(j2, j1) * stk
        end do
    end do
    !$omp end parallel do

    return
end Subroutine oscillators


subroutine polarization(t, l_t, k, l_k, omega, ne, nh, mu, damp, V, pulse_d, pulse_w, pulse_a, e_phot, p)
    implicit none

    ! --------------- input variables -----------------
    integer, parameter :: dp = 8

    integer, intent(in) :: l_t, l_k                    ! number of points
    real(dp), intent(in) :: t(l_t)                     ! time array
    real(dp), intent(in) :: k(l_k)                     ! wave vector array
    real(dp), intent(in) :: omega(l_k)                 ! frequencies
    real(dp), intent(in) :: ne(l_k), nh(l_k)           ! distribution functions
    complex(dp), intent(in) :: mu(l_k)                 ! dipole matrix elements
    real(dp), intent(in) :: damp                       ! damping
    real(dp), intent(in) :: V(l_k, l_k)                ! interaction Matrix
    real(dp), intent(in) :: pulse_d, pulse_w, pulse_a  ! external pulse parameters
    real(dp), intent(in) :: e_phot                     ! external pulse parameters

    ! --------------- output variables -----------------
    complex(dp), intent(out) :: p(l_t)

    ! ---------------- local variables -----------------
    complex(dp) :: pp(l_t, l_k)
    real(dp) :: ne_k(l_t, l_k)
    real(dp) :: nh_k(l_t, l_k)

    !f2py intent(in) t, k, omega, ne, nh, mu, damp, V, pulse_d, pulse_w, pulse_a, e_phot
    !f2py intent(out) p
    !f2py depend(l_t) t, p
    !f2py depend(l_k) k, omega, ne, nh, mu, V

    call oscillators(t, l_t, k, l_k, omega, ne, nh, mu, damp, V, pulse_d, pulse_w, pulse_a, e_phot, p, pp, ne_k, nh_k)

    return
end subroutine polarization
