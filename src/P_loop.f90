Subroutine loop(dim, l_t, l_k, t, k, stt, stk, omega, PEg, exce, ne, nh, &
        mu, damp, h, V, pulse_d, pulse_w, pulse_a, e_phot, P, pp, ne_k, nh_k)
  ! RK4 propagation of the microscopic polarization pp(t, k) and the
  ! distribution functions ne_k, nh_k, and accumulation of the macroscopic
  ! polarization P(t).
  !
  ! The time loop is recurrent and stays serial; the loops over k at a fixed
  ! time step are parallelized with OpenMP when compiled with -fopenmp
  ! (the !$OMP directives are plain comments otherwise).
    Implicit None

    Integer, Parameter :: DP = 8

    ! ==============  Input ===============

    Integer, Intent(in) :: l_t, l_k, dim
    Real(DP), Intent(in) :: stk
    !! step of wave-vector array
    Real(DP), Intent(in) :: stt
    !! step of time array

    Real(DP), Intent(in) :: t(l_t)
    !! time array
    Real(DP), Intent(in) :: k(l_k)
    !! wave-vector array

    Real(DP), Intent(in) :: omega(l_k)
    !! Transition Frequencies
    Real(DP), Intent(in) :: PEg
    !! Band_edge Transition frequency
    Real(DP), Intent(in) :: exce(l_k)
    !! Exchange Energy
    Real(DP), Intent(in) :: ne(l_k), nh(l_k)
    !! Distribution Functions
    Complex(DP), Intent(in) :: mu(l_k)
    !! Dipole Elements

    Real(DP), Intent(in) :: damp
    !! Damping Coefficient
    Real(DP), Intent(in) :: h
    !! Planck's Constant
    Real(DP), Intent(in) :: V(l_k, l_k)
    !! Interaction Matrix

    Real(DP), Intent(in) :: pulse_d, pulse_w, pulse_a, e_phot
    !! Pulse delay, width, amplitude and photon energy

    !================= Output ==================

    Complex(DP) :: pp(l_t, l_k)
    Real(DP) :: ne_k(l_t, l_k)
    Real(DP) :: nh_k(l_t, l_k)
    Complex(DP) :: P(l_t)

    !f2py intent(in) dim, l_t, l_k, t, k, stt, stk, omega, PEg, exce, ne, nh, mu, damp, h, V, pulse_d, pulse_w, pulse_a, e_phot
    !f2py intent(out) P
    !f2py intent(out) pp
    !f2py intent(out) ne_k
    !f2py intent(out) nh_k
    !f2py depend(l_t) t, P
    !f2py depend(l_k) k, omega, exce, ne, nh, mu, V
    !f2py depend(l_t, l_k) pp, ne_k, nh_k

    ! ============== Local =================

    Real(DP), Parameter :: PI = 3.141592653589793_DP
    Complex(DP), Parameter :: I_DP = (0.0_DP, 1.0_DP)

    Integer :: j1, j2, jj
    !! Looping indexes
    Integer, Parameter :: OMP_MIN_LK = 256
    !! smallest k grid that runs in parallel

    Complex(DP) :: kk1, kk2, kk3, kk4, A_j1
    Real(DP) :: mm1, mm2, mm3, mm4
    !! Integration temporary quantities
    Complex(DP) :: Ef1, Ef2, Ef4
    Complex(DP) :: f1, f2, f4
    !! External field and field plus Coulomb term at the RK4 nodes
    Real(DP) :: detuning, dn
    Real(DP) :: weight(l_k)
    !! k-space integration weights of the macroscopic polarization

    pp = (0.0_DP, 0.0_DP)
    P = (0.0_DP, 0.0_DP)

    Do j1 = 1, l_k
        ne_k(1, j1) = ne(j1)
        nh_k(1, j1) = nh(j1)
    End Do

    ! The threads are started once for the whole time loop and synchronized
    ! only at the end of every time step. Each k point computes its own Coulomb
    ! term from the previous time layer, and P(t) is accumulated after the
    ! time loop, so no other synchronization is needed. Small k grids run
    ! serially because the synchronization would cost more than the work.

    !$OMP PARALLEL IF(l_k >= OMP_MIN_LK) &
    !$OMP PRIVATE(j2, jj, A_j1, Ef1, Ef2, Ef4, kk1, kk2, kk3, kk4, mm1, mm2, mm3, mm4, f1, f2, f4, detuning, dn)
    Do j2 = 2, l_t

        ! The pulse depends on time only; the second and third RK4 nodes coincide.
        Ef1 = pulse_a * Exp(-((t(j2 - 1) - pulse_d) ** 2) / (2.0_DP * pulse_w ** 2)) * &
              Exp(I_DP * (e_phot / h) * t(j2 - 1))
        Ef2 = pulse_a * Exp(-((t(j2 - 1) + stt / 2.0_DP - pulse_d) ** 2) / (2.0_DP * pulse_w ** 2)) * &
              Exp(I_DP * (e_phot / h) * (t(j2 - 1) + stt / 2.0_DP))
        Ef4 = pulse_a * Exp(-((t(j2 - 1) + stt - pulse_d) ** 2) / (2.0_DP * pulse_w ** 2)) * &
              Exp(I_DP * (e_phot / h) * (t(j2 - 1) + stt))

        !$OMP DO SCHEDULE(static)
        Do j1 = 1, l_k

            !------------------- Coulomb term ----------------------

            A_j1 = (0.0_DP, 0.0_DP)
            Do jj = 1, l_k
                A_j1 = A_j1 + V(j1, jj) * pp(j2 - 1, jj)
            End Do
            A_j1 = A_j1 * stk

            detuning = omega(j1) - PEg / h - exce(j1) / h
            f1 = mu(j1) * Ef1 + A_j1
            f2 = mu(j1) * Ef2 + A_j1
            f4 = mu(j1) * Ef4 + A_j1

            !-------------------  polarization --------------------
            ! Electrons and holes obey the same equation (mm = nn), so the
            ! hole increments reuse the electron ones.

            kk1 = -I_DP * detuning * pp(j2 - 1, j1) &
                  - I_DP * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) - 1.0_DP) * f1 / h &
                  - damp * pp(j2 - 1, j1) / h
            mm1 = 2.0_DP * Aimag(pp(j2 - 1, j1) * Conjg(f1 / h))

            kk2 = -I_DP * detuning * (pp(j2 - 1, j1) + stt * kk1 / 2.0_DP) &
                  - I_DP * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + stt * mm1 - 1.0_DP) * f2 / h &
                  - damp * (pp(j2 - 1, j1) + stt * kk1 / 2.0_DP) / h
            mm2 = 2.0_DP * Aimag((pp(j2 - 1, j1) + stt * kk1 / 2.0_DP) * Conjg(f2 / h))

            kk3 = -I_DP * detuning * (pp(j2 - 1, j1) + stt * kk2 / 2.0_DP) &
                  - I_DP * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + stt * mm2 - 1.0_DP) * f2 / h &
                  - damp * (pp(j2 - 1, j1) + stt * kk2 / 2.0_DP) / h
            mm3 = 2.0_DP * Aimag((pp(j2 - 1, j1) + stt * kk2 / 2.0_DP) * Conjg(f2 / h))

            kk4 = -I_DP * detuning * (pp(j2 - 1, j1) + stt * kk3) &
                  - I_DP * (ne_k(j2 - 1, j1) + nh_k(j2 - 1, j1) + 2.0_DP * stt * mm3 - 1.0_DP) * f4 / h &
                  - damp * (pp(j2 - 1, j1) + stt * kk3) / h
            mm4 = 2.0_DP * Aimag((pp(j2 - 1, j1) + stt * kk3) * Conjg(f4 / h))

            pp(j2, j1) = pp(j2 - 1, j1) + (stt / 6.0_DP) * (kk1 + 2.0_DP * kk2 + 2.0_DP * kk3 + kk4)

            !------------------- electron and hole densities -------

            dn = (stt / 6.0_DP) * (mm1 + 2.0_DP * mm2 + 2.0_DP * mm3 + mm4)
            ne_k(j2, j1) = ne_k(j2 - 1, j1) + dn
            nh_k(j2, j1) = nh_k(j2 - 1, j1) + dn

        End Do
        !$OMP END DO

    End Do
    !$OMP END PARALLEL

    !------------------- macroscopic polarization ----------

    Do j1 = 1, l_k
        if (dim == 2) then
            weight(j1) = k(j1) / (2.0_DP * PI)
        else if (dim == 3) then
            weight(j1) = k(j1) * k(j1) / (2.0_DP * PI ** 2)
        else if (dim == 1) then
            weight(j1) = 1.0_DP / PI
        else
            weight(j1) = Sqrt(k(j1)) / PI
        end if
        weight(j1) = weight(j1) * stk
    End Do

    !$OMP PARALLEL DO IF(l_k >= OMP_MIN_LK) PRIVATE(j1) SCHEDULE(static)
    Do j2 = 2, l_t
        Do j1 = 1, l_k
            P(j2) = P(j2) + weight(j1) * mu(j1) * pp(j2, j1)
        End Do
    End Do
    !$OMP END PARALLEL DO

    return
End Subroutine loop
