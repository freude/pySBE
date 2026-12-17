Subroutine loop(E_ft, l_t, l_f, stt, t, fff, P, eps_0, eps, Eg, h, c, n_reff, PSr, PSi)
  ! Fourier integrals of the field E(t) and the polarization P(t) on the
  ! frequency grid fff; returns the real and imaginary parts of P(w) / E(w).
  !
  ! Frequencies are independent and are parallelized with OpenMP when
  ! compiled with -fopenmp. Eg, h, c and n_reff are kept in the signature
  ! for the Python callers, which apply the final normalization themselves.
    Implicit None

    Integer, Parameter :: DP = 8

    ! ==============  Input Variables  ===============

    Integer, Intent(in) :: l_t, l_f

    Real(DP), Intent(in) :: stt
    !! step of time array

    Complex(DP), Intent(in) :: E_ft(l_t)
    !! Electric Field

    Complex(DP), Intent(in) :: P(l_t)
    !! Polarization
    Real(DP), Intent(in) :: fff(l_f), t(l_t)
    !! Freq Array

    Real(DP), Intent(in) :: eps_0, eps, Eg, h, c, n_reff

    !================= Output Variables ==================

    Real(DP), Intent(out) :: PSr(l_f)
    Real(DP), Intent(out) :: PSi(l_f)

    !f2py intent(in) E_ft, l_t, l_f, stt, t, fff, P, eps_0, eps, Eg, h, c, n_reff
    !f2py intent(out) PSr, PSi
    !f2py depend(l_t) E_ft, P, t
    !f2py depend(l_f) fff, PSr, PSi

    !! ========== Local Variables ==========

    Real(DP), Parameter :: PI = 3.141592653589793_DP
    Complex(DP), Parameter :: I_DP = (0.0_DP, 1.0_DP)

    Integer :: j1, j
    !! Looping indexes
    Complex(DP) :: ES, PS, phase

    !$OMP PARALLEL DO PRIVATE(j1, ES, PS, phase) SCHEDULE(static)
    Do j = 1, l_f
       ES = (0.0_DP, 0.0_DP)
       PS = (0.0_DP, 0.0_DP)
       Do j1 = 1, l_t
          phase = Exp(I_DP * fff(j) * t(j1)) * stt
          ES = ES + E_ft(j1) * phase
          PS = PS + P(j1) * phase
       End Do
       PS = PS / (4.0_DP * PI * eps_0 * eps)

       ! a vanishing pump spectrum carries no information about P / E
       if (Abs(ES) > Tiny(1.0_DP)) then
          PSr(j) = Real(PS / ES, DP)
          PSi(j) = Aimag(PS / ES)
       else
          PSr(j) = 0.0_DP
          PSi(j) = 0.0_DP
       end if
    End Do
    !$OMP END PARALLEL DO

    return
End Subroutine loop
