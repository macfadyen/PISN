# HLLC Riemann solver for 2D cylindrical adiabatic Euler with 7 components.
#
# Conserved variables: U = (ρ, ρv_r, ρv_z, ρv_φ, E, ρξ_O, ρξ_Si)
# Primitive variables: W = (ρ, v_r, v_z, v_φ, P, ξ_O, ξ_Si)
#
# The HLLC solver treats v_z, v_φ, ξ_O, ξ_Si as passive contact fields
# (no pressure contribution, advected at the contact speed S*).
#
# Reference: Toro (2009), Chapter 10, §10.4 HLLC scheme.
# Sound speed cs supplied externally (from EOS).

# ---------------------------------------------------------------------------
# r-direction HLLC flux  (normal velocity = v_r)
#
# F_r = (ρv_r, ρv_r²+P, ρv_rv_z, ρv_rv_φ, (E+P)v_r, ρξ_O v_r, ρξ_Si v_r)
#
# Arguments:
#   rhoL/rhoR  : density
#   vrL/vrR    : normal velocity v_r
#   vzL/vzR    : tangential velocity v_z
#   vphiL/vphiR: azimuthal velocity v_φ
#   PL/PR      : pressure
#   EL/ER      : total energy density
#   xiOL/xiOR  : oxygen mass fraction
#   xiSiL/xiSiR: silicon mass fraction
#   csL/csR    : sound speeds

"""
    hllc_flux_r(rhoL, vrL, vzL, vphiL, PL, EL, xiOL, xiSiL, csL,
                rhoR, vrR, vzR, vphiR, PR, ER, xiOR, xiSiR, csR)
                → (F1, F2, F3, F4, F5, F6, F7)

HLLC flux in the r-direction (normal = v_r).
Returns the 7-component HLLC flux vector.
"""
@inline function hllc_flux_r(
        rhoL::T, vrL::T, vzL::T, vphiL::T, PL::T, EL::T, xiOL::T, xiSiL::T, csL::T,
        rhoR::T, vrR::T, vzR::T, vphiR::T, PR::T, ER::T, xiOR::T, xiSiR::T, csR::T
    ) where {T}

    # Wave speed estimates (Einfeldt/Davis)
    SL = min(vrL - csL, vrR - csR)
    SR = max(vrL + csL, vrR + csR)

    # Contact wave speed S* (Toro 2009, Eq. 10.37)
    denom = rhoL*(SL - vrL) - rhoR*(SR - vrR)
    Sstar = (PR - PL + rhoL*vrL*(SL - vrL) - rhoR*vrR*(SR - vrR)) / denom

    # Physical fluxes
    FL1 = rhoL * vrL
    FL2 = rhoL * vrL^2 + PL
    FL3 = rhoL * vrL * vzL
    FL4 = rhoL * vrL * vphiL
    FL5 = (EL + PL) * vrL
    FL6 = rhoL * xiOL * vrL
    FL7 = rhoL * xiSiL * vrL

    FR1 = rhoR * vrR
    FR2 = rhoR * vrR^2 + PR
    FR3 = rhoR * vrR * vzR
    FR4 = rhoR * vrR * vphiR
    FR5 = (ER + PR) * vrR
    FR6 = rhoR * xiOR * vrR
    FR7 = rhoR * xiSiR * vrR

    if SL >= zero(T)
        return FL1, FL2, FL3, FL4, FL5, FL6, FL7
    elseif SR <= zero(T)
        return FR1, FR2, FR3, FR4, FR5, FR6, FR7
    else
        # HLLC intermediate states U* (Toro 2009, Eq. 10.33)
        # Left star state
        factorL = rhoL * (SL - vrL) / (SL - Sstar)
        rhoLstar  = factorL
        mxLstar   = factorL * Sstar
        myLstar   = factorL * vzL
        mphiLstar = factorL * vphiL
        ELstar    = factorL * (EL/rhoL + (Sstar - vrL)*(Sstar + PL/(rhoL*(SL - vrL))))
        xiOLstar  = factorL * xiOL
        xiSiLstar = factorL * xiSiL

        # Right star state
        factorR = rhoR * (SR - vrR) / (SR - Sstar)
        rhoRstar  = factorR
        mxRstar   = factorR * Sstar
        myRstar   = factorR * vzR
        mphiRstar = factorR * vphiR
        ERstar    = factorR * (ER/rhoR + (Sstar - vrR)*(Sstar + PR/(rhoR*(SR - vrR))))
        xiORstar  = factorR * xiOR
        xiSiRstar = factorR * xiSiR

        if Sstar >= zero(T)
            # F*_L = F_L + S_L (U*_L - U_L)
            F1 = FL1 + SL*(rhoLstar  - rhoL)
            F2 = FL2 + SL*(mxLstar   - rhoL*vrL)
            F3 = FL3 + SL*(myLstar   - rhoL*vzL)
            F4 = FL4 + SL*(mphiLstar - rhoL*vphiL)
            F5 = FL5 + SL*(ELstar    - EL)
            F6 = FL6 + SL*(xiOLstar  - rhoL*xiOL)
            F7 = FL7 + SL*(xiSiLstar - rhoL*xiSiL)
        else
            # F*_R = F_R + S_R (U*_R - U_R)
            F1 = FR1 + SR*(rhoRstar  - rhoR)
            F2 = FR2 + SR*(mxRstar   - rhoR*vrR)
            F3 = FR3 + SR*(myRstar   - rhoR*vzR)
            F4 = FR4 + SR*(mphiRstar - rhoR*vphiR)
            F5 = FR5 + SR*(ERstar    - ER)
            F6 = FR6 + SR*(xiORstar  - rhoR*xiOR)
            F7 = FR7 + SR*(xiSiRstar - rhoR*xiSiR)
        end
        return F1, F2, F3, F4, F5, F6, F7
    end
end

# ---------------------------------------------------------------------------
# z-direction HLLC flux  (normal velocity = v_z)
#
# F_z = (ρv_z, ρv_rv_z, ρv_z²+P, ρv_zv_φ, (E+P)v_z, ρξ_O v_z, ρξ_Si v_z)

"""
    hllc_flux_z(rhoL, vrL, vzL, vphiL, PL, EL, xiOL, xiSiL, csL,
                rhoR, vrR, vzR, vphiR, PR, ER, xiOR, xiSiR, csR)
                → (F1, F2, F3, F4, F5, F6, F7)

HLLC flux in the z-direction (normal = v_z).
"""
@inline function hllc_flux_z(
        rhoL::T, vrL::T, vzL::T, vphiL::T, PL::T, EL::T, xiOL::T, xiSiL::T, csL::T,
        rhoR::T, vrR::T, vzR::T, vphiR::T, PR::T, ER::T, xiOR::T, xiSiR::T, csR::T
    ) where {T}

    SL = min(vzL - csL, vzR - csR)
    SR = max(vzL + csL, vzR + csR)

    denom = rhoL*(SL - vzL) - rhoR*(SR - vzR)
    Sstar = (PR - PL + rhoL*vzL*(SL - vzL) - rhoR*vzR*(SR - vzR)) / denom

    FL1 = rhoL * vzL
    FL2 = rhoL * vrL * vzL
    FL3 = rhoL * vzL^2 + PL
    FL4 = rhoL * vzL * vphiL
    FL5 = (EL + PL) * vzL
    FL6 = rhoL * xiOL * vzL
    FL7 = rhoL * xiSiL * vzL

    FR1 = rhoR * vzR
    FR2 = rhoR * vrR * vzR
    FR3 = rhoR * vzR^2 + PR
    FR4 = rhoR * vzR * vphiR
    FR5 = (ER + PR) * vzR
    FR6 = rhoR * xiOR * vzR
    FR7 = rhoR * xiSiR * vzR

    if SL >= zero(T)
        return FL1, FL2, FL3, FL4, FL5, FL6, FL7
    elseif SR <= zero(T)
        return FR1, FR2, FR3, FR4, FR5, FR6, FR7
    else
        factorL = rhoL * (SL - vzL) / (SL - Sstar)
        rhoLstar  = factorL
        mxLstar   = factorL * vrL
        myLstar   = factorL * Sstar
        mphiLstar = factorL * vphiL
        ELstar    = factorL * (EL/rhoL + (Sstar - vzL)*(Sstar + PL/(rhoL*(SL - vzL))))
        xiOLstar  = factorL * xiOL
        xiSiLstar = factorL * xiSiL

        factorR = rhoR * (SR - vzR) / (SR - Sstar)
        rhoRstar  = factorR
        mxRstar   = factorR * vrR
        myRstar   = factorR * Sstar
        mphiRstar = factorR * vphiR
        ERstar    = factorR * (ER/rhoR + (Sstar - vzR)*(Sstar + PR/(rhoR*(SR - vzR))))
        xiORstar  = factorR * xiOR
        xiSiRstar = factorR * xiSiR

        if Sstar >= zero(T)
            F1 = FL1 + SL*(rhoLstar  - rhoL)
            F2 = FL2 + SL*(mxLstar   - rhoL*vrL)
            F3 = FL3 + SL*(myLstar   - rhoL*vzL)
            F4 = FL4 + SL*(mphiLstar - rhoL*vphiL)
            F5 = FL5 + SL*(ELstar    - EL)
            F6 = FL6 + SL*(xiOLstar  - rhoL*xiOL)
            F7 = FL7 + SL*(xiSiLstar - rhoL*xiSiL)
        else
            F1 = FR1 + SR*(rhoRstar  - rhoR)
            F2 = FR2 + SR*(mxRstar   - rhoR*vrR)
            F3 = FR3 + SR*(myRstar   - rhoR*vzR)
            F4 = FR4 + SR*(mphiRstar - rhoR*vphiR)
            F5 = FR5 + SR*(ERstar    - ER)
            F6 = FR6 + SR*(xiORstar  - rhoR*xiOR)
            F7 = FR7 + SR*(xiSiRstar - rhoR*xiSiR)
        end
        return F1, F2, F3, F4, F5, F6, F7
    end
end

# ---------------------------------------------------------------------------
# Ideal-gas HLLC convenience wrappers (bypass EOS for test problems)
#
# cs = sqrt(γ P/ρ)

"""
    ideal_hllc_flux_r(rhoL, vrL, vzL, vphiL, PL, EL, xiOL, xiSiL,
                      rhoR, vrR, vzR, vphiR, PR, ER, xiOR, xiSiR; gamma=5/3)

HLLC flux in r-direction using ideal-gas sound speed.
"""
@inline function ideal_hllc_flux_r(
        rhoL::T, vrL::T, vzL::T, vphiL::T, PL::T, EL::T, xiOL::T, xiSiL::T,
        rhoR::T, vrR::T, vzR::T, vphiR::T, PR::T, ER::T, xiOR::T, xiSiR::T;
        gamma::T=T(5)/T(3)) where {T}
    csL = sqrt(gamma * PL / rhoL)
    csR = sqrt(gamma * PR / rhoR)
    return hllc_flux_r(rhoL, vrL, vzL, vphiL, PL, EL, xiOL, xiSiL, csL,
                       rhoR, vrR, vzR, vphiR, PR, ER, xiOR, xiSiR, csR)
end

"""
    ideal_hllc_flux_z(...)

HLLC flux in z-direction using ideal-gas sound speed.
"""
@inline function ideal_hllc_flux_z(
        rhoL::T, vrL::T, vzL::T, vphiL::T, PL::T, EL::T, xiOL::T, xiSiL::T,
        rhoR::T, vrR::T, vzR::T, vphiR::T, PR::T, ER::T, xiOR::T, xiSiR::T;
        gamma::T=T(5)/T(3)) where {T}
    csL = sqrt(gamma * PL / rhoL)
    csR = sqrt(gamma * PR / rhoR)
    return hllc_flux_z(rhoL, vrL, vzL, vphiL, PL, EL, xiOL, xiSiL, csL,
                       rhoR, vrR, vzR, vphiR, PR, ER, xiOR, xiSiR, csR)
end
