"""Uniaxial incompressible hyperelastic models and Prony-series viscoelastic relaxation."""

from __future__ import annotations

import numpy as np


def neo_hookean_stress(lam: np.ndarray, mu: float) -> np.ndarray:
    """Uniaxial incompressible Neo-Hookean nominal stress ``sigma = mu * (lam - lam**-2)``.

    Single-parameter model valid at moderate strains where initial Young's modulus E ≈ 3 * mu.
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    return mu * (lam_arr - np.power(lam_arr, -2.0))


def mooney_rivlin_stress(lam: np.ndarray, c10: float, c01: float) -> np.ndarray:
    """Uniaxial incompressible Mooney-Rivlin stress ``2 * (lam - lam**-2) * (C10 + C01 / lam)``.

    Two-parameter Rivlin expansion capturing larger-stretch stiffening/softening better than Neo-Hookean.
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    return 2.0 * (lam_arr - np.power(lam_arr, -2.0)) * (c10 + c01 / lam_arr)


def ogden_1term_stress(lam: np.ndarray, mu: float, alpha: float) -> np.ndarray:
    """Uniaxial incompressible 1-term Ogden stress ``(2*mu/alpha) * (lam**(alpha-1) - lam**(-alpha/2-1))``.

    Exponent ``alpha`` captures strong strain-stiffening typical of soft elastomers and tissue.
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    if abs(alpha) < 1e-6:
        # Limit as alpha -> 0 approaches 3*mu*ln(lam)/lam-like; handle safely.
        return neo_hookean_stress(lam_arr, mu)
    return (2.0 * mu / alpha) * (
        np.power(lam_arr, alpha - 1.0) - np.power(lam_arr, -0.5 * alpha - 1.0)
    )


def prony_relaxation_modulus(
    t_s: np.ndarray,
    e_inf_kpa: float,
    e_terms_kpa: tuple[float, ...],
    tau_terms_s: tuple[float, ...],
) -> np.ndarray:
    """Prony-series viscoelastic relaxation modulus ``E(t) = E_inf + sum_i E_i * exp(-t / tau_i)``.

    Models time-dependent stress relaxation observed in hydrogels and biological soft tissues.
    """
    if len(e_terms_kpa) != len(tau_terms_s):
        raise ValueError("e_terms_kpa and tau_terms_s must have equal length")
    t_arr = np.asarray(t_s, dtype=np.float64)
    mod = np.full_like(t_arr, float(e_inf_kpa), dtype=np.float64)
    for ei, taui in zip(e_terms_kpa, tau_terms_s, strict=True):
        if taui <= 0:
            raise ValueError(f"Relaxation time tau must be positive, got {taui}")
        mod = mod + ei * np.exp(-t_arr / taui)
    return mod
