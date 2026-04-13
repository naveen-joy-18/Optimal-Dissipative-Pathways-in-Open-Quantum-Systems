"""
systems/harmonic.py
===================
Quantum harmonic oscillator truncated to N Fock states.
Models vibrational or photonic modes relaxing from excited Fock state |n> to |0>.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List


def creation_op(N: int) -> np.ndarray:
    """Creation operator a† in truncated Fock space of dimension N"""
    return np.diag(np.sqrt(np.arange(1, N, dtype=complex)), -1)

def annihilation_op(N: int) -> np.ndarray:
    """Annihilation operator a in truncated Fock space"""
    return np.diag(np.sqrt(np.arange(1, N, dtype=complex)), +1)

def number_op(N: int) -> np.ndarray:
    """Number operator n = a†a"""
    return np.diag(np.arange(N, dtype=complex))


@dataclass
class HarmonicOscillator:
    """
    Quantum harmonic oscillator:
      H0 = omega * (a†a + 1/2)
      Lindblad: L = sqrt(kappa) * a  (photon loss / phonon decay)
      Optional: thermal bath with n_th mean thermal photons

    Parameters
    ----------
    omega   : oscillator frequency [rad/s]
    kappa   : decay rate (energy damping)
    n_th    : mean thermal photon number (0 = zero temperature)
    N_trunc : Fock space truncation dimension
    n_init  : initial Fock level (excited state |n_init>)
    """
    omega   : float = 1.0
    kappa   : float = 0.1
    n_th    : float = 0.0      # zero-temperature default
    N_trunc : int   = 10
    n_init  : int   = 5        # start from |5>

    def __post_init__(self):
        self.dim = self.N_trunc
        self._a    = annihilation_op(self.N_trunc)
        self._adag = creation_op(self.N_trunc)
        self._n    = number_op(self.N_trunc)

    @property
    def H0(self) -> np.ndarray:
        """Free Hamiltonian: H = omega*(n + 1/2)"""
        return self.omega * (self._n + 0.5 * np.eye(self.N_trunc))

    def H_control(self, epsilon: float) -> np.ndarray:
        """Control: displacement drive epsilon*(a + a†)"""
        return epsilon * (self._a + self._adag)

    @property
    def collapse_operators(self) -> List[np.ndarray]:
        """
        Lindblad operators for thermal damping:
          L1 = sqrt(kappa*(n_th+1)) * a    (decay)
          L2 = sqrt(kappa*n_th) * a†       (thermal excitation)
        """
        L1 = np.sqrt(self.kappa * (self.n_th + 1)) * self._a
        ops = [L1]
        if self.n_th > 0:
            L2 = np.sqrt(self.kappa * self.n_th) * self._adag
            ops.append(L2)
        return ops

    @property
    def excited_state(self) -> np.ndarray:
        """Density matrix for Fock state |n_init>"""
        psi = np.zeros(self.N_trunc, dtype=complex)
        psi[self.n_init] = 1.0
        return np.outer(psi, psi.conj())

    @property
    def ground_state(self) -> np.ndarray:
        """Density matrix for vacuum |0>"""
        psi = np.zeros(self.N_trunc, dtype=complex)
        psi[0] = 1.0
        return np.outer(psi, psi.conj())

    def energy(self, rho: np.ndarray) -> float:
        return np.real(np.trace(rho @ self.H0))

    def mean_photon_number(self, rho: np.ndarray) -> float:
        return np.real(np.trace(rho @ self._n))

    def wigner_diagonal(self, rho: np.ndarray) -> np.ndarray:
        """Fock-state populations (diagonal of rho)"""
        return np.real(np.diag(rho))

    def __repr__(self):
        return (f"HarmonicOscillator(omega={self.omega}, kappa={self.kappa}, "
                f"N_trunc={self.N_trunc}, n_init={self.n_init})")


if __name__ == "__main__":
    osc = HarmonicOscillator()
    print("=" * 50)
    print("Harmonic Oscillator Summary")
    print("=" * 50)
    print(f"System: {osc}")
    print(f"\nDimension: {osc.dim}")
    print(f"Energy of |{osc.n_init}>: {osc.energy(osc.excited_state):.4f}")
    print(f"Energy of |0>:          {osc.energy(osc.ground_state):.4f}")
    print(f"Delta E to dissipate:   {osc.energy(osc.excited_state) - osc.energy(osc.ground_state):.4f}")