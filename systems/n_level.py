"""
systems/n_level.py
==================
General N-level quantum system.
Used for the generalization step of the MDR theorem — showing the
minimum-dissipation result extends beyond the two-level case.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class NLevelSystem:
    """
    General N-level system with:
      H0      = diag(E_0, E_1, ..., E_{N-1})   (energy levels)
      H_ctrl  = sum_k u_k(t) * V_k              (control operators)
      Lindblad: decay channels between levels

    Parameters
    ----------
    energies   : array of N energy levels (sorted ascending)
    decay_rates: NxN matrix where decay_rates[i,j] = rate from level i -> j (i>j)
    """
    energies    : np.ndarray
    decay_rates : np.ndarray

    def __post_init__(self):
        self.N   = len(self.energies)
        self.dim = self.N
        assert self.decay_rates.shape == (self.N, self.N), \
            "decay_rates must be NxN"

    @classmethod
    def three_level_lambda(cls, omega_eg: float = 1.0, omega_fg: float = 0.7,
                            gamma_e: float = 0.1, gamma_f: float = 0.05) -> "NLevelSystem":
        """
        Lambda-type 3-level system:
          |e> (excited) ─── gamma_e ──> |g> (ground)
          |f> (metastable)─ gamma_f ──> |g>
        """
        energies = np.array([omega_eg, omega_fg, 0.0])  # |e>, |f>, |g>
        decay = np.zeros((3, 3))
        decay[0, 2] = gamma_e    # |e> -> |g>
        decay[1, 2] = gamma_f    # |f> -> |g>
        return cls(energies=energies, decay_rates=decay)

    @classmethod
    def ladder_system(cls, N: int = 4, omega: float = 1.0,
                       gamma: float = 0.1) -> "NLevelSystem":
        """
        Ladder (cascaded) system: |N-1> -> |N-2> -> ... -> |0>
        Models sequential decay (like molecular vibrational ladder).
        """
        energies = np.array([omega * i for i in range(N-1, -1, -1)], dtype=float)
        decay = np.zeros((N, N))
        for i in range(1, N):
            decay[i, i-1] = gamma   # each level decays to the one below
        return cls(energies=energies, decay_rates=decay)

    @property
    def H0(self) -> np.ndarray:
        return np.diag(self.energies.astype(complex))

    @property
    def collapse_operators(self) -> List[np.ndarray]:
        """Generate Lindblad operators from decay rate matrix"""
        Ls = []
        for i in range(self.N):
            for j in range(self.N):
                if self.decay_rates[i, j] > 0:
                    L = np.zeros((self.N, self.N), dtype=complex)
                    L[j, i] = np.sqrt(self.decay_rates[i, j])
                    Ls.append(L)
        return Ls

    @property
    def excited_state(self) -> np.ndarray:
        """Highest-energy state |N-1>"""
        psi = np.zeros(self.N, dtype=complex)
        psi[0] = 1.0  # first entry = highest energy
        return np.outer(psi, psi.conj())

    @property
    def ground_state(self) -> np.ndarray:
        """Lowest-energy state |0>"""
        psi = np.zeros(self.N, dtype=complex)
        psi[-1] = 1.0
        return np.outer(psi, psi.conj())

    def energy(self, rho: np.ndarray) -> float:
        return np.real(np.trace(rho @ self.H0))

    def populations(self, rho: np.ndarray) -> np.ndarray:
        return np.real(np.diag(rho))

    def control_operators(self) -> List[np.ndarray]:
        """
        Dipole-allowed transitions as control operators.
        V_{ij} = |i><j| + |j><i|  for adjacent levels.
        """
        ops = []
        for i in range(self.N - 1):
            V = np.zeros((self.N, self.N), dtype=complex)
            V[i, i+1] = 1.0
            V[i+1, i] = 1.0
            ops.append(V)
        return ops

    def __repr__(self):
        return f"NLevelSystem(N={self.N}, energies={self.energies})"


if __name__ == "__main__":
    print("=" * 50)
    print("N-Level System Examples")
    print("=" * 50)

    lam = NLevelSystem.three_level_lambda()
    print(f"\nLambda system: {lam}")
    print(f"  H0 =\n{lam.H0}")
    print(f"  Collapse operators: {len(lam.collapse_operators)}")

    ladder = NLevelSystem.ladder_system(N=4)
    print(f"\nLadder system: {ladder}")
    print(f"  Energies: {ladder.energies}")
    print(f"  Collapse operators: {len(ladder.collapse_operators)}")
    print(f"  Control operators:  {len(ladder.control_operators())}")