"""
systems/two_level.py
====================
Two-level quantum system (qubit / atom) definition.
Defines Hamiltonian, Lindblad collapse operators, and initial/final states
for the Minimum Dissipation Relaxation (MDR) theorem simulation.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple

# ── Pauli matrices ──────────────────────────────────────────────────────────
sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
sigma_p = np.array([[0, 1], [0, 0]], dtype=complex)   # raising  σ+
sigma_m = np.array([[0, 0], [1, 0]], dtype=complex)   # lowering σ-
I2      = np.eye(2, dtype=complex)


@dataclass
class TwoLevelSystem:
    """
    A two-level atom with:
      - free Hamiltonian H0 = (omega0/2) * sigma_z
      - control Hamiltonian H_ctrl = Omega(t) * sigma_x  (transverse drive)
      - Lindblad operators for amplitude damping (T1) and dephasing (T2*)

    Parameters
    ----------
    omega0   : transition frequency [rad/s] (set to 1.0 in natural units)
    gamma1   : amplitude damping rate  (spontaneous emission, T1 process)
    gamma2   : pure dephasing rate     (T2* process)
    """
    omega0  : float = 1.0
    gamma1  : float = 0.1    # amplitude damping (energy decay)
    gamma2  : float = 0.05   # pure dephasing
    dim     : int   = field(default=2, init=False)

    # ── States ───────────────────────────────────────────────────────────────
    @property
    def excited_state(self) -> np.ndarray:
        """Density matrix of the excited state |e><e|"""
        psi = np.array([1, 0], dtype=complex)
        return np.outer(psi, psi.conj())

    @property
    def ground_state(self) -> np.ndarray:
        """Density matrix of the ground state |g><g|"""
        psi = np.array([0, 1], dtype=complex)
        return np.outer(psi, psi.conj())

    # ── Hamiltonians ─────────────────────────────────────────────────────────
    @property
    def H0(self) -> np.ndarray:
        """Free (drift) Hamiltonian"""
        return (self.omega0 / 2.0) * sigma_z

    def H_control(self, Omega: float) -> np.ndarray:
        """
        Control Hamiltonian for a given control amplitude Omega(t).
        Represents a resonant drive along x-axis.
        """
        return Omega * sigma_x

    def H_total(self, Omega: float) -> np.ndarray:
        return self.H0 + self.H_control(Omega)

    # ── Lindblad operators ───────────────────────────────────────────────────
    @property
    def collapse_operators(self) -> List[np.ndarray]:
        """
        List of Lindblad collapse operators [L1, L2]:
          L1 = sqrt(gamma1) * sigma_m   (amplitude damping)
          L2 = sqrt(gamma2) * sigma_z   (dephasing)
        """
        L1 = np.sqrt(self.gamma1) * sigma_m
        L2 = np.sqrt(self.gamma2) * sigma_z
        return [L1, L2]

    # ── Energy extraction ────────────────────────────────────────────────────
    def energy(self, rho: np.ndarray) -> float:
        """<H0> = Tr(rho @ H0)"""
        return np.real(np.trace(rho @ self.H0))

    def population_excited(self, rho: np.ndarray) -> float:
        """Population in excited state = rho[0,0]"""
        return np.real(rho[0, 0])

    def bloch_vector(self, rho: np.ndarray) -> Tuple[float, float, float]:
        """Extract Bloch vector (x, y, z) from density matrix"""
        x = 2.0 * np.real(rho[0, 1])
        y = 2.0 * np.imag(rho[1, 0])
        z = np.real(rho[0, 0] - rho[1, 1])
        return x, y, z

    # ── Natural relaxation energy cost (baseline) ────────────────────────────
    def natural_energy_cost(self, T: float, n_steps: int = 1000) -> float:
        """
        Compute total energy dissipated via free (uncontrolled) relaxation.
        This is the BASELINE that the optimal path must beat.
        """
        dt = T / n_steps
        rho = self.excited_state.copy()
        E_initial = self.energy(rho)
        E_dissipated = 0.0
        Ls = self.collapse_operators

        for _ in range(n_steps):
            E_before = self.energy(rho)
            # Lindblad RHS (no control)
            drho = -1j * (self.H0 @ rho - rho @ self.H0)
            for L in Ls:
                drho += L @ rho @ L.conj().T \
                      - 0.5 * (L.conj().T @ L @ rho + rho @ L.conj().T @ L)
            rho = rho + dt * drho
            # Project back to valid density matrix (simple correction)
            rho = 0.5 * (rho + rho.conj().T)
            E_after = self.energy(rho)
            E_dissipated += (E_before - E_after)

        return E_dissipated

    def __repr__(self):
        return (f"TwoLevelSystem(omega0={self.omega0}, "
                f"gamma1={self.gamma1}, gamma2={self.gamma2})")


if __name__ == "__main__":
    sys = TwoLevelSystem()
    print("=" * 50)
    print("Two-Level System Summary")
    print("=" * 50)
    print(f"System: {sys}")
    print(f"\nH0 =\n{sys.H0}")
    print(f"\nExcited state density matrix:\n{sys.excited_state}")
    print(f"Ground state density matrix:\n{sys.ground_state}")
    print(f"\nCollapse operators:")
    for i, L in enumerate(sys.collapse_operators):
        print(f"  L{i+1} =\n{L}")
    print(f"\nEnergy of excited state: {sys.energy(sys.excited_state):.4f}")
    print(f"Energy of ground state:  {sys.energy(sys.ground_state):.4f}")
    cost = sys.natural_energy_cost(T=20.0)
    print(f"\nNatural relaxation energy cost (T=20): {cost:.6f}")
