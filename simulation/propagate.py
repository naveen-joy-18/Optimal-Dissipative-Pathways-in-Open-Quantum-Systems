"""
simulation/propagate.py
=======================
Discrete-time Lindblad propagator for simulating quantum system evolution.
Tracks energy, entropy, and population at every time step.
"""

import numpy as np
import sys, os
from typing import List, Dict, Optional
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class LindBladPropagator:
    """
    Discrete-time Lindblad master equation propagator.
    Supports: no control (natural), fixed control, and time-varying control.
    Records full trajectory data for analysis and figure generation.
    """

    def __init__(self, H0: np.ndarray, Ls: List[np.ndarray],
                 dt: float = 0.01, method: str = "rk4"):
        """
        Parameters
        ----------
        H0     : drift Hamiltonian
        Ls     : list of Lindblad collapse operators
        dt     : time step
        method : integration method ('rk4' or 'euler')
        """
        self.H0     = H0
        self.Ls     = Ls
        self.dt     = dt
        self.method = method
        self.dim    = H0.shape[0]
        self._LdL   = [L.conj().T @ L for L in Ls]

    def _lindblad_rhs(self, rho: np.ndarray, H: np.ndarray) -> np.ndarray:
        drho = -1j * (H @ rho - rho @ H)
        for L, LdL in zip(self.Ls, self._LdL):
            drho += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
        return drho

    def _step(self, rho: np.ndarray, H: np.ndarray) -> np.ndarray:
        if self.method == "rk4":
            dt = self.dt
            k1 = self._lindblad_rhs(rho,            H)
            k2 = self._lindblad_rhs(rho + dt/2 * k1, H)
            k3 = self._lindblad_rhs(rho + dt/2 * k2, H)
            k4 = self._lindblad_rhs(rho + dt   * k3, H)
            rho_new = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        else:
            rho_new = rho + self.dt * self._lindblad_rhs(rho, H)
        return 0.5 * (rho_new + rho_new.conj().T)  # enforce hermiticity

    def _entropy(self, rho: np.ndarray) -> float:
        eigvals = np.linalg.eigvalsh(rho)
        eigvals = eigvals[eigvals > 1e-15]
        return -float(np.sum(eigvals * np.log(eigvals)))

    def propagate(self, rho0: np.ndarray, n_steps: int,
                   controls: Optional[np.ndarray] = None,
                   H_controls: Optional[List[np.ndarray]] = None,
                   label: str = "simulation",
                   show_progress: bool = True) -> Dict:
        """
        Propagate density matrix for n_steps time steps.

        Parameters
        ----------
        rho0       : initial density matrix
        n_steps    : number of time steps
        controls   : array (n_steps, n_ctrl) of control amplitudes, or None
        H_controls : list of control Hamiltonians (required if controls given)
        label      : string label for output
        show_progress : show tqdm progress bar

        Returns
        -------
        dict with trajectory, times, energies, populations, entropies
        """
        rho       = rho0.copy()
        times     = [0.0]
        trajectory = [rho.copy()]
        energies  = [np.real(np.trace(rho @ self.H0))]
        entropies = [self._entropy(rho)]
        populations = [np.real(np.diag(rho)).tolist()]
        bloch_x   = []
        bloch_y   = []
        bloch_z   = []

        if self.dim == 2:
            bx = 2.0 * np.real(rho[0, 1])
            by = 2.0 * np.imag(rho[1, 0])
            bz = np.real(rho[0, 0] - rho[1, 1])
            bloch_x.append(bx); bloch_y.append(by); bloch_z.append(bz)

        iterator = tqdm(range(n_steps), desc=f"  Propagating ({label})",
                        disable=not show_progress, ncols=70)

        for i in iterator:
            # Build total Hamiltonian
            H = self.H0.copy()
            if controls is not None and H_controls is not None:
                for k, Hc in enumerate(H_controls):
                    if k < controls.shape[1] and i < controls.shape[0]:
                        H = H + controls[i, k] * Hc

            rho = self._step(rho, H)

            times.append((i + 1) * self.dt)
            trajectory.append(rho.copy())
            energies.append(np.real(np.trace(rho @ self.H0)))
            entropies.append(self._entropy(rho))
            populations.append(np.real(np.diag(rho)).tolist())

            if self.dim == 2:
                bx = 2.0 * np.real(rho[0, 1])
                by = 2.0 * np.imag(rho[1, 0])
                bz = np.real(rho[0, 0] - rho[1, 1])
                bloch_x.append(bx); bloch_y.append(by); bloch_z.append(bz)

        total_E_diss = energies[0] - energies[-1]
        final_entropy = entropies[-1]

        result = {
            "label"       : label,
            "times"       : np.array(times),
            "trajectory"  : trajectory,
            "energies"    : np.array(energies),
            "entropies"   : np.array(entropies),
            "populations" : np.array(populations),
            "E_dissipated": total_E_diss,
            "E_initial"   : energies[0],
            "E_final"     : energies[-1],
        }

        if self.dim == 2:
            result.update({
                "bloch_x": np.array(bloch_x),
                "bloch_y": np.array(bloch_y),
                "bloch_z": np.array(bloch_z),
            })

        return result

    def propagate_natural(self, rho0: np.ndarray, n_steps: int,
                           show_progress: bool = True) -> Dict:
        """Natural (uncontrolled) relaxation — the baseline to beat."""
        return self.propagate(rho0, n_steps, controls=None,
                               label="natural", show_progress=show_progress)


if __name__ == "__main__":
    from systems.two_level import TwoLevelSystem

    sys = TwoLevelSystem()
    prop = LindBladPropagator(sys.H0, sys.collapse_operators, dt=0.05)

    result = prop.propagate_natural(sys.excited_state, n_steps=400)

    print(f"\nNatural relaxation:")
    print(f"  E_initial   : {result['E_initial']:.4f}")
    print(f"  E_final     : {result['E_final']:.4f}")
    print(f"  E_dissipated: {result['E_dissipated']:.4f}")
    print(f"  Final Bloch z: {result['bloch_z'][-1]:.4f}")
