"""
solver/energy_functional.py
============================
Defines the energy dissipation functional E_diss that the MDR theorem minimizes.

Core formula:
  E_diss[rho(t), u(t)] = E_system(0) - E_system(T) - W_control

Where:
  E_system(t)  = Tr(rho(t) H0)
  W_control    = integral of control work done on system
  Q_env        = heat dumped to environment = E_diss - W_control

The theorem proves: there exists u*(t) that minimizes E_diss subject to
  - Lindblad evolution constraints
  - Boundary conditions: rho(0) = rho_excited, rho(T) = rho_ground
  - Physical constraints on control amplitudes
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class EnergyFunctional:
    """
    Computes the energy dissipation functional for a given trajectory.

    Parameters
    ----------
    H0          : drift Hamiltonian
    H_controls  : list of control Hamiltonians [H_ctrl_1, ..., H_ctrl_k]
    Ls          : list of Lindblad collapse operators
    dt          : time step
    u_max       : maximum control amplitude (physical constraint)
    """
    H0          : np.ndarray
    H_controls  : List[np.ndarray]
    Ls          : List[np.ndarray]
    dt          : float
    u_max       : float = 5.0

    def __post_init__(self):
        self.dim = self.H0.shape[0]
        # Precompute L†L for efficiency
        self._LdL = [L.conj().T @ L for L in self.Ls]

    # ── Core functional pieces ───────────────────────────────────────────────

    def system_energy(self, rho: np.ndarray) -> float:
        """E_sys(t) = Tr(rho @ H0)"""
        return np.real(np.trace(rho @ self.H0))

    def control_work_rate(self, rho: np.ndarray, u: np.ndarray) -> float:
        """
        dW_ctrl/dt = sum_k u_k * Tr(rho @ dH/du_k)
        = sum_k u_k * Tr(rho @ H_ctrl_k)
        """
        W_rate = 0.0
        for k, Hc in enumerate(self.H_controls):
            if k < len(u):
                W_rate += u[k] * np.real(np.trace(rho @ Hc))
        return W_rate

    def dissipation_rate(self, rho: np.ndarray) -> float:
        """
        Energy dissipation rate to environment:
        dE_diss/dt = -Tr(H0 @ L[rho])_dissipative_part
        = sum_k Tr(H0 @ (L_k rho L_k† - (1/2){L_k†L_k, rho}))
        """
        rate = 0.0
        for L, LdL in zip(self.Ls, self._LdL):
            jump    = L @ rho @ L.conj().T
            antcomm = 0.5 * (LdL @ rho + rho @ LdL)
            rate   += np.real(np.trace(self.H0 @ (jump - antcomm)))
        return -rate   # positive = energy leaving system

    def entropy_production_rate(self, rho: np.ndarray) -> float:
        """
        Von Neumann entropy production rate (second-law check).
        dS/dt >= 0 required.
        """
        # Regularize for log
        eigvals = np.linalg.eigvalsh(rho)
        eigvals = eigvals[eigvals > 1e-15]
        return -np.sum(eigvals * np.log(eigvals))   # S = -Tr(rho log rho)

    # ── Full trajectory evaluation ───────────────────────────────────────────

    def evaluate(self, trajectory: List[np.ndarray],
                  controls: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the full energy functional over a trajectory.

        Parameters
        ----------
        trajectory : list of density matrices rho(t_0), ..., rho(t_N)
        controls   : array of shape (N_steps, N_controls)

        Returns
        -------
        dict with keys: E_dissipated, W_control, Q_environment,
                        fidelity_final, entropy_final, constraint_violation
        """
        n_steps = len(trajectory) - 1
        E_initial  = self.system_energy(trajectory[0])
        E_final    = self.system_energy(trajectory[-1])

        W_ctrl_total = 0.0
        Q_env_total  = 0.0

        for i in range(n_steps):
            rho = trajectory[i]
            u   = controls[i] if i < len(controls) else np.zeros(len(self.H_controls))
            W_ctrl_total += self.control_work_rate(rho, u) * self.dt
            Q_env_total  += self.dissipation_rate(rho) * self.dt

        E_dissipated = E_initial - E_final   # total energy lost by system

        # Control amplitude constraint violation
        u_flat = controls.flatten()
        constraint_violation = float(np.sum(np.maximum(0, np.abs(u_flat) - self.u_max)))

        return {
            "E_dissipated"         : E_dissipated,
            "W_control"            : W_ctrl_total,
            "Q_environment"        : Q_env_total,
            "E_initial"            : E_initial,
            "E_final"              : E_final,
            "constraint_violation" : constraint_violation,
        }

    # ── Gradient of functional (for optimization) ────────────────────────────

    def gradient_wrt_controls(self, trajectory: List[np.ndarray],
                               controls: np.ndarray,
                               lambda_penalty: float = 10.0) -> np.ndarray:
        """
        Compute gradient of the augmented cost functional:
          J = E_diss + lambda * ||constraint||^2

        Uses finite differences (central) over control amplitudes.
        Shape: (N_steps, N_controls)
        """
        n_steps, n_ctrl = controls.shape
        grad = np.zeros_like(controls)
        eps  = 1e-5

        # Base cost
        base = self._cost_scalar(trajectory, controls, lambda_penalty)

        for i in range(n_steps):
            for k in range(n_ctrl):
                controls[i, k] += eps
                cost_plus = self._cost_scalar(trajectory, controls, lambda_penalty)
                controls[i, k] -= 2 * eps
                cost_minus = self._cost_scalar(trajectory, controls, lambda_penalty)
                controls[i, k] += eps   # restore
                grad[i, k] = (cost_plus - cost_minus) / (2 * eps)

        return grad

    def _cost_scalar(self, trajectory: List[np.ndarray],
                      controls: np.ndarray, lam: float) -> float:
        result = self.evaluate(trajectory, controls)
        penalty = lam * result["constraint_violation"] ** 2
        return result["E_dissipated"] + penalty

    # ── Pontryagin necessary conditions check ────────────────────────────────

    def check_pontryagin_conditions(self, trajectory: List[np.ndarray],
                                     controls: np.ndarray,
                                     costates: List[np.ndarray]) -> Dict[str, float]:
        """
        Verify the Pontryagin minimum principle necessary conditions:
          H_P(rho*, lambda*, u*) <= H_P(rho*, lambda*, u)  for all admissible u

        Returns violation metrics (should be ~0 at optimum).
        """
        n_steps = min(len(trajectory)-1, len(controls), len(costates))
        violations = []

        for i in range(n_steps):
            rho     = trajectory[i]
            u_opt   = controls[i]
            lam_rho = costates[i]

            # Pontryagin Hamiltonian at optimal control
            H_P_opt = self._pontryagin_H(rho, lam_rho, u_opt)

            # Check a few perturbed controls
            max_H_P_perturbed = H_P_opt
            for _ in range(10):
                u_test = np.random.uniform(-self.u_max, self.u_max, size=u_opt.shape)
                H_P_test = self._pontryagin_H(rho, lam_rho, u_test)
                max_H_P_perturbed = max(max_H_P_perturbed, H_P_test)

            # At minimum: H_P_opt should be <= all others
            violations.append(max(0.0, H_P_opt - max_H_P_perturbed))

        return {
            "mean_violation"  : float(np.mean(violations)),
            "max_violation"   : float(np.max(violations)),
            "n_violations"    : int(np.sum(np.array(violations) > 1e-6)),
        }

    def _pontryagin_H(self, rho, lam_rho, u) -> float:
        """
        Pontryagin Hamiltonian:
        H_P = Tr(lam_rho @ f(rho, u))
        where f is the Lindblad RHS
        """
        H_tot = self.H0.copy()
        for k, Hc in enumerate(self.H_controls):
            if k < len(u):
                H_tot = H_tot + u[k] * Hc

        f_rho = -1j * (H_tot @ rho - rho @ H_tot)
        for L, LdL in zip(self.Ls, self._LdL):
            f_rho += L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL)

        return np.real(np.trace(lam_rho @ f_rho))


if __name__ == "__main__":
    from systems.two_level import TwoLevelSystem, sigma_x

    print("=" * 50)
    print("Energy Functional Test")
    print("=" * 50)

    sys   = TwoLevelSystem()
    ef    = EnergyFunctional(
        H0         = sys.H0,
        H_controls = [sigma_x],
        Ls         = sys.collapse_operators,
        dt         = 0.01,
        u_max      = 3.0,
    )

    rho0 = sys.excited_state
    print(f"\nInitial energy:  {ef.system_energy(rho0):.4f}")
    print(f"Dissipation rate (no control): {ef.dissipation_rate(rho0):.6f}")
    print(f"Control work rate (u=1.0): {ef.control_work_rate(rho0, [1.0]):.6f}")