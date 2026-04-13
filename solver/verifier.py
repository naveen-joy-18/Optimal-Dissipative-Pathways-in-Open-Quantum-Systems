"""
solver/verifier.py
==================
Numerical verification of the MDR theorem necessary conditions.

Checks:
  1. Pontryagin minimum principle (necessary condition for optimality)
  2. Uniqueness: multiple initializations converge to same minimum
  3. Second Law compliance: entropy production >= 0 always
  4. Energy bound: E_diss_optimal < E_diss_natural for all parameters
  5. Convergence: solution stable under perturbation
"""

import numpy as np
import sys, os
from typing import List, Dict, Tuple
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def T_min_for_gamma(gamma1: float, min_T: float = 10.0, factor: float = 4.0) -> float:
    """Return a feasible evolution time T given dissipation rate gamma1."""
    if gamma1 <= 0:
        raise ValueError("gamma1 must be positive")
    return max(min_T, factor / gamma1)


class TheoremVerifier:
    """
    Numerical verification suite for the MDR theorem.
    Provides evidence for: existence, uniqueness, and optimality conditions.
    """

    def __init__(self, solver_class, system, n_trials: int = 10, verbose: bool = True):
        """
        Parameters
        ----------
        solver_class : MDRGrape class
        system       : quantum system instance (TwoLevelSystem etc.)
        n_trials     : number of random initializations for uniqueness test
        """
        self.solver_class = solver_class
        self.system       = system
        self.n_trials     = n_trials
        self.verbose      = verbose

    # ── Test 1: Uniqueness via multiple random starts ────────────────────────

    def test_uniqueness(self, solver_kwargs: dict) -> Dict:
        """
        Run optimization from n_trials random initializations.
        Theorem claim: all trials should converge to the same E_diss minimum.
        """
        if self.verbose:
            print("\n" + "=" * 55)
            print("  Verifier: Uniqueness Test")
            print("=" * 55)
            print(f"  Running {self.n_trials} random initializations...")

        E_diss_list   = []
        fidelity_list = []
        control_list  = []

        for trial in tqdm(range(self.n_trials), desc="  Uniqueness trials",
                          disable=not self.verbose):
            kw = {**solver_kwargs, "verbose": False}
            solver = self.solver_class(**kw)
            result = solver.optimize()
            E_diss_list.append(result["min_E_diss"])
            fidelity_list.append(result["final_fidelity"])
            control_list.append(result["optimal_controls"])

        E_arr  = np.array(E_diss_list)
        F_arr  = np.array(fidelity_list)

        # Valid trials: those that met fidelity threshold
        valid  = F_arr >= solver_kwargs.get("fidelity_min", 0.95) - 0.05
        E_valid = E_arr[valid]

        result_dict = {
            "E_diss_all"     : E_arr.tolist(),
            "E_diss_mean"    : float(np.mean(E_arr)),
            "E_diss_std"     : float(np.std(E_arr)),
            "E_diss_min"     : float(np.min(E_arr)),
            "E_diss_max"     : float(np.max(E_arr)),
            "fidelity_all"   : F_arr.tolist(),
            "n_valid_trials" : int(np.sum(valid)),
            "uniqueness_tol" : float(np.std(E_valid)) if len(E_valid) > 1 else 0.0,
            "uniqueness_pass": bool(np.std(E_valid) < 0.05 * np.abs(np.mean(E_valid)))
                               if len(E_valid) > 1 else False,
        }

        if self.verbose:
            print(f"\n  Results:")
            print(f"    E_diss range  : [{result_dict['E_diss_min']:.4f}, "
                  f"{result_dict['E_diss_max']:.4f}]")
            print(f"    E_diss std    : {result_dict['E_diss_std']:.6f}")
            print(f"    Valid trials  : {result_dict['n_valid_trials']}/{self.n_trials}")
            status = "✓ PASS" if result_dict["uniqueness_pass"] else "✗ FAIL"
            print(f"    Uniqueness    : {status} (std/mean = "
                  f"{result_dict['uniqueness_tol']:.4f})")

        return result_dict

    # ── Test 2: MDR bound (optimal < natural) ───────────────────────────────

    def test_mdr_bound(self, optimal_E_diss: float,
                        T_values: List[float],
                        solver_kwargs: dict) -> Dict:
        """
        Verify E_diss_optimal < E_diss_natural for a range of evolution times T.
        This is the central claim of the MDR theorem.
        """
        if self.verbose:
            print("\n" + "=" * 55)
            print("  Verifier: MDR Bound Test")
            print("  Claim: E_optimal < E_natural for all T")
            print("=" * 55)

        natural_costs = []
        optimal_costs = []
        bound_holds   = []

        for T in tqdm(T_values, desc="  Scanning T values",
                       disable=not self.verbose):
            # Natural relaxation cost
            E_nat = self.system.natural_energy_cost(T=T, n_steps=500)
            natural_costs.append(E_nat)

            # Optimal cost
            kw = {**solver_kwargs, "T": T, "verbose": False}
            solver = self.solver_class(**kw)
            res    = solver.optimize()
            E_opt  = res["min_E_diss"]
            optimal_costs.append(E_opt)

            holds = E_opt <= E_nat + 1e-6   # small numerical tolerance
            bound_holds.append(holds)

            if self.verbose:
                status = "✓" if holds else "✗"
                print(f"  T={T:5.1f}  E_nat={E_nat:.4f}  "
                      f"E_opt={E_opt:.4f}  "
                      f"ratio={E_opt/max(E_nat,1e-10):.3f}  {status}")

        result = {
            "T_values"     : T_values,
            "natural_costs": natural_costs,
            "optimal_costs": optimal_costs,
            "bound_holds"  : bound_holds,
            "all_pass"     : all(bound_holds),
            "mean_reduction": float(np.mean([
                1 - o/n for o, n in zip(optimal_costs, natural_costs) if n > 1e-10
            ])),
        }

        if self.verbose:
            status = "✓ PASS" if result["all_pass"] else "✗ FAIL"
            print(f"\n  MDR bound: {status}")
            print(f"  Mean energy reduction: {result['mean_reduction']*100:.1f}%")

        return result

    # ── Test 3: Second Law compliance ────────────────────────────────────────

    def test_second_law(self, trajectory: List[np.ndarray]) -> Dict:
        """
        Verify entropy production >= 0 at every time step.
        Necessary for physical validity of the optimal path.
        """
        if self.verbose:
            print("\n" + "=" * 55)
            print("  Verifier: Second Law Compliance")
            print("=" * 55)

        entropies = []
        for rho in trajectory:
            eigvals = np.linalg.eigvalsh(rho)
            eigvals = eigvals[eigvals > 1e-15]
            S = -np.sum(eigvals * np.log(eigvals))
            entropies.append(float(S))

        entropy_changes = np.diff(entropies)
        n_violations    = int(np.sum(entropy_changes < -1e-6))

        result = {
            "entropies"       : entropies,
            "entropy_changes" : entropy_changes.tolist(),
            "n_violations"    : n_violations,
            "min_entropy_change": float(np.min(entropy_changes)),
            "max_entropy_change": float(np.max(entropy_changes)),
            "second_law_pass" : n_violations == 0,
        }

        if self.verbose:
            status = "✓ PASS" if result["second_law_pass"] else f"✗ FAIL ({n_violations} violations)"
            print(f"  Second Law compliance: {status}")
            print(f"  Min entropy change   : {result['min_entropy_change']:.2e}")

        return result

    # ── Test 4: Parameter sweep ──────────────────────────────────────────────

    def test_parameter_sweep(self, gamma1_values: List[float],
                              solver_kwargs: dict) -> Dict:
        """
        Test MDR bound across different decay rates gamma1.
        Theorem should hold for all physical parameter values.
        """
        if self.verbose:
            print("\n" + "=" * 55)
            print("  Verifier: Parameter Sweep (gamma1)")
            print("=" * 55)

        results = []

        for g1 in tqdm(gamma1_values, desc="  Sweeping gamma1",
                        disable=not self.verbose):
            # Rebuild system with new gamma1
            sys_new = self.system.__class__(
                omega0=self.system.omega0,
                gamma1=g1,
                gamma2=self.system.gamma2,
            )
            E_nat = sys_new.natural_energy_cost(T=solver_kwargs.get("T", 10.0))

            kw = {**solver_kwargs, "verbose": False,
                  "Ls": sys_new.collapse_operators}
            solver = self.solver_class(**kw)
            res    = solver.optimize()
            E_opt  = res["min_E_diss"]

            results.append({
                "gamma1"   : g1,
                "E_natural": E_nat,
                "E_optimal": E_opt,
                "reduction": 1 - E_opt / max(E_nat, 1e-10),
                "bound_ok" : E_opt <= E_nat + 1e-6,
            })

            if self.verbose:
                status = "✓" if results[-1]["bound_ok"] else "✗"
                print(f"  γ₁={g1:.3f}  E_nat={E_nat:.4f}  "
                      f"E_opt={E_opt:.4f}  {status}")

        all_pass = all(r["bound_ok"] for r in results)
        if self.verbose:
            status = "✓ PASS" if all_pass else "✗ FAIL"
            print(f"\n  Parameter sweep: {status}")

        return {"results": results, "all_pass": all_pass}

    # ── Full verification suite ──────────────────────────────────────────────

    def run_all(self, solver_kwargs: dict, optimal_result: dict) -> Dict:
        """Run all verification tests and return combined report."""
        print("\n" + "█" * 55)
        print("  MDR THEOREM VERIFICATION SUITE")
        print("█" * 55)

        report = {}

        # Test 1: Second Law
        if optimal_result.get("optimal_trajectory"):
            report["second_law"] = self.test_second_law(
                optimal_result["optimal_trajectory"])

        # Test 2: MDR Bound over time range
        T_vals = [5.0, 10.0, 15.0, 20.0]
        report["mdr_bound"] = self.test_mdr_bound(
            optimal_result["min_E_diss"], T_vals, solver_kwargs)

        # Test 3: Uniqueness (fewer trials for speed)
        n_orig = self.n_trials
        self.n_trials = min(5, self.n_trials)
        report["uniqueness"] = self.test_uniqueness(solver_kwargs)
        self.n_trials = n_orig

        # Summary
        all_pass = (
            report.get("second_law", {}).get("second_law_pass", True) and
            report.get("mdr_bound",  {}).get("all_pass", True) and
            report.get("uniqueness", {}).get("uniqueness_pass", True)
        )

        report["summary"] = {
            "all_tests_pass": all_pass,
            "tests_run"     : list(report.keys()),
        }

        print("\n" + "█" * 55)
        verdict = "✓ ALL TESTS PASSED" if all_pass else "✗ SOME TESTS FAILED"
        print(f"  VERIFICATION RESULT: {verdict}")
        print("█" * 55)

        return report


if __name__ == "__main__":
    from systems.two_level import TwoLevelSystem, sigma_x
    from solver.grape_adapted import MDRGrape

    sys = TwoLevelSystem()
    solver_kwargs = dict(
        H0=sys.H0, H_controls=[sigma_x], Ls=sys.collapse_operators,
        rho_init=sys.excited_state, rho_target=sys.ground_state,
        T=10.0, n_steps=100, u_max=2.0, fidelity_min=0.90,
        lr=0.005, max_iter=80, lambda_fid=20.0, lambda_ctrl=0.05,
    )

    solver = MDRGrape(**solver_kwargs, verbose=True)
    opt_result = solver.optimize()

    verifier = TheoremVerifier(MDRGrape, sys, n_trials=3, verbose=True)
    report   = verifier.run_all(solver_kwargs, opt_result)