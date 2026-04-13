"""
simulation/comparator.py
=========================
Compares three types of relaxation pathways:
  1. NATURAL   — spontaneous decay, no control (baseline)
  2. OPTIMAL   — MDR-GRAPE optimized (minimum dissipation)
  3. RANDOM    — random control pulses (sanity check)

This comparison is the central empirical demonstration of the MDR theorem.
Results saved to results/ for figure generation.
"""

import numpy as np
import json, os, sys
from typing import Dict, List
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.propagate import LindBladPropagator
from solver.grape_adapted import MDRGrape


class PathwayComparator:
    """
    Runs and compares multiple relaxation pathways for the MDR theorem.
    """

    def __init__(self, system, H_controls, T: float = 10.0,
                 n_steps: int = 200, n_random: int = 5, verbose: bool = True):
        self.system     = system
        self.H_controls = H_controls
        self.T          = T
        self.n_steps    = n_steps
        self.dt         = T / n_steps
        self.n_random   = n_random
        self.verbose    = verbose
        self.results    = {}

    # ── Pathway 1: Natural relaxation ────────────────────────────────────────

    def run_natural(self) -> Dict:
        if self.verbose:
            print("\n[1/3] Natural relaxation (no control)...")
        prop = LindBladPropagator(self.system.H0, self.system.collapse_operators,
                                   dt=self.dt)
        result = prop.propagate_natural(self.system.excited_state, self.n_steps,
                                         show_progress=self.verbose)
        self.results["natural"] = result
        if self.verbose:
            print(f"      E_dissipated = {result['E_dissipated']:.6f}")
        return result

    # ── Pathway 2: MDR-GRAPE optimal ─────────────────────────────────────────

    def run_optimal(self, grape_kwargs: dict = None) -> Dict:
        if self.verbose:
            print("\n[2/3] MDR-GRAPE optimal relaxation...")

        default_kw = dict(
            H0=self.system.H0,
            H_controls=self.H_controls,
            Ls=self.system.collapse_operators,
            rho_init=self.system.excited_state,
            rho_target=self.system.ground_state,
            T=self.T,
            n_steps=self.n_steps,
            u_max=2.0,
            fidelity_min=0.90,
            lr=0.005,
            max_iter=300,
            lambda_fid=20.0,
            lambda_ctrl=0.05,
            verbose=self.verbose,
        )
        if grape_kwargs:
            default_kw.update(grape_kwargs)

        solver = MDRGrape(**default_kw)
        opt    = solver.optimize()

        # Now propagate with optimal controls to get full trajectory data
        prop = LindBladPropagator(self.system.H0, self.system.collapse_operators,
                                   dt=self.dt)
        result = prop.propagate(
            self.system.excited_state, self.n_steps,
            controls=opt["optimal_controls"],
            H_controls=self.H_controls,
            label="optimal",
            show_progress=False,
        )
        result["optimal_controls"]  = opt["optimal_controls"]
        result["optimization_history"] = {
            "cost"     : opt["history"]["cost"],
            "E_diss"   : opt["history"]["E_diss"],
            "fidelity" : opt["history"]["fidelity"],
            "grad_norm": opt["history"]["grad_norm"],
        }
        result["fidelity"] = opt["final_fidelity"]

        self.results["optimal"] = result
        if self.verbose:
            print(f"\n      E_dissipated = {result['E_dissipated']:.6f}")
            print(f"      Fidelity     = {opt['final_fidelity']:.4f}")
        return result

    # ── Pathway 3: Random controls ───────────────────────────────────────────

    def run_random(self, u_max: float = 2.0) -> Dict:
        if self.verbose:
            print(f"\n[3/3] Random control pathways ({self.n_random} trials)...")

        prop      = LindBladPropagator(self.system.H0, self.system.collapse_operators,
                                        dt=self.dt)
        E_rand_list = []
        best_result = None
        best_E      = np.inf

        for trial in tqdm(range(self.n_random), desc="  Random trials",
                           disable=not self.verbose):
            # Random piecewise-constant controls
            ctrl = np.random.uniform(-u_max, u_max,
                                      size=(self.n_steps, len(self.H_controls)))
            result = prop.propagate(
                self.system.excited_state, self.n_steps,
                controls=ctrl, H_controls=self.H_controls,
                label=f"random_{trial}", show_progress=False,
            )
            E_rand_list.append(result["E_dissipated"])
            if result["E_dissipated"] < best_E:
                best_E      = result["E_dissipated"]
                best_result = result

        summary = {
            "label"          : "random",
            "E_mean"         : float(np.mean(E_rand_list)),
            "E_std"          : float(np.std(E_rand_list)),
            "E_min"          : float(np.min(E_rand_list)),
            "E_max"          : float(np.max(E_rand_list)),
            "E_all"          : E_rand_list,
            "best_trajectory": best_result,
        }
        # For plotting convenience expose top-level keys
        summary["times"]       = best_result["times"]
        summary["energies"]    = best_result["energies"]
        summary["entropies"]   = best_result["entropies"]
        summary["E_dissipated"]= float(np.mean(E_rand_list))

        self.results["random"] = summary
        if self.verbose:
            print(f"      E mean ± std = {summary['E_mean']:.4f} ± {summary['E_std']:.4f}")
            print(f"      E range      : [{summary['E_min']:.4f}, {summary['E_max']:.4f}]")
        return summary

    # ── Summary table ────────────────────────────────────────────────────────

    def print_summary(self):
        nat = self.results.get("natural", {})
        opt = self.results.get("optimal", {})
        rnd = self.results.get("random",  {})

        E_nat = nat.get("E_dissipated", float("nan"))
        E_opt = opt.get("E_dissipated", float("nan"))
        E_rnd = rnd.get("E_mean",       float("nan"))

        reduction = (1 - E_opt / E_nat) * 100 if E_nat > 0 else float("nan")

        print("\n" + "=" * 55)
        print("  PATHWAY COMPARISON SUMMARY")
        print("=" * 55)
        print(f"  {'Pathway':<20} {'E_diss':>10}  {'vs Natural':>12}")
        print("  " + "-" * 46)
        print(f"  {'Natural (baseline)':<20} {E_nat:>10.4f}  {'─':>12}")
        print(f"  {'MDR-Optimal':<20} {E_opt:>10.4f}  {reduction:>10.1f}% less")
        print(f"  {'Random (mean)':<20} {E_rnd:>10.4f}  "
              f"{'more' if E_rnd > E_nat else 'less':>12}")
        print("=" * 55)
        print(f"\n  MDR Theorem bound holds: {'✓ YES' if E_opt < E_nat else '✗ NO'}")

    # ── Save results ─────────────────────────────────────────────────────────

    def save_results(self, out_dir: str = "results"):
        os.makedirs(out_dir, exist_ok=True)

        def to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float64, np.float32, np.int64, np.int32)):
                return float(obj)
            if isinstance(obj, dict):
                return {k: to_serializable(v) for k, v in obj.items()
                        if k not in ("trajectory",)}  # skip raw rho arrays
            if isinstance(obj, list):
                return [to_serializable(i) for i in obj]
            return obj

        out = {k: to_serializable(v) for k, v in self.results.items()}
        path = os.path.join(out_dir, "comparison_results.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n  Results saved to: {path}")
        return path

    # ── Run all ───────────────────────────────────────────────────────────────

    def run_all(self, grape_kwargs: dict = None) -> Dict:
        print("\n" + "█" * 55)
        print("  PATHWAY COMPARATOR  —  MDR Theorem")
        print("█" * 55)
        self.run_natural()
        self.run_optimal(grape_kwargs)
        self.run_random()
        self.print_summary()
        return self.results


if __name__ == "__main__":
    from systems.two_level import TwoLevelSystem, sigma_x

    sys = TwoLevelSystem(omega0=1.0, gamma1=0.1, gamma2=0.05)
    comp = PathwayComparator(sys, [sigma_x], T=10.0, n_steps=150,
                              n_random=3, verbose=True)
    results = comp.run_all()
    comp.save_results("results")
