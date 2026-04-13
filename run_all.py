"""
run_all.py  [v2 — FIXED]
=========================
Three bugs fixed vs v1:
  1. Fidelity metric corrected (no longer aliases E_diss)
  2. Positivity-preserving integrator (Second Law compliance)
  3. T adjusted per gamma1 so ground state is reachable

Run from inside mdr_theorem_v2/ folder:
  python run_all.py

Outputs in results/:
  summary_report.txt
  comparison_results.json
  verification_report.json
  fig1_bloch_paths.svg
  fig2_energy_curves.svg
  fig3_landscape.svg
"""

import numpy as np
import json, os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from systems.two_level     import TwoLevelSystem, sigma_x
from solver.grape_adapted  import MDRGrape
from solver.verifier       import TheoremVerifier, T_min_for_gamma
from simulation.propagate  import LindBladPropagator
from simulation.comparator import PathwayComparator
from figures.bloch_paths   import generate_bloch_svg
from figures.energy_curves import generate_energy_svg
from figures.landscape     import generate_landscape_svg

os.makedirs("results", exist_ok=True)

def banner(t, c="═"): print(f"\n{c*60}\n  {t}\n{c*60}")
def step(n, t): print(f"\n  ▶  Step {n}: {t}")

# ── Config ────────────────────────────────────────────────────────────────────
GAMMA1  = 0.15    # stronger dissipation = more room to optimize
GAMMA2  = 0.05
OMEGA0  = 1.0
T       = T_min_for_gamma(GAMMA1)   # auto T = max(10, 4/gamma1) = 26.7
N_STEPS = max(200, int(T / 0.05))
U_MAX   = 3.0
F_MIN   = 0.90
LR      = 0.02
MAX_ITER= 500
L_FID   = None    # auto-scale
L_CTRL  = 0.01

print(f"\n  Config: gamma1={GAMMA1}  T={T:.1f}  n_steps={N_STEPS}")

t0 = time.time()

# ── Step 1: System ────────────────────────────────────────────────────────────
banner("STEP 1 — System")
qsys = TwoLevelSystem(omega0=OMEGA0, gamma1=GAMMA1, gamma2=GAMMA2)
print(f"  {qsys}")
print(f"  E_excited={qsys.energy(qsys.excited_state):.4f}  "
      f"E_ground={qsys.energy(qsys.ground_state):.4f}")
print(f"  T_min for this gamma1: {T:.1f}")

# ── Step 2: Pathway comparison ────────────────────────────────────────────────
banner("STEP 2 — Pathway comparison")

grape_kw = dict(
    H0=qsys.H0, H_controls=[sigma_x], Ls=qsys.collapse_operators,
    rho_init=qsys.excited_state, rho_target=qsys.ground_state,
    T=T, n_steps=N_STEPS, u_max=U_MAX, fidelity_min=F_MIN,
    lr=LR, max_iter=MAX_ITER, lambda_fid=L_FID, lambda_ctrl=L_CTRL,
)

comp = PathwayComparator(qsys, [sigma_x], T=T, n_steps=N_STEPS,
                          n_random=5, verbose=True)
comp_results = comp.run_all(grape_kwargs=grape_kw)
comp.save_results("results")

# ── Step 3: Verification ──────────────────────────────────────────────────────
banner("STEP 3 — Theorem verification")

opt_result = {
    "min_E_diss"         : comp_results["optimal"]["E_dissipated"],
    "optimal_trajectory" : comp_results["optimal"]["trajectory"],
}

verifier = TheoremVerifier(MDRGrape, qsys, n_trials=5, verbose=True)

step(3, "Second Law")
second_law = verifier.test_second_law(comp_results["optimal"]["trajectory"])

step(3, "MDR bound")
T_vals   = [T, T * 1.5, T * 2.0]
mdr_bound = verifier.test_mdr_bound(opt_result["min_E_diss"], T_vals, grape_kw)

step(3, "Uniqueness")
uniqueness = verifier.test_uniqueness(grape_kw)

step(3, "Parameter sweep")
gamma1_vals  = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
param_sweep  = verifier.test_parameter_sweep(gamma1_vals, grape_kw)

ver_report = {
    "uniqueness"     : uniqueness,
    "second_law"     : second_law,
    "mdr_bound"      : mdr_bound,
    "parameter_sweep": param_sweep,
    "summary": {
        "uniqueness_pass"  : uniqueness.get("uniqueness_pass",    False),
        "second_law_pass"  : second_law.get("second_law_pass",    False),
        "mdr_bound_pass"   : mdr_bound.get("all_pass",            False),
        "param_sweep_pass" : param_sweep.get("all_pass",          False),
    }
}

def ser(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.float64, np.float32)): return float(o)
    if isinstance(o, (np.int64, np.int32)): return int(o)
    if isinstance(o, (np.bool_, bool)): return bool(o)
    if isinstance(o, dict): return {k: ser(v) for k, v in o.items() if k not in ("trajectory",)}
    if isinstance(o, list): return [ser(i) for i in o]
    return o

with open("results/verification_report.json", "w") as f:
    json.dump(ser(ver_report), f, indent=2)
print("\n  Saved: results/verification_report.json")

# ── Step 4: Figures ───────────────────────────────────────────────────────────
banner("STEP 4 — Figures (SVG)")

nat = comp_results["natural"]
opt = comp_results["optimal"]
rnd = comp_results["random"]

step(4, "Fig 1 — Bloch paths")
if all("bloch_x" in d for d in (nat, opt, rnd)):
    generate_bloch_svg(nat, opt, rnd, "results/fig1_bloch_paths.svg")
else:
    print("  (bloch data absent in one or more pathways, skipping)")

step(4, "Fig 2 — Energy curves")
generate_energy_svg(nat, opt, rnd,
                     opt.get("optimization_history", {}),
                     "results/fig2_energy_curves.svg")

step(4, "Fig 3 — Landscape")
generate_landscape_svg(comp_results, ver_report, "results/fig3_landscape.svg")

# ── Step 5: Report ────────────────────────────────────────────────────────────
banner("STEP 5 — Summary")

elapsed = time.time() - t0
E_nat  = nat.get("E_dissipated", float("nan"))
E_opt  = opt.get("E_dissipated", float("nan"))
E_rnd  = rnd.get("E_mean",       float("nan"))
F_opt  = opt.get("fidelity",     float("nan"))
red    = (1 - E_opt/E_nat)*100 if E_nat > 0 else float("nan")
vs     = ver_report["summary"]

report = f"""
MDR THEOREM SIMULATION v2 — SUMMARY REPORT
============================================
Elapsed: {elapsed:.1f}s

SYSTEM
  omega0={OMEGA0}  gamma1={GAMMA1}  gamma2={GAMMA2}
  T={T:.1f} (auto from gamma1)  n_steps={N_STEPS}

PATHWAY COMPARISON
  Natural  E_diss = {E_nat:.6f}
  Optimal  E_diss = {E_opt:.6f}  (fidelity = {F_opt:.4f})
  Random   E_diss = {E_rnd:.6f}
  Reduction: {red:.2f}%
  MDR bound holds: {'YES' if E_opt < E_nat else 'NO'}

VERIFICATION
  Second Law   : {'PASS' if vs['second_law_pass']   else 'FAIL'}
  Uniqueness   : {'PASS' if vs['uniqueness_pass']   else 'FAIL'}
  MDR bound    : {'PASS' if vs['mdr_bound_pass']    else 'FAIL'}
  Param sweep  : {'PASS' if vs['param_sweep_pass']  else 'FAIL'}

OUTPUTS
  results/comparison_results.json
  results/verification_report.json
  results/fig1_bloch_paths.svg
  results/fig2_energy_curves.svg
  results/fig3_landscape.svg
  results/summary_report.txt
"""

print(report)
with open("results/summary_report.txt", "w") as f:
    f.write(report)

banner("DONE — share the results/ folder", "★")
print(f"  Time: {elapsed:.1f}s   Output: {os.path.abspath('results/')}\n")
