"""
run_all.py  [v3 — basin-of-attraction scan added]
==================================================
Changes vs v2:
  - Step 3 "Uniqueness" now also runs a systematic basin-of-attraction
    scan (n=50 random restarts, clustered) instead of relying on the old
    small-n uniqueness check alone. This addresses the reviewer note:

        "The authors mention a 'dominant basin of attraction' but do not
        prove landscape convexity. The 7.26% variance across random seeds
        is small, but it does not exclude the existence of deeper local
        minima. It would be prudent to nuance this point or perform a
        more systematic scan (e.g., n = 50 random initializations)."

  - The old uniqueness test is still run (kept for backward compatibility
    with anything downstream that expects `ver_report["uniqueness"]`),
    but the headline claim in the summary report now comes from the
    basin scan, with explicit language about what it does and doesn't show.

Everything else (Steps 1, 2, 4, 5, and all other verification tests) is
unchanged from v2.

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
from solver.basin_scan     import scan_local_minima
from solver.lambda_sensitivity import scan_lambda_fid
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

N_BASIN_TRIALS = 50   # reviewer-requested systematic scan (was n=5)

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

step(3, "Uniqueness (legacy small-n check, kept for compatibility)")
uniqueness = verifier.test_uniqueness(grape_kw)

step(3, f"Basin-of-attraction scan (n={N_BASIN_TRIALS} random restarts)")
basin_scan = scan_local_minima(
    MDRGrape, grape_kw, n_trials=N_BASIN_TRIALS, seed0=0,
    cluster_rtol=0.02, verbose=True,
)

step(3, "lambda_fid sensitivity analysis (soft vs. hard constraint)")
N_LAMBDA_TRIALS = 5   # restarts per lambda_fid grid point
lambda_scan = scan_lambda_fid(
    MDRGrape, grape_kw, lambda_values=None,
    n_trials_per_lambda=N_LAMBDA_TRIALS, seed0=0, verbose=True,
)

step(3, "Parameter sweep")
gamma1_vals  = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
param_sweep  = verifier.test_parameter_sweep(gamma1_vals, grape_kw)

ver_report = {
    "uniqueness"     : uniqueness,
    "basin_scan"     : basin_scan,
    "lambda_scan"    : lambda_scan,
    "second_law"     : second_law,
    "mdr_bound"      : mdr_bound,
    "parameter_sweep": param_sweep,
    "summary": {
        "uniqueness_pass"  : uniqueness.get("uniqueness_pass",    False),
        "second_law_pass"  : second_law.get("second_law_pass",    False),
        "mdr_bound_pass"   : mdr_bound.get("all_pass",            False),
        "param_sweep_pass" : param_sweep.get("all_pass",          False),
        "n_distinct_minima": basin_scan["n_distinct_minima"],
        "dominant_fraction": basin_scan["dominant_cluster_fraction"],
        "lambda_auto"          : lambda_scan["lambda_auto"],
        "lambda_critical"      : lambda_scan["lambda_critical"],
        "auto_lambda_status"   : lambda_scan["auto_lambda_status"],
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

n_min     = basin_scan["n_distinct_minima"]
n_feas    = basin_scan["n_feasible"]
n_infeas  = basin_scan["n_infeasible"]
infeas_pct= basin_scan["infeasible_fraction"] * 100
dom_frac  = basin_scan["dominant_cluster_fraction"] * 100
cv_pct    = basin_scan["cv_pct"]

basin_para = f"""
BASIN-OF-ATTRACTION SCAN (n={N_BASIN_TRIALS} random restarts)
  Feasible / infeasible restarts             : {n_feas} / {n_infeas} \
({infeas_pct:.1f}% failed to reach fidelity_min)
  Distinct local-minima clusters (feasible) : {n_min}
  Fraction of feasible restarts in lowest-E cluster : {dom_frac:.1f}%
  Coefficient of variation within that cluster      : {cv_pct:.2f}%

  NOTE: {dom_frac:.1f}% of {n_feas} feasible restarts converging to a common
  low-dissipation cluster is empirical evidence that this cluster is easy
  to find from diverse initializations. It is NOT a proof of landscape
  convexity, and it does not rule out deeper minima outside the sampled
  initialization distribution. {max(n_min - 1, 0)} other, higher-E cluster(s)
  were found among feasible restarts, indicating the landscape is not
  provably unimodal on the basis of this scan alone. Infeasible restarts
  ({n_infeas} of {N_BASIN_TRIALS}) were excluded from clustering since their
  reported E_diss is an unconstrained-search artifact, not a comparable
  minimum.
"""
print(basin_para)

lam_auto      = lambda_scan["lambda_auto"]
lam_crit      = lambda_scan["lambda_critical"]
lam_status    = lambda_scan["auto_lambda_status"]
lam_monotonic = lambda_scan["monotonic_feasibility"]

lam_crit_str = f"{lam_crit:.3f}" if lam_crit is not None else "not reached"

if lam_status == "at_or_above_critical":
    status_str = (
        f"the auto-scaled default ({lam_auto:.3f}) is AT OR ABOVE "
        f"lambda_critical ({lam_crit_str}) -- feasibility was 100% "
        f"across restarts at and above this threshold in the sweep."
    )
elif lam_status == "below_critical":
    status_str = (
        f"the auto-scaled default ({lam_auto:.3f}) is BELOW "
        f"lambda_critical ({lam_crit_str}) -- consider raising "
        f"lambda_fid, or fixing it explicitly rather than relying on "
        f"auto-scaling for this parameter regime."
    )
else:
    status_str = (
        f"no swept lambda_fid value reached 100% feasibility in "
        f"{N_LAMBDA_TRIALS} trials -- the swept range may need to extend "
        f"higher, or max_iter/T may be limiting convergence independent "
        f"of lambda_fid."
    )

lambda_para = f"""
LAMBDA_FID SENSITIVITY ANALYSIS ({len(lambda_scan['lambda_values'])} values x {N_LAMBDA_TRIALS} restarts each)
  Current auto-scaled lambda_fid : {lam_auto:.3f}
  lambda_critical (smallest fully-feasible grid point) : {lam_crit_str}
  Feasibility monotonic in lambda_fid across grid : {lam_monotonic}

  {status_str}

  NOTE: this sweep is an EMPIRICAL characterization of the soft fidelity
  penalty, not a proof. F >= F_min is enforced by a quadratic penalty
  term, (1-F)^2, weighted by lambda_fid -- no choice of lambda_fid makes
  this a hard constraint. The values above quantify, rather than assume,
  where the current default sits relative to the empirically observed
  feasibility threshold for this system's parameters.
"""
print(lambda_para)

report = f"""
MDR THEOREM SIMULATION v3 — SUMMARY REPORT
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
{basin_para}
{lambda_para}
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
