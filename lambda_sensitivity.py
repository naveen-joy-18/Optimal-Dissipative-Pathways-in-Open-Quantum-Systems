"""
solver/lambda_sensitivity.py
=============================
Addresses reviewer point:

    "Soft vs. Hard Fidelity Constraint: The authors use a penalty term
    (soft constraint) rather than a strict inequality constraint for
    fidelity. While the penalty is self-adaptive, the manuscript lacks
    justification for the choice of lambda_fid beyond initialization,
    and does not strictly guarantee that F >= F_min is respected at
    convergence. A sensitivity analysis with respect to lambda_fid is
    required."

What this module does
----------------------
MDRGrape's cost function is:

    J = E_diss + lambda_fid * (1 - F)^2 + lambda_ctrl * E_ctrl

This is a SOFT constraint: nothing in the optimization forces F >= F_min
at convergence, no matter how lambda_fid is chosen. The auto-scaling
formula in grape_adapted.py (lambda_fid = max(50, 10/E_scale) when
lambda_fid=None) is a heuristic, not a derived guarantee. The honest way
to "justify" that heuristic -- or to concede its limits -- is to sweep
lambda_fid empirically and report:

  1. Feasibility rate: fraction of restarts that reach valid_solution
     (F >= F_min at the best tracked point) for EACH lambda_fid value.
  2. The fidelity-vs-dissipation trade-off: as lambda_fid increases,
     feasibility should increase (fidelity is weighted more heavily)
     while achievable E_diss should not improve (less of the control
     budget is free to minimize energy) -- and this module flags cases
     where that expected monotonic trend breaks down.
  3. lambda_critical: the smallest swept lambda_fid at which feasibility
     saturates (100% over the trials run at that value) -- i.e. the
     practical operating threshold below which the soft constraint is
     empirically unreliable.
  4. Where the codebase's current auto-scaled lambda_fid sits relative
     to lambda_critical, which is the actual justification (or lack of
     one) for the default.
  5. An explicit, unambiguous statement that NONE of this constitutes a
     hard guarantee -- it is an empirical operating point. A true
     guarantee would require reformulating the problem with a strict
     inequality constraint (e.g. projected gradient onto the feasible
     set, or an augmented-Lagrangian / dual-ascent scheme that updates
     lambda_fid adaptively during optimization rather than fixing it
     up front). That reformulation is out of scope here; this module
     only characterizes the current soft-penalty formulation.

Drop this file in solver/lambda_sensitivity.py and see run_all.py for how
it's wired into Step 3.
"""

import numpy as np


def scan_lambda_fid(grape_cls, base_grape_kwargs, lambda_values=None,
                     n_trials_per_lambda=5, seed0=0, verbose=True):
    """
    Sweep lambda_fid and characterize feasibility / trade-off at each value.

    Parameters
    ----------
    grape_cls : class
        MDRGrape.
    base_grape_kwargs : dict
        The same kwargs dict used elsewhere (e.g. `grape_kw`). Its
        `lambda_fid` entry is overridden per sweep point below; the
        original dict is not mutated.
    lambda_values : list[float] or None
        Explicit lambda_fid values to test. If None, a log-spaced grid
        is built automatically around whatever the class's own
        auto-scaling formula produces for this problem (probed directly
        from a throwaway instance, not by duplicating the formula here,
        so this stays correct even if grape_adapted.py's auto-scale
        formula changes later).
    n_trials_per_lambda : int
        Random restarts per lambda_fid value (different seeds), so each
        point on the sweep is itself a small feasibility-rate estimate
        rather than a single noisy run.
    seed0 : int
        Base seed; trial i at a given lambda uses seed0 + i.
    verbose : bool
        Print progress.

    Returns
    -------
    dict with:
        lambda_auto: the codebase's current auto-scaled value (probed
            directly from MDRGrape, not recomputed here),
        lambda_values: the swept grid,
        per_lambda: list of per-lambda result dicts, each with
            lambda_fid, n_trials, n_feasible, feasibility_rate,
            mean_final_fidelity, mean_E_diss_if_feasible (or None),
            mean_violation_margin (mean of max(0, F_min - F_final) over
                infeasible trials; 0.0 if none infeasible),
        lambda_critical: smallest swept lambda_fid with feasibility_rate
            == 1.0, or None if no swept value achieved full feasibility,
        auto_lambda_status: one of
            "at_or_above_critical" / "below_critical" / "critical_undetermined",
        monotonic_feasibility: bool, whether feasibility_rate is
            non-decreasing across the sorted lambda grid (sanity check
            on the assumed trade-off; False is worth investigating,
            not necessarily wrong),
        caveat: fixed text on what a soft-penalty sweep does and does
            not establish.
    """
    F_min = base_grape_kwargs["fidelity_min"]

    # Probe the class's own auto-scaled lambda_fid for this exact problem,
    # rather than re-deriving the formula (keeps this module correct even
    # if grape_adapted.py's auto-scale rule changes).
    probe_kwargs = dict(base_grape_kwargs)
    probe_kwargs["lambda_fid"] = None
    probe_kwargs["verbose"] = False
    probe = grape_cls(**probe_kwargs)
    lambda_auto = float(probe.lambda_fid)

    if lambda_values is None:
        multipliers = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
        lambda_values = sorted(m * lambda_auto for m in multipliers)

    per_lambda = []

    for lam in lambda_values:
        n_feasible = 0
        finals = []
        E_feasible = []
        violation_margins = []

        for i in range(n_trials_per_lambda):
            seed = seed0 + i
            np.random.seed(seed)

            kw = dict(base_grape_kwargs)
            kw["lambda_fid"] = lam
            kw["verbose"] = False   # suppress MDRGrape's own per-iter printouts
            opt = grape_cls(**kw)
            result = opt.optimize()

            F_final = float(result.get("final_fidelity", np.nan))
            finals.append(F_final)

            if result.get("valid_solution", False):
                n_feasible += 1
                E_feasible.append(float(result["min_E_diss"]))
            else:
                violation_margins.append(max(0.0, F_min - F_final))

        feasibility_rate = n_feasible / n_trials_per_lambda
        mean_final_fidelity = float(np.mean(finals)) if finals else float("nan")
        mean_E_diss_if_feasible = (
            float(np.mean(E_feasible)) if E_feasible else None
        )
        mean_violation_margin = (
            float(np.mean(violation_margins)) if violation_margins else 0.0
        )

        per_lambda.append({
            "lambda_fid": float(lam),
            "n_trials": n_trials_per_lambda,
            "n_feasible": n_feasible,
            "feasibility_rate": feasibility_rate,
            "mean_final_fidelity": mean_final_fidelity,
            "mean_E_diss_if_feasible": mean_E_diss_if_feasible,
            "mean_violation_margin": mean_violation_margin,
        })

        if verbose:
            e_str = (f"{mean_E_diss_if_feasible:.6f}"
                      if mean_E_diss_if_feasible is not None else "n/a")
            print(f"    lambda_fid={lam:10.3f}  "
                  f"feasibility={feasibility_rate*100:5.1f}%  "
                  f"mean_F={mean_final_fidelity:.4f}  "
                  f"mean_E_diss|feasible={e_str}  "
                  f"mean_violation={mean_violation_margin:.4f}")

    # Smallest lambda with full feasibility across its trials
    lambda_critical = None
    for entry in per_lambda:
        if entry["feasibility_rate"] >= 1.0:
            lambda_critical = entry["lambda_fid"]
            break

    if lambda_critical is None:
        auto_lambda_status = "critical_undetermined"
    elif lambda_auto >= lambda_critical:
        auto_lambda_status = "at_or_above_critical"
    else:
        auto_lambda_status = "below_critical"

    rates = [e["feasibility_rate"] for e in per_lambda]
    monotonic_feasibility = all(
        rates[i] <= rates[i + 1] + 1e-9 for i in range(len(rates) - 1)
    )

    caveat = (
        "This sweep empirically characterizes feasibility (F >= F_min at "
        "convergence) as a function of lambda_fid, over a finite grid and "
        "a finite number of restarts per grid point. It does NOT prove that "
        "F >= F_min holds for all initializations at the chosen lambda_fid, "
        "and it does not establish a hard guarantee at any lambda_fid -- "
        "the penalty term (1-F)^2 remains a soft constraint by construction. "
        "A strict guarantee would require reformulating the optimization "
        "with an explicit inequality constraint (e.g. a projected-gradient "
        "or augmented-Lagrangian scheme with a dual variable updated during "
        "optimization, rather than a fixed penalty weight chosen up front)."
    )

    if verbose:
        print(f"\n  lambda_auto (current default) = {lambda_auto:.3f}")
        print(f"  lambda_critical (first 100%-feasible grid point) = "
              f"{lambda_critical if lambda_critical is not None else 'none found in grid'}")
        print(f"  auto_lambda_status: {auto_lambda_status}")
        print(f"  feasibility monotonic in lambda: {monotonic_feasibility}")

    return {
        "lambda_auto": lambda_auto,
        "lambda_values": [float(v) for v in lambda_values],
        "per_lambda": per_lambda,
        "lambda_critical": lambda_critical,
        "auto_lambda_status": auto_lambda_status,
        "monotonic_feasibility": monotonic_feasibility,
        "caveat": caveat,
    }
