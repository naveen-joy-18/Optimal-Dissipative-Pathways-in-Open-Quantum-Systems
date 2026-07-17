"""
solver/basin_scan.py
=====================
Addresses reviewer point:

    "The authors mention a 'dominant basin of attraction' but do not prove
    landscape convexity. The 7.26% variance across random seeds is small,
    but it does not exclude the existence of deeper local minima."

What this does differently from the old n_trials=5 uniqueness check:
  1. Uses many more restarts (default n=50) with an explicit, reproducible
     seed per trial. MDRGrape's _warm_start() draws its initial controls
     via np.random.randn(...) *inside* optimize(), so seeding the global
     RNG right before construction is sufficient to diversify restarts --
     no change to grape_adapted.py needed.
  2. Separates INFEASIBLE trials (valid_solution=False, i.e. fidelity_min
     was never reached) from feasible ones before doing any clustering.
     MDRGrape.optimize() falls back to reporting min(history["E_diss"])
     for infeasible trials, which is an unconstrained-search artifact, not
     a comparable minimum -- mixing the two would corrupt the scan.
  3. CLUSTERS the converged E_diss values among feasible trials only,
     because a low variance computed *within* one basin says nothing
     about whether other basins exist elsewhere in the landscape.
  4. Reports a nuanced conclusion: how many distinct feasible minima were
     found, their relative depths/sizes in this discrete sample, and how
     many restarts were infeasible -- explicitly stating this is empirical
     evidence over the sampled initializations, not a convexity proof.

Drop this file in solver/basin_scan.py and see run_all.py for how it's wired
into Step 3.
"""

import numpy as np


def scan_local_minima(grape_cls, grape_kwargs, n_trials=50, seed0=0,
                       cluster_rtol=0.02, verbose=True):
    """
    Run `n_trials` independent GRAPE optimizations from different random
    initial guesses (via seeded global RNG) and report the distribution of
    converged min_E_diss values among feasible trials, clustered into
    apparent distinct minima.

    Parameters
    ----------
    grape_cls : class
        The GRAPE optimizer class (MDRGrape).
    grape_kwargs : dict
        kwargs used to construct grape_cls (same dict as elsewhere in
        run_all.py, e.g. `grape_kw`). Nothing extra needs to be injected --
        MDRGrape has no seed kwarg; global RNG seeding before construction
        is enough since _warm_start() runs inside optimize().
    n_trials : int
        Number of random restarts. Reviewer suggested >= 50.
    seed0 : int
        Base seed; trial i uses seed0 + i.
    cluster_rtol : float
        Relative tolerance for grouping converged E_diss values into the
        same cluster (basin). Two feasible results are considered the
        "same basin" if |E_i - E_j| / mean(E_i, E_j) < cluster_rtol.
    verbose : bool
        Print progress.

    Returns
    -------
    dict with:
        n_trials, n_feasible, n_infeasible, infeasible_fraction,
        E_values (feasible only), fidelities (feasible only), seeds_used,
        mean, std, cv_pct  -- computed over FEASIBLE trials only,
        clusters: list of {E_mean, count, fraction, members_idx},
            sorted by E_mean ascending (best/lowest dissipation first),
            fraction is relative to n_feasible, not n_trials,
        n_distinct_minima: len(clusters),
        dominant_cluster_fraction: fraction of FEASIBLE trials landing in
            the lowest-E cluster (the honest replacement for "dominant
            basin of attraction" -- a sample fraction, not a convexity claim),
        caveat: fixed text reminding the reader what this does/doesn't show.
    """
    E_values = []
    fidelities = []
    seeds_used = []
    n_infeasible = 0

    for i in range(n_trials):
        seed = seed0 + i
        seeds_used.append(seed)

        # Seed the global RNG so MDRGrape._warm_start()'s np.random.randn
        # call (inside optimize()) draws a different initial guess per trial.
        np.random.seed(seed)

        kw = dict(grape_kwargs)
        kw["verbose"] = False   # suppress MDRGrape's own per-iter printouts
        opt = grape_cls(**kw)
        result = opt.optimize()

        if not result.get("valid_solution", False):
            n_infeasible += 1
            if verbose:
                print(f"    trial {i} (seed={seed}): infeasible "
                      f"(fidelity_min not reached) -- excluded from clustering")
            continue

        E_values.append(float(result["min_E_diss"]))
        fidelities.append(float(result.get("best_fidelity", np.nan)))

        if verbose and (i + 1) % 10 == 0:
            print(f"    scan_local_minima: {i+1}/{n_trials} trials done "
                  f"({n_infeasible} infeasible so far)")

    n_feasible = len(E_values)
    E_values = np.array(E_values)
    fidelities = np.array(fidelities)

    if n_feasible == 0:
        raise RuntimeError(
            "basin_scan: all trials were infeasible (fidelity_min never "
            "reached). Cannot characterize the landscape without at least "
            "one feasible solution -- check T, u_max, max_iter, fidelity_min."
        )

    mean_E = float(np.mean(E_values))
    std_E = float(np.std(E_values))
    cv_pct = 100.0 * std_E / mean_E if mean_E != 0 else float("nan")

    clusters = _cluster_1d(E_values, rtol=cluster_rtol)
    clusters.sort(key=lambda c: c["E_mean"])
    for c in clusters:
        c["fraction"] = c["count"] / n_feasible   # relative to feasible trials

    dominant_fraction = clusters[0]["fraction"] if clusters else float("nan")
    infeasible_fraction = n_infeasible / n_trials

    caveat = (
        "This scan characterizes the distribution of local minima found "
        f"across {n_trials} random restarts ({n_feasible} feasible, "
        f"{n_infeasible} infeasible). A concentrated cluster with low "
        "intra-cluster variance indicates that cluster is easy to find and "
        "reproduce from many starting points -- it does NOT prove the "
        "landscape is convex, and it does not exclude the existence of "
        "deeper minima outside the sampled initialization distribution. "
        "Increasing n_trials tightens the empirical claim but never "
        "converts it into a proof."
    )

    if verbose:
        print(f"\n  Basin scan (n={n_trials}, feasible={n_feasible}, "
              f"infeasible={n_infeasible}):")
        print(f"    mean E_diss={mean_E:.6f}  std={std_E:.6f}  CV={cv_pct:.2f}%")
        print(f"  Distinct feasible clusters found: {len(clusters)}")
        for j, c in enumerate(clusters):
            print(f"    cluster {j}: E_mean={c['E_mean']:.6f}  "
                  f"n={c['count']}  ({100*c['fraction']:.1f}% of feasible trials)")
        print(f"  Dominant (lowest-E) cluster fraction: "
              f"{100*dominant_fraction:.1f}% of feasible trials")
        print(f"  Infeasible fraction: {100*infeasible_fraction:.1f}% of all trials")

    return {
        "n_trials": n_trials,
        "n_feasible": n_feasible,
        "n_infeasible": n_infeasible,
        "infeasible_fraction": infeasible_fraction,
        "E_values": E_values.tolist(),
        "fidelities": fidelities.tolist(),
        "seeds_used": seeds_used,
        "mean": mean_E,
        "std": std_E,
        "cv_pct": cv_pct,
        "clusters": clusters,
        "n_distinct_minima": len(clusters),
        "dominant_cluster_fraction": dominant_fraction,
        "caveat": caveat,
    }


def _cluster_1d(values, rtol):
    """
    Simple sequential clustering on a 1-D array of positive-ish values.
    Sorts values, then greedily groups adjacent points whose relative gap
    is below rtol. Good enough for reporting "how many distinct basins
    showed up," not intended as a general-purpose clustering algorithm.
    """
    order = np.argsort(values)
    sorted_vals = values[order]

    clusters = []
    current_members = [int(order[0])]
    current_vals = [float(sorted_vals[0])]

    for k in range(1, len(sorted_vals)):
        prev = sorted_vals[k - 1]
        cur = sorted_vals[k]
        denom = (prev + cur) / 2.0
        rel_gap = abs(cur - prev) / denom if denom != 0 else abs(cur - prev)

        if rel_gap < rtol:
            current_members.append(int(order[k]))
            current_vals.append(float(cur))
        else:
            clusters.append({
                "E_mean": float(np.mean(current_vals)),
                "count": len(current_members),
                "members_idx": current_members,
            })
            current_members = [int(order[k])]
            current_vals = [float(cur)]

    clusters.append({
        "E_mean": float(np.mean(current_vals)),
        "count": len(current_members),
        "members_idx": current_members,
    })

    return clusters
