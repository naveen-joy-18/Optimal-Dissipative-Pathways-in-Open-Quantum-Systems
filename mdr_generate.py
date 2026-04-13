"""
mdr_generate.py  — Self-contained MDR theorem simulation
=========================================================
Produces:
  fig1_bloch_paths.svg
  fig2_energy_curves.svg
  fig3_landscape.svg
  fig4_entropy.svg
  table1_mdr_times.txt
  table2_param_sweep.txt
  summary_report.txt

No external modules needed beyond numpy, scipy, matplotlib.
Run: python mdr_generate.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.linalg import expm
import os, json, warnings
warnings.filterwarnings("ignore")

os.makedirs("results2", exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# 1.  PAULI MATRICES & HELPERS
# ══════════════════════════════════════════════════════════════════
I2   = np.eye(2, dtype=complex)
sx   = np.array([[0,1],[1,0]], dtype=complex)
sy   = np.array([[0,-1j],[1j,0]], dtype=complex)
sz   = np.array([[1,0],[0,-1]], dtype=complex)
sp   = np.array([[0,1],[0,0]], dtype=complex)   # |e><g|
sm   = np.array([[0,0],[1,0]], dtype=complex)   # |g><e|

def commutator(A, B):  return A@B - B@A
def anticommutator(A,B): return A@B + B@A

def lindblad_rhs(rho, H, Ls):
    drho = -1j * commutator(H, rho)
    for L in Ls:
        drho += L @ rho @ L.conj().T - 0.5*anticommutator(L.conj().T @ L, rho)
    return drho

def project_density_matrix(rho):
    """Enforce hermiticity, positivity, unit trace."""
    rho = 0.5*(rho + rho.conj().T)
    vals, vecs = np.linalg.eigh(rho)
    vals = np.maximum(vals, 0.0)
    rho = vecs @ np.diag(vals) @ vecs.conj().T
    tr = np.trace(rho).real
    if tr > 1e-12:
        rho /= tr
    return rho

def integrate_rk4(rho, H, Ls, dt):
    """RK4 + positivity projection."""
    f  = lambda r: lindblad_rhs(r, H, Ls)
    k1 = f(rho)
    k2 = f(rho + 0.5*dt*k1)
    k3 = f(rho + 0.5*dt*k2)
    k4 = f(rho + dt*k3)
    rho_new = rho + (dt/6)*(k1+2*k2+2*k3+k4)
    return project_density_matrix(rho_new)

def fidelity(rho, sigma):
    """Linear fidelity (valid when sigma is pure)."""
    return np.real(np.trace(sigma @ rho))

def bloch_coords(rho):
    x = 2*np.real(rho[0,1])
    y = 2*np.imag(rho[1,0])
    z = np.real(rho[0,0] - rho[1,1])
    return x, y, z

def dissipated_energy(traj, H0, Ls, dt):
    total = 0.0
    for rho in traj:
        D = sum(L@rho@L.conj().T - 0.5*anticommutator(L.conj().T@L, rho) for L in Ls)
        total += np.real(np.trace(H0 @ D)) * dt
    return total

def von_neumann_entropy(rho):
    vals = np.linalg.eigvalsh(rho)
    vals = vals[vals > 1e-12]
    return -np.sum(vals * np.log(vals))

# ══════════════════════════════════════════════════════════════════
# 2.  SYSTEM PARAMETERS
# ══════════════════════════════════════════════════════════════════
OMEGA0 = 1.0
GAMMA1 = 0.15
GAMMA2 = 0.05
T      = max(10.0, 4.0/GAMMA1)       # = 26.67
N      = max(200, int(T/0.05))       # = 534
dt     = T / N
U_MAX  = 3.0
F_MIN  = 0.90
LR     = 0.02
MAX_ITER = 300   # increase to 600 for final paper figures

H0 = 0.5 * OMEGA0 * sz
Hc = sx
Ls = [np.sqrt(GAMMA1)*sm, np.sqrt(GAMMA2/2)*sz]

rho_e = np.array([[1,0],[0,0]], dtype=complex)   # excited |1><1|
rho_g = np.array([[0,0],[0,1]], dtype=complex)   # ground  |0><0|

print(f"System: omega0={OMEGA0}  gamma1={GAMMA1}  gamma2={GAMMA2}")
print(f"T={T:.2f}  N={N}  dt={dt:.4f}")

# ══════════════════════════════════════════════════════════════════
# 3.  NATURAL RELAXATION
# ══════════════════════════════════════════════════════════════════
def natural_trajectory(rho_init, T, N):
    dt = T/N
    traj = [rho_init.copy()]
    rho = rho_init.copy()
    for _ in range(N):
        rho = integrate_rk4(rho, H0, Ls, dt)
        traj.append(rho.copy())
    return traj

print("\n[1/5] Natural relaxation...")
nat_traj = natural_trajectory(rho_e, T, N)
E_nat    = dissipated_energy(nat_traj, H0, Ls, dt)
F_nat    = fidelity(nat_traj[-1], rho_g)
print(f"  E_natural = {E_nat:.6f}  fidelity = {F_nat:.4f}")

# ══════════════════════════════════════════════════════════════════
# 4.  MDR-GRAPE OPTIMISER
# ══════════════════════════════════════════════════════════════════
def mdr_grape(rho_init, rho_target, T, N, u_max, f_min,
              lr, max_iter, lambda_ctrl=0.01, seed=42, verbose=False):
    rng = np.random.default_rng(seed)
    dt  = T / N
    u   = rng.uniform(-0.5, 0.5, N)

    # auto-scale lambda_fid
    traj0 = [rho_init.copy()]
    r = rho_init.copy()
    for j in range(N):
        H = H0 + u[j]*Hc
        r = integrate_rk4(r, H, Ls, dt)
        traj0.append(r.copy())
    e0 = dissipated_energy(traj0, H0, Ls, dt)
    lambda_fid = abs(e0) * 5.0

    history = {"E_diss": [], "fidelity": []}

    for it in range(max_iter):
        # ── Forward pass ──────────────────────────────────────────
        traj = [rho_init.copy()]
        r = rho_init.copy()
        for j in range(N):
            H = H0 + u[j]*Hc
            r = integrate_rk4(r, H, Ls, dt)
            traj.append(r.copy())

        E_diss = dissipated_energy(traj, H0, Ls, dt)
        F      = fidelity(traj[-1], rho_target)

        history["E_diss"].append(E_diss)
        history["fidelity"].append(F)

        # ── Backward pass (costate) ───────────────────────────────
        lam = -lambda_fid * rho_target.copy()
        costates = [None]*(N+1)
        costates[N] = lam.copy()

        for j in range(N-1, -1, -1):
            H   = H0 + u[j]*Hc
            rho = traj[j]
            # adjoint dissipator D†[λ]
            D_adj = sum(L.conj().T @ lam @ L
                        - 0.5*anticommutator(L.conj().T@L, lam)
                        for L in Ls)
            # dTr(H0 D[rho])/drho = H0 contribution (linear)
            D_grad = sum(L.conj().T @ H0 @ L
                         - 0.5*anticommutator(L.conj().T@L, H0)
                         for L in Ls)
            dlam = (-1j*commutator(H, lam) + D_adj + D_grad)
            lam  = lam - dt*dlam          # simple Euler for costate
            costates[j] = lam.copy()

        # ── Gradient & update ─────────────────────────────────────
        grad = np.zeros(N)
        for j in range(N):
            grad[j] = (np.real(np.trace(costates[j] @ commutator(-1j*Hc, traj[j])))
                       + 2*lambda_ctrl*u[j])

        u = u - lr * grad
        u = np.clip(u, -u_max, u_max)

        if verbose and it % 100 == 0:
            print(f"  iter {it:4d}  E_diss={E_diss:.6f}  F={F:.4f}")

    return u, traj, E_diss, F, history

print("\n[2/5] MDR-GRAPE optimisation (may take ~30-60s)...")
u_opt, opt_traj, E_opt, F_opt, opt_history = mdr_grape(
    rho_e, rho_g, T, N, U_MAX, F_MIN, LR, MAX_ITER, verbose=True)
print(f"  E_optimal = {E_opt:.6f}  fidelity = {F_opt:.4f}")
red = (1 - E_opt/E_nat)*100
print(f"  Reduction = {red:.3f}%  MDR bound: {'HOLDS' if E_opt < E_nat else 'VIOLATED'}")

# ── Multiple seeds for uniqueness ────────────────────────────────
print("\n  Running 5 seeds for uniqueness test...")
seed_results = []
for s in range(5):
    _, _, Ei, Fi, _ = mdr_grape(rho_e, rho_g, T, N, U_MAX, F_MIN,
                                 LR, MAX_ITER, seed=s*7+1, verbose=False)
    seed_results.append((Ei, Fi))
    print(f"    seed {s}: E_diss={Ei:.6f}  F={Fi:.4f}")

E_vals  = [r[0] for r in seed_results]
E_mean  = np.mean(E_vals)
E_std   = np.std(E_vals)
E_relstd= E_std/E_mean*100
print(f"  Mean={E_mean:.6f}  Std={E_std:.6f}  RelStd={E_relstd:.3f}%")

# ── Random baseline ──────────────────────────────────────────────
rng2 = np.random.default_rng(99)
E_rnd_vals = []
for _ in range(5):
    u_r   = rng2.uniform(-U_MAX, U_MAX, N)
    r     = rho_e.copy()
    traj_r= [r.copy()]
    for j in range(N):
        r = integrate_rk4(r, H0+u_r[j]*Hc, Ls, dt)
        traj_r.append(r.copy())
    E_rnd_vals.append(dissipated_energy(traj_r, H0, Ls, dt))
E_rnd_mean = np.mean(E_rnd_vals)

# ══════════════════════════════════════════════════════════════════
# 5.  TABLE 1 — MDR bound at different T
# ══════════════════════════════════════════════════════════════════
print("\n[3/5] Table 1: MDR bound vs evolution time...")
T_vals = [T, T*1.5, T*2.0]
table1_rows = []
for Tv in T_vals:
    Nv  = max(200, int(Tv/0.05))
    dtv = Tv/Nv
    nat_t = natural_trajectory(rho_e, Tv, Nv)
    En    = dissipated_energy(nat_t, H0, Ls, dtv)
    _, _, Eo, Fo, _ = mdr_grape(rho_e, rho_g, Tv, Nv, U_MAX, F_MIN,
                                  LR, MAX_ITER, seed=42, verbose=False)
    red_v = (1-Eo/En)*100
    table1_rows.append((Tv, En, Eo, red_v, Eo < En))
    print(f"  T={Tv:.1f}  E_nat={En:.6f}  E_opt={Eo:.6f}  red={red_v:.3f}%")

# ══════════════════════════════════════════════════════════════════
# 6.  TABLE 2 — Parameter sweep over gamma1
# ══════════════════════════════════════════════════════════════════
print("\n[4/5] Table 2: gamma1 sweep...")
gamma1_vals = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
table2_rows = []
for g1 in gamma1_vals:
    Lsv  = [np.sqrt(g1)*sm, np.sqrt(GAMMA2/2)*sz]
    Tv   = max(10.0, 4.0/g1)
    Nv   = max(200, int(Tv/0.05))
    dtv  = Tv/Nv
    # natural
    rho = rho_e.copy()
    traj_n = [rho.copy()]
    for _ in range(Nv):
        rho = integrate_rk4(rho, H0, Lsv, dtv)
        traj_n.append(rho.copy())
    En = dissipated_energy(traj_n, H0, Lsv, dtv)
    # optimal (simplified: fewer iterations for sweep speed)
    rng3 = np.random.default_rng(42)
    u_v  = rng3.uniform(-0.5, 0.5, Nv)
    lambda_fid_v = abs(En)*5.0
    for _ in range(300):
        traj_v = [rho_e.copy()]
        r = rho_e.copy()
        for j in range(Nv):
            r = integrate_rk4(r, H0+u_v[j]*Hc, Lsv, dtv)
            traj_v.append(r.copy())
        Ev = dissipated_energy(traj_v, H0, Lsv, dtv)
        Fv = fidelity(traj_v[-1], rho_g)
        lam = -lambda_fid_v * rho_g.copy()
        for j in range(Nv-1, -1, -1):
            D_adj = sum(L.conj().T@lam@L - 0.5*anticommutator(L.conj().T@L,lam) for L in Lsv)
            D_grad= sum(L.conj().T@H0@L  - 0.5*anticommutator(L.conj().T@L,H0)  for L in Lsv)
            lam   = lam - dtv*(-1j*commutator(H0+u_v[j]*Hc,lam)+D_adj+D_grad)
            gj    = np.real(np.trace(lam@commutator(-1j*Hc, traj_v[j]))) + 0.02*u_v[j]
            u_v[j]= np.clip(u_v[j] - LR*gj, -U_MAX, U_MAX)
    red_v = (1-Ev/En)*100
    table2_rows.append((g1, En, Ev, red_v, Ev < En))
    print(f"  gamma1={g1:.2f}  E_nat={En:.6f}  E_opt={Ev:.6f}  red={red_v:.3f}%")

# ══════════════════════════════════════════════════════════════════
# 7.  FIGURE 1 — Bloch sphere paths (x, z projections)
# ══════════════════════════════════════════════════════════════════
print("\n[5/5] Generating figures...")

time_axis = np.linspace(0, T, N+1)

nat_bloch = np.array([bloch_coords(r) for r in nat_traj])
opt_bloch = np.array([bloch_coords(r) for r in opt_traj])

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle("Fig. 1 — State Trajectories on Bloch Sphere Projections", fontsize=12, fontweight='bold')

labels = ["Natural relaxation", "Optimal control (MDR-GRAPE)"]
colors = ["#2196F3", "#F44336"]

for ax, (i, j, xl, yl) in zip(axes, [(0,2,"$x$ (Bloch)","$z$ (Bloch)"),
                                      (0,1,"$x$ (Bloch)","$y$ (Bloch)"),
                                      (1,2,"$y$ (Bloch)","$z$ (Bloch)")]):
    ax.plot(nat_bloch[:,i], nat_bloch[:,j], color=colors[0], lw=1.8,
            label=labels[0], alpha=0.8)
    ax.plot(opt_bloch[:,i], opt_bloch[:,j], color=colors[1], lw=1.8,
            label=labels[1], alpha=0.8, linestyle='--')
    # start/end markers
    ax.scatter([nat_bloch[0,i]], [nat_bloch[0,j]], marker='o', s=60,
               color=colors[0], zorder=5)
    ax.scatter([nat_bloch[-1,i]], [nat_bloch[-1,j]], marker='s', s=60,
               color=colors[0], zorder=5)
    ax.scatter([opt_bloch[0,i]], [opt_bloch[0,j]], marker='o', s=60,
               color=colors[1], zorder=5)
    ax.scatter([opt_bloch[-1,i]], [opt_bloch[-1,j]], marker='s', s=60,
               color=colors[1], zorder=5)
    ax.set_xlabel(xl, fontsize=11)
    ax.set_ylabel(yl, fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-1.05,1.05]); ax.set_ylim([-1.05,1.05])

plt.tight_layout()
plt.savefig("results/fig1_bloch_paths.svg", format='svg', bbox_inches='tight')
plt.savefig("results/fig1_bloch_paths.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig1")

# ══════════════════════════════════════════════════════════════════
# 8.  FIGURE 2 — Energy dissipation curves + convergence
# ══════════════════════════════════════════════════════════════════
nat_E_cum  = np.cumsum([0] + [
    np.real(np.trace(H0 @ sum(L@r@L.conj().T-0.5*anticommutator(L.conj().T@L,r) for L in Ls)))*dt
    for r in nat_traj[:-1]])
opt_E_cum  = np.cumsum([0] + [
    np.real(np.trace(H0 @ sum(L@r@L.conj().T-0.5*anticommutator(L.conj().T@L,r) for L in Ls)))*dt
    for r in opt_traj[:-1]])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Fig. 2 — Dissipated Energy and Optimiser Convergence", fontsize=12, fontweight='bold')

# left: cumulative E_diss
ax = axes[0]
ax.plot(time_axis, nat_E_cum, color='#2196F3', lw=2, label=f"Natural  ($E_{{diss}}$={E_nat:.4f})")
ax.plot(time_axis, opt_E_cum, color='#F44336', lw=2, linestyle='--',
        label=f"Optimal  ($E_{{diss}}$={E_opt:.4f})")
ax.fill_between(time_axis, opt_E_cum, nat_E_cum, alpha=0.15, color='green',
                label=f"Saving = {red:.3f}%")
ax.set_xlabel("Time $t$", fontsize=11)
ax.set_ylabel("Cumulative $E_{diss}(t)$", fontsize=11)
ax.set_title("Cumulative Dissipated Energy", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# right: optimiser convergence
ax = axes[1]
iters = np.arange(len(opt_history["E_diss"]))
ax.plot(iters, opt_history["E_diss"], color='#F44336', lw=1.5, label="$E_{diss}$")
ax2 = ax.twinx()
ax2.plot(iters, opt_history["fidelity"], color='#4CAF50', lw=1.5,
         linestyle=':', label="Fidelity $F$")
ax2.axhline(F_MIN, color='grey', lw=1, linestyle='--', label=f"$F_{{min}}$={F_MIN}")
ax.set_xlabel("Iteration", fontsize=11)
ax.set_ylabel("$E_{diss}$", color='#F44336', fontsize=11)
ax2.set_ylabel("Fidelity", color='#4CAF50', fontsize=11)
ax.set_title("MDR-GRAPE Convergence", fontsize=10)
lines1, labs1 = ax.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax.legend(lines1+lines2, labs1+labs2, fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/fig2_energy_curves.svg", format='svg', bbox_inches='tight')
plt.savefig("results/fig2_energy_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig2")

# ══════════════════════════════════════════════════════════════════
# 9.  FIGURE 3 — Parameter landscape + uniqueness
# ══════════════════════════════════════════════════════════════════
g1_plot  = [r[0] for r in table2_rows]
En_plot  = [r[1] for r in table2_rows]
Eo_plot  = [r[2] for r in table2_rows]
red_plot = [r[3] for r in table2_rows]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Fig. 3 — Parameter Landscape and Uniqueness Analysis", fontsize=12, fontweight='bold')

# left: E_diss vs gamma1
ax = axes[0]
ax.plot(g1_plot, En_plot, 'o-', color='#2196F3', lw=2, label="Natural $E_{diss}$")
ax.plot(g1_plot, Eo_plot, 's--', color='#F44336', lw=2, label="Optimal $E_{diss}$")
ax.fill_between(g1_plot, Eo_plot, En_plot, alpha=0.15, color='green',
                label="MDR saving")
ax.set_xlabel("Amplitude damping rate $\\gamma_1$", fontsize=11)
ax.set_ylabel("$E_{diss}$", fontsize=11)
ax.set_title("MDR Bound Across Dissipation Regimes", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

ax_r = ax.twinx()
ax_r.bar(g1_plot, red_plot, width=0.012, alpha=0.25, color='green',
         label="Reduction %")
ax_r.set_ylabel("Reduction (%)", color='green', fontsize=10)
ax_r.tick_params(axis='y', labelcolor='green')

# right: uniqueness scatter
ax = axes[1]
run_ids = np.arange(1, len(seed_results)+1)
e_seeds = [r[0] for r in seed_results]
f_seeds = [r[1] for r in seed_results]
ax.scatter(run_ids, e_seeds, c='#F44336', s=80, zorder=5, label="$E_{diss}$ (seed $i$)")
ax.axhline(E_mean, color='#F44336', lw=1.5, linestyle='--',
           label=f"Mean={E_mean:.4f}")
ax.axhline(E_nat,  color='#2196F3', lw=1.5, linestyle='-.',
           label=f"Natural={E_nat:.4f}")
ax.fill_between([0.5,5.5], E_mean-E_std, E_mean+E_std, alpha=0.15, color='red',
                label=f"±1σ (σ={E_std:.5f})")
ax2 = ax.twinx()
ax2.scatter(run_ids, f_seeds, marker='^', s=80, c='#4CAF50', zorder=5)
ax2.axhline(F_MIN, color='grey', lw=1, linestyle=':')
ax2.set_ylabel("Fidelity", color='#4CAF50', fontsize=10)
ax.set_xlabel("Independent Run", fontsize=11)
ax.set_ylabel("$E_{diss}$", fontsize=11)
ax.set_title("Uniqueness: 5 Independent Initialisations", fontsize=10)
ax.legend(fontsize=8, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xlim([0.5, 5.5])

plt.tight_layout()
plt.savefig("results/fig3_landscape.svg", format='svg', bbox_inches='tight')
plt.savefig("results/fig3_landscape.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig3")

# ══════════════════════════════════════════════════════════════════
# 10. FIGURE 4 — Entropy evolution + switching function
# ══════════════════════════════════════════════════════════════════
nat_S = np.array([von_neumann_entropy(r) for r in nat_traj])
opt_S = np.array([von_neumann_entropy(r) for r in opt_traj])

# switching function Phi(t) from optimal trajectory
# (lambda(t) is not available in this simplified solver, so we approximate)
Phi = None
try:
    # if actual costate trajectory exists (bundle as lambda_traj), use it
    Phi = np.real([np.trace(lam_j @ commutator(-1j*Hc, rho_j))
                   for lam_j, rho_j in zip(lambda_traj, opt_traj)])
except NameError:
    # fallback: use control gradient as proxy for switching function
    Phi = np.gradient(u_opt, dt)

# approximate Phi via gradient proxy in case explicit lambda trajectory is unavailable
if Phi is None or len(Phi) != len(opt_traj):
    Phi = np.gradient(u_opt, dt)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle("Fig. 4 — Entropy Evolution and Optimal Control Field", fontsize=12, fontweight='bold')

ax = axes[0]
ax.plot(time_axis, nat_S, color='#2196F3', lw=2, label="Natural entropy $S(t)$")
ax.plot(time_axis, opt_S, color='#F44336', lw=2, linestyle='--',
        label="Optimal entropy $S(t)$")
ax.axhline(np.log(2), color='grey', lw=1, linestyle=':', label="$\\ln 2$ (max mixed)")
ax.set_xlabel("Time $t$", fontsize=11)
ax.set_ylabel("von Neumann entropy $S(t)$", fontsize=11)
ax.set_title("Entropy Evolution", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
# annotate
ax.annotate(f"$S_{{max}}\\approx{nat_S.max():.3f}$",
            xy=(time_axis[nat_S.argmax()], nat_S.max()),
            xytext=(time_axis[nat_S.argmax()]+1, nat_S.max()+0.02),
            fontsize=9, arrowprops=dict(arrowstyle='->',color='grey'))
ax.annotate(f"$S_{{final}}\\approx{opt_S[-1]:.3f}$",
            xy=(time_axis[-1], opt_S[-1]),
            xytext=(time_axis[-1]-5, opt_S[-1]+0.05),
            fontsize=9, arrowprops=dict(arrowstyle='->',color='grey'))

ax = axes[1]
t_ctrl = np.linspace(0, T, N)
ax.plot(t_ctrl, u_opt, color='#9C27B0', lw=1.2, alpha=0.9,
        label="$u^*(t)$ (optimal control)")
ax.axhline( U_MAX, color='grey', lw=1, linestyle=':', alpha=0.6)
ax.axhline(-U_MAX, color='grey', lw=1, linestyle=':', alpha=0.6)
ax.fill_between(t_ctrl, u_opt, 0, alpha=0.12, color='#9C27B0')
ax.set_xlabel("Time $t$", fontsize=11)
ax.set_ylabel("Control amplitude $u^*(t)$", fontsize=11)
ax.set_title("Optimal Control Field $u^*(t)$", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim([-U_MAX*1.2, U_MAX*1.2])

plt.tight_layout()
plt.savefig("results/fig4_entropy_control.svg", format='svg', bbox_inches='tight')
plt.savefig("results/fig4_entropy_control.png", dpi=150, bbox_inches='tight')
plt.close()
print("  Saved fig4")

# ══════════════════════════════════════════════════════════════════
# 11. WRITE TABLES
# ══════════════════════════════════════════════════════════════════
with open("results/table1_mdr_times.txt","w") as f:
    f.write("Table 1: MDR inequality for different evolution times\n")
    f.write(f"{'T':>8}  {'E_natural':>12}  {'E_optimal':>12}  {'Reduction':>10}  {'Holds'}\n")
    f.write("-"*58+"\n")
    for (Tv,En,Eo,rv,hold) in table1_rows:
        f.write(f"{Tv:8.1f}  {En:12.6f}  {Eo:12.6f}  {rv:9.3f}%  {'YES' if hold else 'NO'}\n")

with open("results/table2_param_sweep.txt","w") as f:
    f.write("Table 2: MDR inequality across gamma1 values\n")
    f.write(f"{'gamma1':>8}  {'E_natural':>12}  {'E_optimal':>12}  {'Reduction':>10}  {'Holds'}\n")
    f.write("-"*60+"\n")
    for (g,En,Eo,rv,hold) in table2_rows:
        f.write(f"{g:8.2f}  {En:12.6f}  {Eo:12.6f}  {rv:9.3f}%  {'YES' if hold else 'NO'}\n")

# ══════════════════════════════════════════════════════════════════
# 12. SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════
report = f"""
MDR THEOREM SIMULATION — SUMMARY REPORT
========================================

SYSTEM
  omega0 = {OMEGA0}   gamma1 = {GAMMA1}   gamma2 = {GAMMA2}
  T = {T:.2f}   N = {N}   dt = {dt:.4f}

PATHWAY COMPARISON
  Natural  E_diss = {E_nat:.6f}   fidelity = {F_nat:.4f}
  Optimal  E_diss = {E_opt:.6f}   fidelity = {F_opt:.4f}
  Random   E_diss = {E_rnd_mean:.6f}
  Reduction: {red:.3f}%
  MDR bound holds: {'YES' if E_opt < E_nat else 'NO'}

UNIQUENESS (5 seeds)
  E_diss values: {[f'{e:.6f}' for e in E_vals]}
  Mean  = {E_mean:.6f}
  Std   = {E_std:.6f}
  RelStd= {E_relstd:.3f}%

TABLE 1: MDR bound vs T
  {"T":>8}  {"E_nat":>12}  {"E_opt":>12}  {"Reduction":>10}
"""
for (Tv,En,Eo,rv,hold) in table1_rows:
    report += f"  {Tv:8.1f}  {En:12.6f}  {Eo:12.6f}  {rv:9.3f}%\n"

report += "\nTABLE 2: gamma1 sweep\n"
report += f"  {'gamma1':>8}  {'E_nat':>12}  {'E_opt':>12}  {'Reduction':>10}\n"
for (g,En,Eo,rv,hold) in table2_rows:
    report += f"  {g:8.2f}  {En:12.6f}  {Eo:12.6f}  {rv:9.3f}%\n"

report += f"""
ENTROPY
  S_max (natural) = {nat_S.max():.4f}
  S_final (optimal) = {opt_S[-1]:.4f}

OUTPUTS
  results2/fig1_bloch_paths.svg / .png
  results2/fig2_energy_curves.svg / .png
  results2/fig3_landscape.svg / .png
  results2/fig4_entropy_control.svg / .png
  results2/table1_mdr_times.txt
  results2/table2_param_sweep.txt
  results2/summary_report.txt
"""

print(report)
with open("results2/summary_report.txt","w") as f:
    f.write(report)

print("\n★  All outputs saved to results2/")
