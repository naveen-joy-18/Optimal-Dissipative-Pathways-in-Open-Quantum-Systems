"""
figures/bloch_paths.py
======================
Generates SVG figure showing Bloch sphere trajectories for:
  - Natural relaxation path
  - MDR-optimal path
  - Random path
Projected onto the xz-plane (Bloch sphere side view).
Output: results/fig1_bloch_paths.svg
"""

import numpy as np
import sys, os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _to_svg_coords(x: float, z: float,
                    cx: float, cy: float, R: float):
    """Map Bloch (x, z) in [-1,1] to SVG pixel coordinates."""
    sx = cx + x * R
    sy = cy - z * R   # SVG y-axis is flipped
    return sx, sy


def path_to_svg_polyline(xs, zs, cx, cy, R, color, width, dash=""):
    """Convert arrays of (x, z) Bloch coords to an SVG polyline string."""
    pts = " ".join(f"{_to_svg_coords(x, z, cx, cy, R)[0]:.2f},"
                   f"{_to_svg_coords(x, z, cx, cy, R)[1]:.2f}"
                   for x, z in zip(xs, zs))
    dash_attr = f'stroke-dasharray="{dash}"' if dash else ""
    return (f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" '
            f'stroke-linejoin="round" {dash_attr} opacity="0.9"/>')


def generate_bloch_svg(nat_data: dict, opt_data: dict, rnd_data: dict,
                        out_path: str):
    """
    Generate Bloch sphere projection SVG.

    nat_data, opt_data, rnd_data must have keys:
      bloch_x, bloch_y, bloch_z  (numpy arrays or lists)
    """
    # ── Layout constants ────────────────────────────────────────────────────
    W, H   = 800, 620
    cx, cy = 200, 310   # center of Bloch sphere
    R      = 200        # sphere radius in px
    margin_right = 320  # legend + annotation area

    # Downsample for SVG size
    def ds(arr, n=120):
        arr = np.asarray(arr)
        idx = np.linspace(0, len(arr)-1, min(n, len(arr))).astype(int)
        return arr[idx]

    nat_x = ds(nat_data["bloch_x"]); nat_z = ds(nat_data["bloch_z"])
    opt_x = ds(opt_data["bloch_x"]); opt_z = ds(opt_data["bloch_z"])
    rnd_x = ds(rnd_data["bloch_x"]); rnd_z = ds(rnd_data["bloch_z"])

    # ── Colors ──────────────────────────────────────────────────────────────
    C_nat = "#5F5E5A"     # gray  — natural
    C_opt = "#0F6E56"     # teal  — optimal
    C_rnd = "#993C1D"     # coral — random

    # ── SVG start ───────────────────────────────────────────────────────────
    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    lines.append('<defs>')
    lines.append('  <marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" '
                 'markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
                 '<path d="M2 1L8 5L2 9" fill="none" stroke="#888780" '
                 'stroke-width="1.5" stroke-linecap="round"/></marker>')
    lines.append('</defs>')

    # ── Background ───────────────────────────────────────────────────────────
    lines.append(f'<rect width="{W}" height="{H}" fill="#FAFAF8"/>')

    # ── Title ────────────────────────────────────────────────────────────────
    lines.append(f'<text x="30" y="38" font-family="serif" font-size="17" '
                 f'font-weight="500" fill="#2C2C2A">'
                 f'Fig. 1 — Bloch sphere relaxation paths (xz projection)</text>')
    lines.append(f'<text x="30" y="58" font-family="sans-serif" font-size="12" '
                 f'fill="#5F5E5A">'
                 f'Two-level system: |e⟩ → |g⟩   '
                 f'ω₀=1.0  γ₁=0.1  γ₂=0.05</text>')

    # ── Bloch sphere circle ──────────────────────────────────────────────────
    lines.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" '
                 f'fill="#F1EFE8" stroke="#B4B2A9" stroke-width="1.2"/>')

    # Equator (dashed)
    lines.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{R}" ry="{int(R*0.18)}" '
                 f'fill="none" stroke="#B4B2A9" stroke-width="0.8" '
                 f'stroke-dasharray="4 4"/>')

    # Axes
    # z-axis (vertical)
    lines.append(f'<line x1="{cx}" y1="{cy-R-20}" x2="{cx}" y2="{cy+R+20}" '
                 f'stroke="#888780" stroke-width="1" marker-end="url(#ah)"/>')
    # x-axis (horizontal)
    lines.append(f'<line x1="{cx-R-20}" y1="{cy}" x2="{cx+R+20}" y2="{cy}" '
                 f'stroke="#888780" stroke-width="1" marker-end="url(#ah)"/>')

    # Axis labels
    lines.append(f'<text x="{cx+6}" y="{cy-R-24}" font-family="serif" '
                 f'font-size="14" fill="#444441">z</text>')
    lines.append(f'<text x="{cx+R+24}" y="{cy+4}" font-family="serif" '
                 f'font-size="14" fill="#444441">x</text>')

    # Pole labels
    lines.append(f'<text x="{cx-14}" y="{cy-R-6}" font-family="sans-serif" '
                 f'font-size="11" fill="#3c3489">|e⟩</text>')
    lines.append(f'<text x="{cx-14}" y="{cy+R+18}" font-family="sans-serif" '
                 f'font-size="11" fill="#0C447C">|g⟩</text>')

    # North/South pole dots
    lines.append(f'<circle cx="{cx}" cy="{cy-R}" r="4" fill="#3c3489"/>')
    lines.append(f'<circle cx="{cx}" cy="{cy+R}" r="4" fill="#0C447C"/>')

    # ── Trajectories ─────────────────────────────────────────────────────────
    # Random (behind, dashed)
    lines.append(path_to_svg_polyline(rnd_x, rnd_z, cx, cy, R,
                                       C_rnd, 1.5, dash="5 4"))
    # Natural
    lines.append(path_to_svg_polyline(nat_x, nat_z, cx, cy, R, C_nat, 2.0))
    # Optimal (front, thicker)
    lines.append(path_to_svg_polyline(opt_x, opt_z, cx, cy, R, C_opt, 2.8))

    # Start / end markers
    def dot(x, z, color, r=5):
        sx, sy = _to_svg_coords(x, z, cx, cy, R)
        return (f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="{r}" '
                f'fill="{color}" stroke="white" stroke-width="1.5"/>')

    # All start at |e> (north pole ≈ x=0, z=1)
    lines.append(dot(nat_x[0], nat_z[0], C_nat))
    lines.append(dot(opt_x[0], opt_z[0], C_opt))
    # End dots
    lines.append(dot(nat_x[-1], nat_z[-1], C_nat, r=6))
    lines.append(dot(opt_x[-1], opt_z[-1], C_opt, r=6))
    lines.append(dot(rnd_x[-1], rnd_z[-1], C_rnd, r=5))

    # ── Legend ────────────────────────────────────────────────────────────────
    lx = cx + R + 50
    ly = cy - 80

    def legend_row(y, color, label, sublabel, dash=""):
        d = f'stroke-dasharray="{dash}"' if dash else ""
        return [
            f'<line x1="{lx}" y1="{y+6}" x2="{lx+30}" y2="{y+6}" '
            f'stroke="{color}" stroke-width="2.5" {d}/>',
            f'<text x="{lx+38}" y="{y+10}" font-family="sans-serif" '
            f'font-size="13" font-weight="500" fill="#2C2C2A">{label}</text>',
            f'<text x="{lx+38}" y="{y+24}" font-family="sans-serif" '
            f'font-size="11" fill="#5F5E5A">{sublabel}</text>',
        ]

    E_nat = nat_data.get("E_dissipated", "?")
    E_opt = opt_data.get("E_dissipated", "?")
    E_rnd = rnd_data.get("E_dissipated", E_rnd if isinstance((E_rnd:=rnd_data.get("E_mean","?")), str) else E_rnd)

    for row in legend_row(ly,      C_opt, "MDR-optimal path",
                           f"E_diss = {float(E_opt):.4f} (minimum)"):
        lines.append(row)
    for row in legend_row(ly + 50, C_nat, "Natural relaxation",
                           f"E_diss = {float(E_nat):.4f} (baseline)"):
        lines.append(row)
    for row in legend_row(ly+100,  C_rnd, "Random control",
                           f"E_diss ≈ {float(E_rnd):.4f} (mean)", dash="5 4"):
        lines.append(row)

    # Energy reduction annotation box
    if isinstance(E_nat, (int, float)) and isinstance(E_opt, (int, float)):
        reduction = (1 - E_opt / E_nat) * 100 if float(E_nat) > 0 else 0
        lines.append(f'<rect x="{lx-5}" y="{ly+160}" width="195" height="52" '
                     f'rx="6" fill="#E1F5EE" stroke="#1D9E75" stroke-width="1"/>')
        lines.append(f'<text x="{lx+92}" y="{ly+180}" text-anchor="middle" '
                     f'font-family="sans-serif" font-size="12" fill="#085041">'
                     f'MDR theorem result</text>')
        lines.append(f'<text x="{lx+92}" y="{ly+198}" text-anchor="middle" '
                     f'font-family="sans-serif" font-size="13" font-weight="500" '
                     f'fill="#04342C">Energy reduction: {reduction:.1f}%</text>')

    # ── Caption ───────────────────────────────────────────────────────────────
    cap_y = H - 30
    lines.append(f'<text x="{W//2}" y="{cap_y}" text-anchor="middle" '
                 f'font-family="sans-serif" font-size="11" fill="#888780">'
                 f'Bloch sphere xz-projection. Filled circles = endpoints. '
                 f'Optimal path reaches |g⟩ with minimum energy dissipation.</text>')

    lines.append('</svg>')
    svg_content = "\n".join(str(l) if not isinstance(l, list) else "\n".join(l)
                             for l in lines)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(svg_content)
    print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    from systems.two_level import TwoLevelSystem, sigma_x
    from simulation.propagate import LindBladPropagator
    from solver.grape_adapted import MDRGrape

    print("Generating Fig 1: Bloch paths...")
    sys  = TwoLevelSystem()
    dt   = 0.05
    n    = 200

    prop = LindBladPropagator(sys.H0, sys.collapse_operators, dt=dt)

    nat = prop.propagate_natural(sys.excited_state, n, show_progress=True)

    solver = MDRGrape(
        H0=sys.H0, H_controls=[sigma_x], Ls=sys.collapse_operators,
        rho_init=sys.excited_state, rho_target=sys.ground_state,
        T=n*dt, n_steps=n, u_max=2.0, fidelity_min=0.90,
        lr=0.005, max_iter=200, lambda_fid=20.0, lambda_ctrl=0.05,
        verbose=True,
    )
    opt_sol = solver.optimize()
    opt = prop.propagate(sys.excited_state, n,
                          controls=opt_sol["optimal_controls"],
                          H_controls=[sigma_x], label="optimal",
                          show_progress=False)

    ctrl_rand = np.random.uniform(-2, 2, size=(n, 1))
    rnd = prop.propagate(sys.excited_state, n, controls=ctrl_rand,
                          H_controls=[sigma_x], label="random",
                          show_progress=False)
    rnd["E_dissipated"] = rnd["E_dissipated"]

    generate_bloch_svg(nat, opt, rnd, "results/fig1_bloch_paths.svg")
