import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots_and_io import ensure_dir, save_dataframe, save_multi_field_timeseries, save_line_plot


# =========================
# Benchmark-A model (COPY)
# =========================

def simplex_phase3(s1, s2):
    return 1.0 - s1 - s2


class ManufacturedModel:
    def __init__(self,
                 T0=1.0,
                 ell1=1.0, ell2=1.3, ell3=1.1,
                 n1=2.0, n2=2.0, n3=2.0,
                 beta1=0.0, beta2=0.0, beta3=0.0,
                 s_dependent_lam=True,
                 a1=1.0, a2=0.3, a3=0.0,
                 b1=0.4, b2=1.2, b3=0.0,
                 c1=0.0, c2=0.0,
                 d1=0.0, d2=0.0):
        self.T0 = T0
        self.ell1 = ell1
        self.ell2 = ell2
        self.ell3 = ell3
        self.n1 = n1
        self.n2 = n2
        self.n3 = n3
        self.beta1 = beta1
        self.beta2 = beta2
        self.beta3 = beta3
        self.s_dependent_lam = s_dependent_lam
        self.a1 = a1
        self.a2 = a2
        self.a3 = a3
        self.b1 = b1
        self.b2 = b2
        self.b3 = b3
        self.c1 = c1
        self.c2 = c2
        self.d1 = d1
        self.d2 = d2

    def lam0(self, s1, s2):
        if not self.s_dependent_lam:
            return (
                self.ell1 * np.ones_like(s1),
                self.ell2 * np.ones_like(s1),
                self.ell3 * np.ones_like(s1),
            )
        s3 = simplex_phase3(s1, s2)
        return (
            self.ell1 * np.clip(s1, 0, None) ** self.n1,
            self.ell2 * np.clip(s2, 0, None) ** self.n2,
            self.ell3 * np.clip(s3, 0, None) ** self.n3,
        )

    def lam(self, s1, s2, T):
        l1, l2, l3 = self.lam0(s1, s2)
        dT = T - self.T0
        return (
            l1 * np.exp(self.beta1 * dT),
            l2 * np.exp(self.beta2 * dT),
            l3 * np.exp(self.beta3 * dT),
        )

    def dpc_ds(self, s1, s2, T):
        dT = T - self.T0
        dpc1_ds1 = self.a1 + self.a3 * s2 + dT * (2 * self.c1 * s1 + self.c2 * s2)
        dpc1_ds2 = self.a2 + self.a3 * s1 + dT * (self.c2 * s1)
        dpc2_ds1 = self.b1 + self.b3 * s2 + dT * (self.d2 * s2)
        dpc2_ds2 = self.b2 + self.b3 * s1 + dT * (2 * self.d1 * s2 + self.d2 * s1)
        z = np.zeros_like(s1)
        return (dpc1_ds1, dpc1_ds2), (dpc2_ds1, dpc2_ds2), (z, z)

    def dpc_dT(self, s1, s2):
        return (
            self.c1 * s1**2 + self.c2 * s1 * s2,
            self.d1 * s2**2 + self.d2 * s1 * s2,
            np.zeros_like(s1),
        )


def compute_A_B(model, s1, s2, T):
    l1, l2, l3 = model.lam(s1, s2, T)
    Lam = l1 + l2 + l3 + 1e-30
    (p11, p12), (p21, p22), (p31, p32) = model.dpc_ds(s1, s2, T)
    pt1, pt2, pt3 = model.dpc_dT(s1, s2)
    A1 = (l1 * p11 + l2 * p21 + l3 * p31) / Lam
    A2 = (l1 * p12 + l2 * p22 + l3 * p32) / Lam
    B = (l1 * pt1 + l2 * pt2 + l3 * pt3) / Lam
    return A1, A2, B


def clamp_simplex(s1, s2, eps=1e-8):
    s1 = np.clip(s1, eps, 1.0 - eps)
    s2 = np.clip(s2, eps, 1.0 - eps)
    tot = s1 + s2
    bad = tot > (1.0 - eps)
    if np.any(bad):
        scale = (1.0 - eps) / tot[bad]
        s1[bad] *= scale
        s2[bad] *= scale
    return s1, s2


def fd_central_or_one_sided(f_plus, f0, f_minus, h_plus, h_minus):
    out = np.zeros_like(f0, dtype=float)

    use_c = (h_plus > 0) & (h_minus > 0)
    out[use_c] = (f_plus[use_c] - f_minus[use_c]) / (h_plus[use_c] + h_minus[use_c])

    use_f = (h_plus > 0) & (~use_c)
    out[use_f] = (f_plus[use_f] - f0[use_f]) / h_plus[use_f]

    use_b = (h_minus > 0) & (~use_c)
    out[use_b] = (f0[use_b] - f_minus[use_b]) / h_minus[use_b]

    return out


def local_defects_like_A(model, s1, s2, T, eps_s=1e-6, eps_T=1e-4):
    """
    Compute Benchmark-A-consistent pointwise defects:
      Dss = | dA1/ds2 - dA2/ds1 |
      DsT = max( |dA1/dT - dB/ds1|, |dA2/dT - dB/ds2| )
    """
    s1 = np.asarray(s1, float).copy()
    s2 = np.asarray(s2, float).copy()
    T = np.asarray(T, float).copy()
    s1, s2 = clamp_simplex(s1, s2, eps=1e-8)

    A1_0, A2_0, B_0 = compute_A_B(model, s1[None, :], s2[None, :], T[None, :])
    A1_0 = A1_0[0]
    A2_0 = A2_0[0]
    B_0 = B_0[0]

    # d/ds1
    s1_p = np.minimum(s1 + eps_s, 1.0 - 1e-8 - s2)
    s1_m = np.maximum(s1 - eps_s, 1e-8)
    hp1 = s1_p - s1
    hm1 = s1 - s1_m
    s1_p, s2_p = clamp_simplex(s1_p, s2, eps=1e-8)
    s1_m, s2_m = clamp_simplex(s1_m, s2, eps=1e-8)

    _, A2p, Bp = compute_A_B(model, s1_p[None, :], s2_p[None, :], T[None, :])
    _, A2m, Bm = compute_A_B(model, s1_m[None, :], s2_m[None, :], T[None, :])
    A2p = A2p[0]
    Bp = Bp[0]
    A2m = A2m[0]
    Bm = Bm[0]

    dA2_ds1 = fd_central_or_one_sided(A2p, A2_0, A2m, hp1, hm1)
    dB_ds1 = fd_central_or_one_sided(Bp, B_0, Bm, hp1, hm1)

    # d/ds2
    s2_p = np.minimum(s2 + eps_s, 1.0 - 1e-8 - s1)
    s2_m = np.maximum(s2 - eps_s, 1e-8)
    hp2 = s2_p - s2
    hm2 = s2 - s2_m
    s1p2, s2p2 = clamp_simplex(s1, s2_p, eps=1e-8)
    s1m2, s2m2 = clamp_simplex(s1, s2_m, eps=1e-8)

    A1p2, _, Bp2 = compute_A_B(model, s1p2[None, :], s2p2[None, :], T[None, :])
    A1m2, _, Bm2 = compute_A_B(model, s1m2[None, :], s2m2[None, :], T[None, :])
    A1p2 = A1p2[0]
    Bp2 = Bp2[0]
    A1m2 = A1m2[0]
    Bm2 = Bm2[0]

    dA1_ds2 = fd_central_or_one_sided(A1p2, A1_0, A1m2, hp2, hm2)
    dB_ds2 = fd_central_or_one_sided(Bp2, B_0, Bm2, hp2, hm2)

    # d/dT
    Tp = T + eps_T
    Tm = T - eps_T
    hpT = Tp - T
    hmT = T - Tm

    A1Tp, A2Tp, _ = compute_A_B(model, s1[None, :], s2[None, :], Tp[None, :])
    A1Tm, A2Tm, _ = compute_A_B(model, s1[None, :], s2[None, :], Tm[None, :])
    A1Tp = A1Tp[0]
    A2Tp = A2Tp[0]
    A1Tm = A1Tm[0]
    A2Tm = A2Tm[0]

    dA1_dT = fd_central_or_one_sided(A1Tp, A1_0, A1Tm, hpT, hmT)
    dA2_dT = fd_central_or_one_sided(A2Tp, A2_0, A2Tm, hpT, hmT)

    Dss = np.abs(dA1_ds2 - dA2_ds1)
    DsT = np.maximum(np.abs(dA1_dT - dB_ds1), np.abs(dA2_dT - dB_ds2))
    return Dss, DsT


# =========================
# Domain sketch for panel (f)
# =========================

def save_domain_sketch_B(filename_base, L=1.0, y0=0.5):
    fig, ax = plt.subplots(figsize=(9.6, 6.0))

    # Geometry
    x0, x1 = 0.0, L
    yb, yt = 0.0, 1.0

    # Matrix rectangle
    ax.plot([x0, x1, x1, x0, x0],
            [yb, yb, yt, yt, yb],
            color="black", linewidth=2.8, zorder=1)

    # Fracture
    ax.plot([x0, x1], [y0, y0],
            color="black", linewidth=3.4, zorder=1)

    # Matrix label
    ax.text(0.55 * L, 0.76, r'matrix $\Omega$',
            fontsize=18, ha='center', va='center', zorder=3)

    # Fracture label: clearly above the line
    ax.text(0.74 * L, y0 + 0.095, r'fracture $\Gamma,\; b=b_0$',
            fontsize=17, ha='center', va='center', zorder=3,
            bbox=dict(facecolor='white', edgecolor='white', pad=2.5))

    # Inlet arrow
    ax.annotate(
        '',
        xy=(0.025 * L, y0),
        xytext=(-0.20 * L, y0),
        arrowprops=dict(arrowstyle='->', lw=2.8, color='black'),
        zorder=2
    )

    # Inlet text: well outside the box and above the arrow
    ax.text(-0.20 * L, y0 + 0.16,
            'inlet $q_{\\mathrm{in}}$\n$(\\mathbf{s}_{\\mathrm{inj}},T_{\\mathrm{inj}})$',
            fontsize=15, ha='left', va='center', zorder=3,
            bbox=dict(facecolor='white', edgecolor='white', pad=2.0))

    # Outlet text: far enough right from boundary
    ax.text(1.10 * L, y0 + 0.01, r'outlet $p_{\mathrm{out}}$',
            fontsize=17, ha='left', va='center', zorder=3,
            bbox=dict(facecolor='white', edgecolor='white', pad=2.0))

    # Boundary labels
    ax.text(0.50 * L, 1.07, 'no-flow / insulated',
            fontsize=16, ha='center', va='bottom', zorder=3)
    ax.text(0.50 * L, -0.11, 'no-flow / insulated',
            fontsize=16, ha='center', va='top', zorder=3)

    # Coordinate labels
    ax.text(0.00, -0.19, r'$x=0$',
            fontsize=18, ha='center', va='top', zorder=3)
    ax.text(L, -0.19, r'$x=L_x$',
            fontsize=18, ha='center', va='top', zorder=3)

    ax.set_xlim(-0.30 * L, 1.38 * L)
    ax.set_ylim(-0.24, 1.14)
    ax.set_aspect('equal')
    ax.axis('off')

    plt.savefig(filename_base + '.png', dpi=300, bbox_inches='tight')
    plt.savefig(filename_base + '.pdf', bbox_inches='tight')
    plt.close()


# =========================
# Benchmark B driver
# =========================

def run_benchmark_B(nx=200, L=1.0, tfinal=1.0, dt=0.002, outdir="outputs/benchmark_B"):
    ensure_dir(outdir)

    x = np.linspace(0.0, L, nx)
    xhat = x / L
    dx = x[1] - x[0]
    nt = int(round(tfinal / dt))

    # Fields
    s1m = np.full(nx, 0.25)
    s2m = np.full(nx, 0.25)
    s1f = np.full(nx, 0.25)
    s2f = np.full(nx, 0.25)
    Tm = np.full(nx, 1.20)
    Tf = np.full(nx, 1.20)

    # Aperture + velocities
    b = np.full(nx, 1.0e-3)
    transmissivity = b**3 / 12.0
    vf = np.full(nx, 0.35)
    vm = np.full(nx, 0.02)

    # Exchange + diffusion
    eta_h = 2.0
    eta_s = 0.5
    Dm = 1e-3
    Df = 3e-3

    # Use the same A2 constitutive choice as Benchmark A
    model = ManufacturedModel(
        s_dependent_lam=False,
        ell1=1.0, ell2=1.2, ell3=0.8,
        beta1=0.0, beta2=0.8, beta3=-0.6,
        a1=1.0, a2=0.4, a3=0.0,
        b1=-0.2, b2=0.8, b3=0.0,
        c1=0.0, c2=0.0, d1=0.0, d2=0.0,
    )

    def upwind_advect(u, v, u_in):
        un = u.copy()
        flux = np.zeros(nx + 1)
        flux[0] = v[0] * u_in
        for i in range(1, nx):
            flux[i] = v[i - 1] * un[i - 1] if v[i - 1] >= 0 else v[i] * un[i]
        flux[-1] = v[-1] * un[-1]
        return un - dt / dx * (flux[1:] - flux[:-1])

    rec = []
    for n in range(nt + 1):
        t = n * dt
        that = t / tfinal

        # Benchmark-A-consistent defects
        Dss_f, DsT_f = local_defects_like_A(model, s1f, s2f, Tf)
        Dss_m, DsT_m = local_defects_like_A(model, s1m, s2m, Tm)

        rec.append({
            "time": t,
            "that": that,
            "Tf_mean": float(Tf.mean()),
            "Tm_mean": float(Tm.mean()),
            "max_Dss_f": float(np.max(Dss_f)),
            "max_DsT_f": float(np.max(DsT_f)),
            "max_Dss_m": float(np.max(Dss_m)),
            "max_DsT_m": float(np.max(DsT_m)),
            "b_mean": float(b.mean()),
            "Tf_trans_mean": float(transmissivity.mean()),
            "vf_mean": float(vf.mean()),
        })

        if n == nt:
            break

        # Inlet BC
        Tf_in = 0.85
        Tm_in = 1.15
        s1f_in, s2f_in = 0.45, 0.15
        s1m_in, s2m_in = 0.28, 0.22

        # Advection
        Tf = upwind_advect(Tf, vf, Tf_in)
        Tm = upwind_advect(Tm, vm, Tm_in)
        s1f = upwind_advect(s1f, vf, s1f_in)
        s2f = upwind_advect(s2f, vf, s2f_in)
        s1m = upwind_advect(s1m, vm, s1m_in)
        s2m = upwind_advect(s2m, vm, s2m_in)

        # Diffusion
        for u, D in [(Tf, Df), (Tm, Dm), (s1f, Df), (s2f, Df), (s1m, Dm), (s2m, Dm)]:
            lap = np.zeros_like(u)
            lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
            u += dt * D * lap

        # Exchange
        Tf += dt * (-eta_h * (Tf - Tm))
        Tm += dt * (+eta_h * (Tf - Tm))
        s1f += dt * (-eta_s * (s1f - s1m))
        s1m += dt * (+eta_s * (s1f - s1m))
        s2f += dt * (-eta_s * (s2f - s2m))
        s2m += dt * (+eta_s * (s2f - s2m))

        # Enforce simplex bounds
        for arr1, arr2 in [(s1f, s2f), (s1m, s2m)]:
            arr1[:] = np.clip(arr1, 1e-6, 0.99)
            arr2[:] = np.clip(arr2, 1e-6, 0.99)
            tot = arr1 + arr2
            bad = tot > 0.98
            if np.any(bad):
                arr1[bad] *= 0.98 / tot[bad]
                arr2[bad] *= 0.98 / tot[bad]

    df = pd.DataFrame(rec)
    save_dataframe(df, os.path.join(outdir, "benchmark_B_timeseries.csv"))

    prof = pd.DataFrame({
        "x": x,
        "xhat": xhat,
        "Tf": Tf,
        "Tm": Tm,
        "s1f": s1f,
        "s2f": s2f,
        "s1m": s1m,
        "s2m": s2m,
        "b": b,
        "Tf_trans": transmissivity,
        "vf": vf,
        "vm": vm,
    })
    save_dataframe(prof, os.path.join(outdir, "benchmark_B_final_profiles.csv"))

    # Mean temperatures
    save_multi_field_timeseries(
        df["that"].values,
        {"Fracture": df["Tf_mean"].values, "Matrix": df["Tm_mean"].values},
        title=None,
        xlabel=r"$t/t_f\;[-]$",
        ylabel=r"$T\;[-]$",
        filename_base=os.path.join(outdir, "B_temperature_means_Adef"),
    )

    # Defects
    save_multi_field_timeseries(
        df["that"].values,
        {
            r"fracture $\max \mathcal{D}_{ss}$": df["max_Dss_f"].values,
            r"fracture $\max \mathcal{D}_{sT}$": df["max_DsT_f"].values,
            r"matrix $\max \mathcal{D}_{ss}$": df["max_Dss_m"].values,
            r"matrix $\max \mathcal{D}_{sT}$": df["max_DsT_m"].values,
        },
        title=None,
        xlabel=r"$t/t_f\;[-]$",
        ylabel=r"defect $[-]$",
        filename_base=os.path.join(outdir, "B_defects_Adef"),
    )

    # Final s1
    save_line_plot(
        xhat, s1f,
        title=None,
        xlabel=r"$x/L\;[-]$",
        ylabel=r"$s_1\;[-]$",
        filename_base=os.path.join(outdir, "B_s1_final_Adef"),
        y2=s1m,
        y2label=r"matrix $s_1^m$",
        label=r"fracture $s_1^f$",
    )

    # Final s2
    save_line_plot(
        xhat, s2f,
        title=None,
        xlabel=r"$x/L\;[-]$",
        ylabel=r"$s_2\;[-]$",
        filename_base=os.path.join(outdir, "B_s2_final_Adef"),
        y2=s2m,
        y2label=r"matrix $s_2^m$",
        label=r"fracture $s_2^f$",
    )

    # Final temperatures
    save_line_plot(
        xhat, Tf,
        title=None,
        xlabel=r"$x/L\;[-]$",
        ylabel=r"$T\;[-]$",
        filename_base=os.path.join(outdir, "B_T_final_Adef"),
        y2=Tm,
        y2label=r"matrix $T^m$",
        label=r"fracture $T^f$",
    )

    # Domain sketch for panel (f)
    save_domain_sketch_B(os.path.join(outdir, "B_domain_sketch"), L=L, y0=0.5)

    return df, prof


if __name__ == "__main__":
    run_benchmark_B()