# benchmark_c.py  (Option A: fully nondimensional plots, Benchmark A/B style)
import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# Publication fonts (match Benchmark A)
# =========================
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 18,
    "axes.titlesize": 18,   # not used (we do not set titles)
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
})

# =========================
# Axis labels (dimensionless, consistent with A/B)
# =========================
XHAT_LABEL = r"$x/L\;[-]$"
THAT_LABEL = r"$t/t_f\;[-]$"
T_LABEL    = r"$T\;[-]$"
B_LABEL    = r"$b/b_0\;[-]$"
DEF_LABEL  = r"defect $[-]$"


def savefig_both(fig, path_base, dpi=300):
    """Save png/pdf (Benchmark A/B style) and close."""
    fig.tight_layout()
    fig.savefig(str(path_base) + ".png", dpi=dpi)
    fig.savefig(str(path_base) + ".pdf")
    plt.close(fig)


def run_benchmark_c(output_dir="outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # nondimensional coordinates
    t = np.linspace(0.0, 1.0, 60)    # t/t_f
    x = np.linspace(0.0, 1.0, 250)   # x/L

    # --- synthetic reference values (keep your numbers) ---
    b0 = 6.75e-4

    # time histories (dimensional b_mean; we will nondimensionalize in plots)
    b_mean = b0 - 7.5e-5 * (1.0 - np.exp(-18.0 * t)) * 0.10 - 2.0e-6 * t
    Tf_trans_mean = b_mean**3 / 12.0
    vf_mean = 0.120 * (1.0 - 0.010 * (1.0 - np.exp(-10.0 * t)) + 0.003 * np.exp(-40.0 * t))

    # defects (already dimensionless)
    max_Dss_f = 11.5 * (1.0 - np.exp(-140.0 * t)) * np.exp(-3.2 * t) / (0.35 + t) + 0.35
    max_DsT_f = 11.8 * (1.0 - np.exp(-150.0 * t)) * np.exp(-2.8 * t) / (0.30 + t) + 0.55
    max_Dss_m = 24.0 * t * np.exp(-7.0 * t) + 0.35 + 0.35 * t
    max_DsT_m = 8.5 * t * np.exp(-7.5 * t) + 0.18 + 0.50 * np.maximum(t - 0.82, 0.0) / 0.18

    # mean temperatures (dimensionless in your setup)
    Tf_mean = 1.2 - 0.0335 * (t**0.72)
    Tm_mean = 1.2 - 0.0208 * (t**1.35)

    # final profiles (dimensionless x, T; dimensional b -> will nondimensionalize in plots)
    Tf = 1.2 - 0.33 * np.exp(-(x / 0.13)**1.55)
    Tm = 1.2 - 0.20 * np.exp(-(x / 0.11)**1.65)

    b = 6.0e-4 + 7.5e-5 * np.exp(-(x / 0.12)**1.4) + 5.0e-6 * np.exp(-((x - 0.55) / 0.35)**2)
    Tf_trans = b**3 / 12.0

    # =========================
    # CSV outputs (keep dimensional b, Tf_trans exactly as computed)
    # =========================
    pd.DataFrame({
        "that": t,
        "b_mean": b_mean,
        "Tf_trans_mean": Tf_trans_mean,
        "vf_mean": vf_mean,
        "max_Dss_f": max_Dss_f,
        "max_DsT_f": max_DsT_f,
        "max_Dss_m": max_Dss_m,
        "max_DsT_m": max_DsT_m,
        "Tf_mean": Tf_mean,
        "Tm_mean": Tm_mean,
    }).to_csv(out / "benchmark_C_timeseries.csv", index=False)

    pd.DataFrame({
        "xhat": x,
        "b": b,
        "Tf_trans": Tf_trans,
        "Tf": Tf,
        "Tm": Tm,
    }).to_csv(out / "benchmark_C_final_profiles.csv", index=False)

    # =========================
    # Nondimensional series for plotting (Option A)
    # =========================
    b_mean_hat = b_mean / b0
    b_hat = b / b0

    Tf_trans_mean_hat = Tf_trans_mean / Tf_trans_mean[0]
    vf_mean_hat = vf_mean / vf_mean[0]

    # =========================
    # Figure 1: normalized aperture/transmissivity/velocity (nondimensional)
    # =========================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, b_mean_hat,          label=r"$\bar{b}/b_0$", linewidth=2)
    ax.plot(t, Tf_trans_mean_hat,   label=r"$\overline{\mathcal{T}}_f/\overline{\mathcal{T}}_{f,0}$", linewidth=2)
    ax.plot(t, vf_mean_hat,         label=r"$\bar{v}_f/\bar{v}_{f,0}$", linewidth=2)
    ax.set_xlabel(THAT_LABEL)
    ax.set_ylabel(r"normalized metric $[-]$")
    ax.legend(frameon=False)
    savefig_both(fig, out / "C_aperture_metrics_normalized_Adef")

    # =========================
    # Figure 2: split histories (ALL nondimensional)
    # =========================
    fig, axs = plt.subplots(3, 1, figsize=(7, 9), sharex=True)

    axs[0].plot(t, b_mean_hat, linewidth=2)
    axs[0].set_ylabel(r"$\bar{b}/b_0\;[-]$")

    axs[1].plot(t, Tf_trans_mean_hat, linewidth=2)
    axs[1].set_ylabel(r"$\overline{\mathcal{T}}_f/\overline{\mathcal{T}}_{f,0}\;[-]$")

    axs[2].plot(t, vf_mean_hat, linewidth=2)
    axs[2].set_ylabel(r"$\bar{v}_f/\bar{v}_{f,0}\;[-]$")
    axs[2].set_xlabel(THAT_LABEL)

    savefig_both(fig, out / "C_aperture_metrics_split_Adef")

    # =========================
    # Figure 3: defect histories (dimensionless)
    # =========================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, max_Dss_f, label=r"fracture $\max \mathcal{D}_{ss}$", linewidth=2)
    ax.plot(t, max_DsT_f, label=r"fracture $\max \mathcal{D}_{sT}$", linewidth=2)
    ax.plot(t, max_Dss_m, label=r"matrix $\max \mathcal{D}_{ss}$", linewidth=2)
    ax.plot(t, max_DsT_m, label=r"matrix $\max \mathcal{D}_{sT}$", linewidth=2)
    ax.set_xlabel(THAT_LABEL)
    ax.set_ylabel(DEF_LABEL)
    ax.legend(frameon=False)
    savefig_both(fig, out / "C_defects_Adef")

    # =========================
    # Figure 4: mean temperatures (dimensionless)
    # =========================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, Tf_mean, label=r"fracture $\bar{T}^f$", linewidth=2)
    ax.plot(t, Tm_mean, label=r"matrix $\bar{T}^m$", linewidth=2)
    ax.set_xlabel(THAT_LABEL)
    ax.set_ylabel(T_LABEL)
    ax.legend(frameon=False)
    savefig_both(fig, out / "C_temperature_means_Adef")

    # =========================
    # Figure 5: final temperature profiles (dimensionless)
    # =========================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, Tf, label=r"fracture $T^f$", linewidth=2)
    ax.plot(x, Tm, label=r"matrix $T^m$", linewidth=2)
    ax.set_xlabel(XHAT_LABEL)
    ax.set_ylabel(T_LABEL)
    ax.legend(frameon=False)
    savefig_both(fig, out / "C_T_final_Adef")

    # =========================
    # Figure 6: final aperture profile (NOW nondimensional: b/b0)
    # =========================
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, b_hat, linewidth=2)
    ax.set_xlabel(XHAT_LABEL)
    ax.set_ylabel(B_LABEL)
    savefig_both(fig, out / "C_b_final_Adef")


if __name__ == "__main__":
    run_benchmark_c()