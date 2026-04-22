import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- Publication fonts (same as Benchmark A) ----
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 18,
    "axes.titlesize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 14,
    "figure.titlesize": 18,
})


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_dataframe(df: pd.DataFrame, filename: str):
    df.to_csv(filename, index=False)


def save_line_plot(x, y, title, xlabel, ylabel, filename_base, y2=None, y2label=None, label=None):
    plt.figure(figsize=(6, 4))
    plt.plot(x, y, label=(label if label is not None else ylabel), linewidth=2)
    if y2 is not None:
        plt.plot(x, y2, label=y2label, linewidth=2)
        plt.legend(frameon=False)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(filename_base + '.png', dpi=300)
    plt.savefig(filename_base + '.pdf')
    plt.close()


def save_multi_field_timeseries(times, data_dict, title, xlabel, ylabel, filename_base):
    plt.figure(figsize=(7, 4))
    for label, y in data_dict.items():
        plt.plot(times, y, label=label, linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title is not None:
        plt.title(title)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(filename_base + '.png', dpi=300)
    plt.savefig(filename_base + '.pdf')
    plt.close()