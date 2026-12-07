"""Report-sized figures for the household electricity forecasting report.

Reads only the CSV tables written by household_power_forecasting.ipynb (outputs/tables/)
and writes three compact figures (plus a cropped copy of the ACF/PACF figure) and a table of
the extra statistics quoted in the report (pairwise DM tests, error correlation, ensemble RMSE) to outputs/figures/report/, sized for an A4 page
(6.7 in wide) so that axis labels stay readable when inserted into the report.

Usage:
    python report_figures.py --outputs outputs
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Same family colours as the notebook, so a model keeps its colour across all figures.
C_BENCH, C_SARIMA, C_ML, C_FM = "#257de0", "#f47230", "#00a383", "#6a4ce2"
C_ACTUAL = "#222222"
EXTRA = ["#f2a600", "#ee7fac", "#008a17", "#ec4647", "#9b6a00"]

SN_WEEK = "Seasonal naive (weekly)"
SARIMA = "SARIMA(4, 0, 2)(1, 0, 1)24"
XGB5 = "XGB 5: + measured lagged (all true features)"
C2COV = "Chronos-2 + past measured & future calendar covariates"
KEY = {SN_WEEK: ("Seasonal naive (weekly)", C_BENCH, "--"),
       SARIMA: ("SARIMA(4,0,2)(1,0,1)$_{24}$", C_SARIMA, "-"),
       XGB5: ("XGBoost (all true-forecast features)", C_ML, "-"),
       C2COV: ("Chronos-2 + covariates", C_FM, "-")}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 220, "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.grid": True, "grid.alpha": 0.25,
    "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0,
})


def short(name: str) -> str:
    """Shorter legend labels for the long model names used in the notebook."""
    return (name.replace(" (all true features)", "").replace("Chronos-2 + past measured & future calendar covariates",
                                                              "Chronos-2 + covariates")
            .replace("SARIMA(4, 0, 2)(1, 0, 1)24", "SARIMA(4,0,2)(1,0,1)$_{24}$")
            .replace(" [conditional]", " [cond.]").replace("SARIMAX + calendar + measured lag24", "SARIMAX + cal. + measured lag24").replace("SARIMAX + measured (same hour)", "SARIMAX + measured same hour").replace("Chronos-Bolt (small), zero-shot", "Chronos-Bolt (small)").replace("LightGBM: all true-forecast features", "LightGBM"))


def save(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_all_forecasts(fc: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path):
    """Every model's day-ahead forecasts over the 14-day test period, one panel per family."""
    actual = fc.drop_duplicates("timestamp").set_index("timestamp")["y"].sort_index()
    families = ["Benchmark", "SARIMA/SARIMAX", "Machine learning", "Foundation model"]
    base = {"Benchmark": C_BENCH, "SARIMA/SARIMAX": C_SARIMA, "Machine learning": C_ML, "Foundation model": C_FM}
    fig, axes = plt.subplots(4, 1, figsize=(6.7, 6.3), sharex=True, sharey=True)
    for ax, fam in zip(axes, families):
        ax.plot(actual.index, actual.values, color=C_ACTUAL, lw=1.2, label="Actual")
        fam_rows = metrics[metrics["family"] == fam]
        # true forecasts first (best RMSE first), conditional forecasts last and dashed
        names = list(fam_rows.index[fam_rows["forecast type"] == "true forecast"]) + \
            list(fam_rows.index[fam_rows["forecast type"] != "true forecast"])
        colours = [base[fam]] + EXTRA
        for i, n in enumerate(names):
            d = fc[fc["model"] == n].sort_values("timestamp")
            cond = "conditional" in n
            ax.plot(d["timestamp"], d["yhat"], color="#7a7a7a" if cond else colours[i % len(colours)],
                    lw=0.8, ls="--" if cond else "-", alpha=0.9, label=short(n))
        for o in pd.date_range(actual.index[0], actual.index[-1], freq="D"):
            ax.axvline(o, color="#bbbbbb", lw=0.3)
        ax.set_title(f"({'abcd'[families.index(fam)]}) {fam}", loc="left")
        ax.set_ylabel("kW")
        ax.legend(ncol=3, loc="upper right", fontsize=6.4, handlelength=1.4, columnspacing=0.8)
        ax.set_ylim(0, 7.6)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    fig.tight_layout(h_pad=0.6)
    save(fig, out_dir, "r1_all_forecasts_test_period")


def fig_xgb(ablation: pd.DataFrame, importance: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path):
    """XGBoost feature-group ablation (true-forecast steps only) and permutation importance."""
    abl = ablation[~ablation["model"].str.contains("conditional")].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.6), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(abl))
    axes[0].plot(x, abl["RMSE"], marker="o", ms=4, color=C_ML, label="XGBoost")
    axes[0].axhline(metrics.loc[SN_WEEK, "RMSE"], color=C_BENCH, ls="--", lw=0.9, label="Weekly seasonal naive")
    axes[0].axhline(metrics.loc[SARIMA, "RMSE"], color=C_SARIMA, ls=":", lw=1.1, label="SARIMA")
    for xi, r in zip(x, abl["RMSE"]):
        axes[0].annotate(f"{r:.3f}", (xi, r), xytext=(4 if xi == 0 else 0, 5), textcoords="offset points",
                         ha="left" if xi == 0 else "center", fontsize=6.8)
    axes[0].set_xticks(x, ["calendar", "+ lags", "+ rolling", "+ recent", "+ measured\nlagged"])
    axes[0].set_ylabel("Test RMSE (kW)")
    axes[0].set_ylim(0.6, 0.86)
    axes[0].set_title("(a) Feature groups added cumulatively", loc="left")
    axes[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=6.8)
    imp = importance.sort_values("RMSE increase")
    axes[1].barh(imp.index, imp["RMSE increase"], xerr=imp["sd"], color=C_ML, height=0.6,
                 error_kw={"lw": 0.8, "capsize": 2})
    axes[1].axvline(0, color=C_ACTUAL, lw=0.7)
    axes[1].set_xlabel("Test RMSE increase when shuffled (kW)")
    axes[1].set_title("(b) Group permutation importance", loc="left")
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, out_dir, "r3_xgb_ablation_importance")


def fig_errors(fc: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path):
    """(a) MAE by hour of day for the key models; (b) calibration of the 80% intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.7), gridspec_kw={"width_ratios": [1.2, 1]})
    for n, (lab, col, ls) in KEY.items():
        d = fc[(fc["model"] == n) & fc["scored"]]
        mae = d.groupby(d["timestamp"].dt.hour)["error"].apply(lambda e: e.abs().mean())
        axes[0].plot(mae.index, mae.values, color=col, ls=ls, marker="o", ms=2.5, label=lab)
    axes[0].set_xlabel("Hour of day (= forecast step h - 1)")
    axes[0].set_ylabel("MAE (kW)")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].set_title("(a) Error by hour of day", loc="left")
    axes[0].legend(fontsize=6.5, loc="upper left", ncol=2, columnspacing=0.8)
    axes[0].set_ylim(0, 1.3)
    fam_col = {"Benchmark": C_BENCH, "SARIMA/SARIMAX": C_SARIMA, "Machine learning": C_ML, "Foundation model": C_FM}
    tm = metrics[(metrics["forecast type"] == "true forecast") & metrics["80% PI coverage"].notna()]
    tm = tm[tm["80% PI width"] < 3]     # naive and drift (width ~5.8 kW, coverage ~1.0) are off the scale
    for fam, g in tm.groupby("family"):
        axes[1].scatter(g["80% PI width"], g["80% PI coverage"], s=22, color=fam_col[fam], label=fam,
                        edgecolor="white", lw=0.6, zorder=3)
    for n, lab in [(SARIMA, "SARIMA"), (C2COV, "Chronos-2+cov"), ("XGB 1: calendar", "XGB calendar"),
                   (SN_WEEK, "Weekly SN")]:
        axes[1].annotate(lab, (tm.loc[n, "80% PI width"], tm.loc[n, "80% PI coverage"]), fontsize=6.5,
                         xytext=(5, 0 if n == "XGB 1: calendar" else 3), textcoords="offset points")
    axes[1].axhline(0.8, color=C_ACTUAL, ls="--", lw=0.8)
    axes[1].text(1.38, 0.805, "nominal 80%", fontsize=6.5)
    axes[1].set_xlabel("Mean 80% interval width (kW)")
    axes[1].set_ylabel("Empirical coverage")
    axes[1].set_ylim(0.675, 0.9)
    axes[1].set_title("(b) Interval calibration", loc="left")
    axes[1].legend(fontsize=6.3, loc="lower right")
    fig.tight_layout()
    save(fig, out_dir, "r4_error_by_hour_and_calibration")


def crop_acf_figure(outputs: Path, out_dir: Path):
    """Keep only the raw and seasonally differenced (lag 24) rows of notebook figure 08 for the report."""
    from PIL import Image
    src = outputs / "figures" / "08_acf_pacf_differencing.png"
    if not src.exists():
        return
    im = Image.open(src)
    w, h = im.size
    rows = [im.crop((0, 0, w, 540)), im.crop((0, 1075, w, 1605)), im.crop((0, 2120, w, h))]  # raw, ∇24, x-labels
    out = Image.new("RGB", (w, sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    out.save(out_dir / "r0_acf_pacf_raw_and_seasonal_diff.png")
    print("saved r0_acf_pacf_raw_and_seasonal_diff")


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 24):
    """Same DM test as the notebook: squared-error loss, rectangular h-lag variance, Harvey et al. (1997) correction."""
    from scipy import stats
    d = np.abs(e1) ** 2 - np.abs(e2) ** 2
    T, dbar = len(d), d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / T
    if var <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, 2 * stats.t.sf(abs(stat), T - 1)


def extra_statistics(fc: pd.DataFrame, out_dir: Path):
    """Numbers quoted in the report that are not printed by the notebook."""
    d = fc[fc["scored"]]
    err = d.pivot_table(index="timestamp", columns="model", values="error")
    C2U, BOLT = "Chronos-2, univariate", "Chronos-Bolt (small), zero-shot"
    rows = []
    for a, b in [(C2COV, SN_WEEK), (C2COV, SARIMA), (C2U, SARIMA), (C2COV, C2U), (C2COV, XGB5),
                 (SARIMA, XGB5), (BOLT, SARIMA), ("XGB 1: calendar", SARIMA)]:
        stat, p = diebold_mariano(err[a].values, err[b].values)
        rows.append({"statistic": f"DM {a} vs {b}", "value": round(stat, 3), "p-value": round(p, 4)})
    corr = err[[SARIMA, C2COV, XGB5, SN_WEEK]].corr()
    rows.append({"statistic": "error correlation SARIMA vs Chronos-2 + cov", "value": round(corr.loc[SARIMA, C2COV], 3)})
    ens = d[d["model"].isin([SARIMA, C2COV, XGB5])].groupby("timestamp").agg(yhat=("yhat", "mean"), y=("y", "first"))
    rows.append({"statistic": "RMSE of mean(SARIMA, XGB 5, Chronos-2 + cov)",
                 "value": round(float(np.sqrt(((ens["y"] - ens["yhat"]) ** 2).mean())), 4)})
    rows.append({"statistic": "test-period SD of actual demand (kW)",
                 "value": round(float(d.drop_duplicates("timestamp")["y"].std()), 4)})
    hour = d["timestamp"].dt.hour
    for n in [SN_WEEK, SARIMA, XGB5, C2COV]:
        m = d["model"] == n
        rows.append({"statistic": f"MAE 17:00-21:00, {n}", "value": round(d.loc[m & hour.between(17, 21), "error"].abs().mean(), 3)})
        rows.append({"statistic": f"MAE at 07:00, {n}", "value": round(d.loc[m & (hour == 7), "error"].abs().mean(), 3)})
    spike = d[d["timestamp"] == d.drop_duplicates("timestamp").set_index("timestamp")["y"].idxmax()]
    for _, r in spike.iterrows():
        rows.append({"statistic": f"error at peak hour {r['timestamp']}, {r['model']}", "value": round(r["error"], 3)})
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "report_extra_statistics.csv", index=False)
    print(out.head(12).to_string(index=False))


def main(outputs: Path):
    tab = outputs / "tables"
    out_dir = outputs / "figures" / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    fc = pd.read_csv(tab / "all_test_forecasts.csv", parse_dates=["origin", "timestamp"])
    metrics = pd.read_csv(tab / "metrics_all_models.csv", index_col=0)
    ablation = pd.read_csv(tab / "xgb_feature_ablation.csv")
    importance = pd.read_csv(tab / "xgb_group_importance.csv", index_col=0)
    fig_all_forecasts(fc, metrics, out_dir)
    fig_xgb(ablation, importance, metrics, out_dir)
    fig_errors(fc, metrics, out_dir)
    crop_acf_figure(outputs, out_dir)
    extra_statistics(fc, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"), help="notebook output folder")
    main(parser.parse_args().outputs)
