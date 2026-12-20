import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from arch.unitroot import PhillipsPerron, DFGLS
from pmdarima.datasets import load_airpassengers
from pmdarima.arima.utils import ndiffs, nsdiffs

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")

M = 12
ALPHA = 0.05

y = load_airpassengers(as_series=True)
y.index = pd.date_range("1949-01-01", periods=len(y), freq="MS")
y.name = "passengers"

print(y.head())
print(y.describe())

fig, ax = plt.subplots(figsize=(11, 4))
y.plot(ax=ax)
ax.set_title("AirPassengers")
ax.set_ylabel("тыс. пассажиров")
plt.tight_layout()
plt.show()

dec = seasonal_decompose(y, model="multiplicative", period=M)
fig = dec.plot()
fig.set_size_inches(11, 7)
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(y, lags=36, ax=ax[0])
plot_pacf(y, lags=36, ax=ax[1], method="ywm")
plt.tight_layout()
plt.show()


def adf_test(x, reg):
    res = adfuller(x, regression=reg, autolag="AIC")
    return res[0], res[1], res[2]


def pp_test(x, reg):
    res = PhillipsPerron(x, trend=reg)
    return res.stat, res.pvalue, res.lags


def dfgls_test(x, reg):
    res = DFGLS(x, trend=reg)
    return res.stat, res.pvalue, res.lags


def kpss_test(x, reg):
    stat, p, lags, _ = kpss(x, regression=reg, nlags="auto")
    return stat, p, lags


def run_tests(x, name, trend):
    x = pd.Series(x).dropna()
    rows = []
    for test, fn, h0 in [
        ("ADF", adf_test, "unit root"),
        ("PP", pp_test, "unit root"),
        ("DF-GLS", dfgls_test, "unit root"),
        ("KPSS", kpss_test, "stationary"),
    ]:
        stat, p, lags = fn(x, trend)
        if h0 == "unit root":
            stationary = p < ALPHA
        else:
            stationary = p >= ALPHA
        rows.append(
            {
                "series": name,
                "trend": trend,
                "test": test,
                "H0": h0,
                "stat": stat,
                "p-value": p,
                "lags": lags,
                "stationary": stationary,
            }
        )
    return pd.DataFrame(rows)


def verdict(df):
    n = int(df["stationary"].sum())
    return f"{n}/4 тестов за стационарность"


def full_report(x, name):
    parts = [run_tests(x, name, "c"), run_tests(x, name, "ct")]
    out = pd.concat(parts, ignore_index=True)
    return out


series = {}
series["original"] = y
res_orig = full_report(series["original"], "original")
print(res_orig.to_string(index=False))

series["log"] = np.log(y)
bc_vals, lam = stats.boxcox(y.values)
series["boxcox"] = pd.Series(bc_vals, index=y.index)
print("Box-Cox lambda:", round(lam, 4))

fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
y.plot(ax=ax[0], title="original")
series["log"].plot(ax=ax[1], title="log")
series["boxcox"].plot(ax=ax[2], title=f"Box-Cox (lambda={lam:.3f})")
plt.tight_layout()
plt.show()

res_var = pd.concat(
    [full_report(series["log"], "log"), full_report(series["boxcox"], "boxcox")],
    ignore_index=True,
)
print(res_var.to_string(index=False))

series["log_d1"] = series["log"].diff().dropna()
series["log_D12"] = series["log"].diff(M).dropna()
series["log_d1_D12"] = series["log"].diff().diff(M).dropna()
series["boxcox_d1_D12"] = series["boxcox"].diff().diff(M).dropna()

fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
for a, k in zip(ax, ["log_d1", "log_D12", "log_d1_D12", "boxcox_d1_D12"]):
    series[k].plot(ax=a, title=k)
plt.tight_layout()
plt.show()

res_diff = pd.concat(
    [
        full_report(series[k], k)
        for k in ["log_d1", "log_D12", "log_d1_D12", "boxcox_d1_D12"]
    ],
    ignore_index=True,
)
print(res_diff.to_string(index=False))

summary = (
    pd.concat([res_orig, res_var, res_diff], ignore_index=True)
    .groupby(["series", "trend"], sort=False)["stationary"]
    .sum()
    .unstack()
    .rename(columns={"c": "const (из 4)", "ct": "const+trend (из 4)"})
)
print(summary)

final_name = "log_d1_D12"
final = series[final_name]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
plot_acf(final, lags=36, ax=ax[0], title="ACF финального ряда")
plot_pacf(final, lags=36, ax=ax[1], title="PACF финального ряда", method="ywm")
plt.tight_layout()
plt.show()

final.plot(figsize=(11, 3.5), title="финальный ряд: diff(1) + seasonal diff(12) от log")
plt.tight_layout()
plt.show()

print(full_report(final, final_name).to_string(index=False))

lg = series["log"]
rows = []
for test in ["adf", "kpss", "pp"]:
    rows.append(
        {"ряд": "log", "тест": test, "ndiffs": ndiffs(lg, test=test, alpha=ALPHA)}
    )
    rows.append(
        {
            "ряд": "original",
            "тест": test,
            "ndiffs": ndiffs(y, test=test, alpha=ALPHA),
        }
    )
nd = pd.DataFrame(rows)
print(nd.to_string(index=False))

rows = []
for test in ["ocsb", "ch"]:
    rows.append(
        {"ряд": "log", "тест": test, "nsdiffs": nsdiffs(lg, m=M, test=test)}
    )
    rows.append(
        {"ряд": "original", "тест": test, "nsdiffs": nsdiffs(y, m=M, test=test)}
    )
ns = pd.DataFrame(rows)
print(ns.to_string(index=False))

D = nsdiffs(lg, m=M, test="ocsb")
lg_sd = lg.diff(M).dropna() if D > 0 else lg
d_after = ndiffs(lg_sd, test="adf", alpha=ALPHA)
print("рекомендация: D =", D, ", d после сезонного =", d_after)
rows = []
for test in ["adf", "kpss", "pp"]:
    rows.append({"тест": test, "ndiffs после сезонной разности": ndiffs(lg_sd, test=test, alpha=ALPHA)})
print(pd.DataFrame(rows).to_string(index=False))

auto = lg.copy()
for _ in range(D):
    auto = auto.diff(M).dropna()
for _ in range(d_after):
    auto = auto.diff().dropna()

cmp = pd.DataFrame(
    {
        "вариант": ["ручной", "ndiffs/nsdiffs"],
        "d": [1, d_after],
        "D": [1, D],
        "длина": [len(final), len(auto)],
        "тестов за стационарность (const)": [
            int(run_tests(final, "m", "c")["stationary"].sum()),
            int(run_tests(auto, "a", "c")["stationary"].sum()),
        ],
        "тестов за стационарность (ct)": [
            int(run_tests(final, "m", "ct")["stationary"].sum()),
            int(run_tests(auto, "a", "ct")["stationary"].sum()),
        ],
    }
)
print(cmp.to_string(index=False))

print("совпадают:", len(final) == len(auto) and np.allclose(final.values, auto.values))

rows = []
for lag in range(0, 13):
    for reg in ["c", "ct"]:
        a = adfuller(final, maxlag=lag, regression=reg, autolag=None)
        g = DFGLS(final, trend=reg, lags=lag)
        rows.append(
            {
                "lags": lag,
                "trend": reg,
                "ADF p": a[1],
                "DF-GLS p": g.pvalue,
            }
        )
sens = pd.DataFrame(rows)
print(sens.pivot(index="lags", columns="trend", values=["ADF p", "DF-GLS p"]))

rows = []
for name in ["original", "log", "log_d1", "log_d1_D12"]:
    x = series[name]
    for reg in ["c", "ct"]:
        for method in ["AIC", "BIC"]:
            a = adfuller(x, regression=reg, autolag=method)
            g = DFGLS(x, trend=reg, method=method)
            rows.append(
                {
                    "series": name,
                    "trend": reg,
                    "IC": method,
                    "ADF p": a[1],
                    "ADF lags": a[2],
                    "DF-GLS p": g.pvalue,
                    "DF-GLS lags": g.lags,
                }
            )
print(pd.DataFrame(rows).to_string(index=False))

final.to_csv("final_series.csv", header=["value"])
