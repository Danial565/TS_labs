import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pmdarima.datasets import load_airpassengers
from statsmodels.tsa.forecasting.theta import ThetaModel
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda v: f"{v:.3f}")

M = 12
H = 12
STEP = 3
INIT = 48
WINDOW = 48
LEVEL = 0.90

y = load_airpassengers(as_series=True)
y.index = pd.date_range("1949-01-01", periods=len(y), freq="MS")
y.name = "passengers"
vals = y.values.astype(float)
n = len(vals)

fig, ax = plt.subplots(figsize=(11, 4))
y.plot(ax=ax)
ax.set_title("AirPassengers")
plt.tight_layout()
plt.show()


def f_naive(train, h):
    return np.repeat(train[-1], h)


def f_snaive(train, h):
    return np.array([train[-M + (i % M)] for i in range(h)])


def f_mean(train, h):
    return np.repeat(train.mean(), h)


def f_drift(train, h):
    slope = (train[-1] - train[0]) / (len(train) - 1)
    return train[-1] + slope * np.arange(1, h + 1)


def f_theta(train, h):
    idx = pd.date_range("2000-01-01", periods=len(train), freq="MS")
    res = ThetaModel(pd.Series(train, index=idx), period=M).fit()
    return np.asarray(res.forecast(h))


MODELS = {
    "Naive": f_naive,
    "SeasonalNaive": f_snaive,
    "Mean": f_mean,
    "Drift": f_drift,
    "Theta": f_theta,
}


def mae(e):
    return np.mean(np.abs(e))


def rmse(e):
    return np.sqrt(np.mean(e**2))


def smape(a, f):
    return 100 * np.mean(2 * np.abs(a - f) / (np.abs(a) + np.abs(f)))


def season_scale(train):
    return np.mean(np.abs(train[M:] - train[:-M]))


def origins(kind):
    return list(range(INIT, n - H + 1, STEP))


def backtest(kind):
    rows = []
    for fold, t in enumerate(origins(kind)):
        start = 0 if kind == "expanding" else t - WINDOW
        train = vals[start:t]
        actual = vals[t : t + H]
        scale = season_scale(train)
        for name, fn in MODELS.items():
            fc = fn(train, H)
            for h in range(1, H + 1):
                rows.append(
                    {
                        "scheme": kind,
                        "fold": fold,
                        "origin": t,
                        "model": name,
                        "h": h,
                        "actual": actual[h - 1],
                        "forecast": fc[h - 1],
                        "scale": scale,
                    }
                )
    out = pd.DataFrame(rows)
    out["error"] = out["actual"] - out["forecast"]
    return out


bt = pd.concat([backtest("expanding"), backtest("sliding")], ignore_index=True)
print(bt.groupby("scheme")["fold"].nunique())


def metrics(df):
    e = df["error"].values
    return pd.Series(
        {
            "MAE": mae(e),
            "RMSE": rmse(e),
            "sMAPE": smape(df["actual"].values, df["forecast"].values),
            "MASE": np.mean(np.abs(e) / df["scale"].values),
        }
    )


table = bt.groupby(["scheme", "model"]).apply(metrics)
print(table)

for scheme in ["expanding", "sliding"]:
    print(scheme)
    print(table.loc[scheme].sort_values("MASE"))

rank = table.groupby("scheme").rank()
print(rank)

by_h = bt.groupby(["scheme", "model", "h"]).apply(metrics).reset_index()

fig, ax = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for i, scheme in enumerate(["expanding", "sliding"]):
    for j, met in enumerate(["MAE", "MASE"]):
        d = by_h[by_h["scheme"] == scheme]
        for name in MODELS:
            dd = d[d["model"] == name]
            ax[i, j].plot(dd["h"], dd[met], marker="o", label=name)
        ax[i, j].set_title(f"{met} по горизонту, {scheme}")
        ax[i, j].set_xlabel("h")
ax[0, 0].legend()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(2, 1, figsize=(12, 8))
for a, scheme in zip(ax, ["expanding", "sliding"]):
    t_last = bt[bt["scheme"] == scheme]["origin"].max()
    a.plot(y.index, vals, color="black", label="факт")
    for name in MODELS:
        d = bt[
            (bt["scheme"] == scheme) & (bt["origin"] == t_last) & (bt["model"] == name)
        ]
        a.plot(y.index[t_last : t_last + H], d["forecast"].values, marker="o", label=name)
    a.set_xlim(y.index[t_last - 36], y.index[-1])
    a.set_title(f"Прогнозы последнего фолда, {scheme}")
    a.legend()
plt.tight_layout()
plt.show()

best_by_scheme = table.groupby("scheme")["MASE"].idxmin()
print(best_by_scheme)

per_year = pd.Series(vals, index=y.index).groupby(y.index.year).mean()
print(per_year)

lag_cols = [f"lag{k}" for k in range(1, M + 1)]


def make_frame(v):
    rows = []
    for t in range(M, len(v)):
        r = {f"lag{k}": v[t - k] for k in range(1, M + 1)}
        r["month"] = t % M
        r["target"] = v[t]
        r["t"] = t
        rows.append(r)
    return pd.DataFrame(rows)


frame = make_frame(vals)
feat = lag_cols + ["month"]
test_size = 36


def fit_eval(train_df, test_df, seed=0):
    rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    rf.fit(train_df[feat], train_df["target"])
    pred = rf.predict(test_df[feat])
    a = test_df["target"].values
    e = a - pred
    sc = season_scale(vals[: int(train_df["t"].max()) + 1])
    return {
        "MAE": mae(e),
        "RMSE": rmse(e),
        "sMAPE": smape(a, pred),
        "MASE": np.mean(np.abs(e)) / sc,
    }


time_train = frame[frame["t"] < n - test_size]
time_test = frame[frame["t"] >= n - test_size]
res_time = fit_eval(time_train, time_test)

rows = []
for seed in range(20):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(frame))
    test_idx = idx[:test_size]
    train_idx = idx[test_size:]
    r = fit_eval(frame.iloc[train_idx], frame.iloc[test_idx], seed)
    rows.append(r)
res_random = pd.DataFrame(rows)

leak = pd.DataFrame(
    {
        "корректный (по времени)": pd.Series(res_time),
        "случайный split (среднее по 20)": res_random.mean(),
        "случайный split (std)": res_random.std(),
    }
)
leak["завышение качества, раз"] = (
    leak["корректный (по времени)"] / leak["случайный split (среднее по 20)"]
)
print(leak)

sn_test = []
for t in range(n - test_size, n):
    sn_test.append(vals[t - M])
sn_e = vals[n - test_size :] - np.array(sn_test)
print(
    pd.Series(
        {
            "MAE": mae(sn_e),
            "RMSE": rmse(sn_e),
            "sMAPE": smape(vals[n - test_size :], np.array(sn_test)),
            "MASE": mae(sn_e) / season_scale(vals[: n - test_size]),
        },
        name="SeasonalNaive на тех же 36 мес.",
    )
)

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(4)
ax.bar(x - 0.2, [res_time[k] for k in ["MAE", "RMSE", "sMAPE", "MASE"]], 0.4, label="по времени")
ax.bar(
    x + 0.2,
    [res_random[k].mean() for k in ["MAE", "RMSE", "sMAPE", "MASE"]],
    0.4,
    label="случайный split",
)
ax.set_xticks(x)
ax.set_xticklabels(["MAE", "RMSE", "sMAPE", "MASE"])
ax.set_yscale("log")
ax.legend()
ax.set_title("Утечка: RandomForest на лагах")
plt.tight_layout()
plt.show()

alpha = 1 - LEVEL
lo_q, hi_q = alpha / 2, 1 - alpha / 2

scheme = "expanding"
d = bt[bt["scheme"] == scheme]
n_folds = d["fold"].nunique()
cal_folds = int(n_folds * 2 / 3)
rows = []
for variant in ["abs", "rel"]:
    for name in MODELS:
        dm = d[d["model"] == name].copy()
        if variant == "abs":
            dm["r"] = dm["error"]
        else:
            dm["r"] = dm["actual"] / dm["forecast"] - 1
        for h in range(1, H + 1):
            dh = dm[dm["h"] == h]
            cal = dh[dh["fold"] < cal_folds]
            tst = dh[dh["fold"] >= cal_folds]
            q_lo, q_hi = np.quantile(cal["r"], [lo_q, hi_q])
            if variant == "abs":
                lower = tst["forecast"] + q_lo
                upper = tst["forecast"] + q_hi
            else:
                lower = tst["forecast"] * (1 + q_lo)
                upper = tst["forecast"] * (1 + q_hi)
            cover = ((tst["actual"] >= lower) & (tst["actual"] <= upper)).mean()
            rows.append(
                {
                    "variant": variant,
                    "model": name,
                    "h": h,
                    "coverage": cover,
                    "width": (upper - lower).mean(),
                    "n_cal": len(cal),
                    "n_test": len(tst),
                }
            )
iv = pd.DataFrame(rows)
for variant in ["abs", "rel"]:
    v = iv[iv["variant"] == variant]
    print(variant)
    print(v.pivot(index="h", columns="model", values="coverage"))
    print(v.pivot(index="h", columns="model", values="width"))
print(iv.groupby(["variant", "model"])[["coverage", "width"]].mean())

best = table.loc[scheme]["MASE"].idxmin()
print("лучшая по MASE (expanding):", best)

fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for i, variant in enumerate(["abs", "rel"]):
    for name in MODELS:
        dd = iv[(iv["model"] == name) & (iv["variant"] == variant)]
        ax[i, 0].plot(dd["h"], dd["coverage"], marker="o", label=name)
        ax[i, 1].plot(dd["h"], dd["width"], marker="o", label=name)
    ax[i, 0].axhline(LEVEL, color="gray", ls="--")
    ax[i, 0].set_title(f"coverage, {variant} (номинал {LEVEL:.0%})")
    ax[i, 1].set_title(f"width, {variant}")
    ax[i, 0].set_xlabel("h")
    ax[i, 1].set_xlabel("h")
ax[0, 0].legend()
plt.tight_layout()
plt.show()

t_last = d["origin"].max()
dl = d[(d["origin"] == t_last) & (d["model"] == best)].sort_values("h")
bounds = []
for h in range(1, H + 1):
    dh = d[(d["model"] == best) & (d["h"] == h) & (d["fold"] < cal_folds)]
    bounds.append(np.quantile(dh["error"], [lo_q, hi_q]))
bounds = np.array(bounds)
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(y.index, vals, color="black", label="факт")
fidx = y.index[t_last : t_last + H]
ax.plot(fidx, dl["forecast"].values, marker="o", label=f"{best}")
ax.fill_between(
    fidx,
    dl["forecast"].values + bounds[:, 0],
    dl["forecast"].values + bounds[:, 1],
    alpha=0.25,
    label=f"{LEVEL:.0%} интервал",
)
ax.set_xlim(y.index[t_last - 36], y.index[-1])
ax.legend()
ax.set_title("Эмпирический интервал, последний фолд")
plt.tight_layout()
plt.show()

summary = pd.DataFrame(
    {
        "лучшая модель expanding": [table.loc["expanding"]["MASE"].idxmin()],
        "лучшая модель sliding": [table.loc["sliding"]["MASE"].idxmin()],
    }
)
print(summary)
