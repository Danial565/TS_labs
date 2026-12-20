import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose, STL, MSTL
from statsmodels.tsa.stattools import acf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

plt.rcParams["figure.figsize"] = (13, 4)
plt.rcParams["axes.grid"] = True

rng = np.random.default_rng(7)
n = 24 * 7 * 10
idx = pd.date_range("2024-01-01", periods=n, freq="h")
t = np.arange(n)
hour, dow = idx.hour.values, idx.dayofweek.values

true_trend = 100 * np.exp(0.0004 * t)
true_daily = 1 + 0.30 * np.sin(2 * np.pi * (hour - 6) / 24) + 0.10 * np.sin(4 * np.pi * (hour - 3) / 24)
true_weekly = np.array([1.05, 1.07, 1.06, 1.05, 1.00, 0.85, 0.82])[dow]

e = rng.normal(0, 0.02, n)
ar = np.zeros(n)
for i in range(1, n):
    ar[i] = 0.3 * ar[i - 1] + e[i]

y = true_trend * true_daily * true_weekly * np.exp(ar)

pd.DataFrame({"datetime": idx, "load": y}).to_csv("seasonal_series.csv", index=False)


s = pd.read_csv("seasonal_series.csv", parse_dates=["datetime"], index_col="datetime")["load"]
s.index.freq = "h"
print(s.shape, s.index[0], "->", s.index[-1])
s.describe().round(2)

fig, axes = plt.subplots(2, 1, figsize=(13, 7))
axes[0].plot(s, lw=0.7)
axes[0].set_title("Исходный ряд (почасовые данные)")
# две недели крупно: начало и конец ряда в одном масштабе
w = 24 * 14
axes[1].plot(np.arange(w), s.iloc[:w].values, label="первые 2 недели")
axes[1].plot(np.arange(w), s.iloc[-w:].values, label="последние 2 недели")
axes[1].set_title("Начало и конец ряда в одном масштабе: размах колебаний вырос вместе с уровнем")
axes[1].set_xlabel("часы от начала отрезка")
axes[1].legend()
plt.tight_layout(); plt.show()

daily_stats = s.resample("D").agg(["mean", "max", "min"])
daily_stats["range"] = daily_stats["max"] - daily_stats["min"]
daily_stats["range_rel"] = daily_stats["range"] / daily_stats["mean"]

weekday = daily_stats[daily_stats.index.dayofweek == 1]   # вторники
print(weekday[["mean", "range", "range_rel"]].round(2).iloc[[0, -1]])
print()
print("Корреляция «среднее за сутки — размах за сутки» (все дни):  %.2f" % daily_stats["mean"].corr(daily_stats["range"]))
print("Корреляция «среднее за сутки — относительный размах»:        %.2f" % daily_stats["mean"].corr(daily_stats["range_rel"]))


# In[6]:


fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].scatter(daily_stats["mean"], daily_stats["range"], s=14)
axes[0].set_title("Суточный размах растёт с уровнем\n→ мультипликативная модель")
axes[0].set_xlabel("среднее за сутки"); axes[0].set_ylabel("размах за сутки (max − min)")
axes[1].plot(np.log(s), lw=0.7)
axes[1].set_title("После логарифма: размах колебаний примерно постоянен\n→ в логарифмах модель аддитивная")
plt.tight_layout(); plt.show()


ls = np.log(s)



classic = {}
for p in (24, 168):
    classic[("add", p)] = seasonal_decompose(s, model="additive", period=p)
    classic[("mul", p)] = seasonal_decompose(s, model="multiplicative", period=p)

fig = classic[("mul", 168)].plot()
fig.set_size_inches(13, 8)
fig.suptitle("Классическая мультипликативная декомпозиция, period=168", y=1.01)
plt.show()


# In[9]:


fig = classic[("mul", 24)].plot()
fig.set_size_inches(13, 8)
fig.suptitle("Классическая мультипликативная декомпозиция, period=24 (недельная сезонность осталась в остатке)", y=1.01)
plt.show()



stl24 = STL(ls, period=24, robust=True).fit()
stl168 = STL(ls, period=168, robust=True).fit()

fig = stl168.plot()
fig.set_size_inches(13, 8)
fig.suptitle("STL для log(y), period=168", y=1.01)
plt.show()

mstl = MSTL(ls, periods=(24, 168)).fit()
fig = mstl.plot()
fig.set_size_inches(13, 10)
fig.suptitle("MSTL для log(y), periods=(24, 168), параметры по умолчанию", y=1.01)
plt.show()
mstl.seasonal.head(3)


def log_resid(name):
    if name == "classic add 24":   r = np.log(s / (s - classic[("add", 24)].resid))
    elif name == "classic add 168": r = np.log(s / (s - classic[("add", 168)].resid))
    elif name == "classic mul 24":  r = np.log(classic[("mul", 24)].resid)
    elif name == "classic mul 168": r = np.log(classic[("mul", 168)].resid)
    elif name == "STL 24":          r = stl24.resid
    elif name == "STL 168":         r = stl168.resid
    elif name == "MSTL (24,168)":   r = mstl.resid
    return r.dropna()

def resid_table(names, resid_fn=log_resid):
    rows = []
    for name in names:
        r = resid_fn(name)
        a = acf(r, nlags=168)
        band = 1.96 / np.sqrt(len(r))
        third = len(r) // 3
        rows.append({
            "метод": name,
            "СКО остатка": r.std(),
            "ACF(1)": a[1],
            "ACF(24)": a[24],
            "ACF(168)": a[168],
            "доля значимых лагов 1..168": np.mean(np.abs(a[1:]) > band),
            "СКО 1-я треть": r.iloc[:third].std(),
            "СКО 3-я треть": r.iloc[-third:].std(),
        })
    return pd.DataFrame(rows).set_index("метод").round(3)

methods = ["classic add 24", "classic add 168", "classic mul 24", "classic mul 168", "STL 24", "STL 168", "MSTL (24,168)"]
cmp_default = resid_table(methods)
cmp_default


# In[13]:


fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
for ax, name in zip(axes, ["classic mul 24", "classic mul 168", "STL 168", "MSTL (24,168)"]):
    r = log_resid(name)
    ax.plot(r, lw=0.6)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(f"{name}: остаток в логарифмической шкале, СКО = {r.std():.4f}")
plt.tight_layout(); plt.show()


fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for ax, name in zip(axes.ravel(), ["classic mul 24", "classic mul 168", "STL 168", "MSTL (24,168)"]):
    plot_acf(log_resid(name), lags=200, ax=ax, title=f"ACF остатка: {name}")
    ax.set_ylim(-0.7, 1.0)
plt.tight_layout(); plt.show()

rows = {}
for name in ["classic mul 24", "classic mul 168", "STL 168", "MSTL (24,168)"]:
    a = acf(log_resid(name), nlags=168)
    rows[name] = {f"лаг {k}": round(a[k], 2) for k in (24, 48, 72, 96, 120, 144, 168)}
pd.DataFrame(rows).T

true_log_trend = np.log(true_trend)

def trend_rmse(tr):
    d = tr.values - true_log_trend
    return np.sqrt(np.mean((d - d.mean()) ** 2))

rows = []
for seas in (7, 13, 25, 53, 101):
    for trd in (169, 337, 673, 1345):
        r = STL(ls, period=168, seasonal=seas, trend=trd, robust=True).fit()
        a = acf(r.resid, nlags=168)
        rows.append({
            "seasonal": seas, "trend": trd,
            "СКО остатка": r.resid.std(),
            "ACF(168)": a[168],
            "шероховатость тренда": np.std(np.diff(r.trend.values)) * 1e4,
            "ошибка тренда vs истинный": trend_rmse(r.trend),
        })
grid = pd.DataFrame(rows).round(4)
grid.pivot(index="seasonal", columns="trend", values="СКО остатка")


print("Ошибка восстановления тренда (RMSE в логарифмах):")
print(grid.pivot(index="seasonal", columns="trend", values="ошибка тренда vs истинный").to_string())
print("Шероховатость тренда (СКО первых разностей, ×1e-4):")
print(grid.pivot(index="seasonal", columns="trend", values="шероховатость тренда").round(2).to_string())


fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for trd in (169, 337, 673, 1345):
    r = STL(ls, period=168, seasonal=25, trend=trd, robust=True).fit()
    axes[0].plot(r.trend - r.trend.iloc[0], lw=1, label=f"trend={trd}")
axes[0].plot(idx, true_log_trend - true_log_trend[0], "k--", lw=1.2, label="истинный тренд")
axes[0].set_title("Тренд (log-шкала, сдвинут в 0) при разных окнах `trend`")
axes[0].legend()

for trd in (169, 673):
    r = STL(ls, period=168, seasonal=25, trend=trd, robust=True).fit()
    axes[1].plot(r.trend.iloc[:24*21] - r.trend.iloc[0], label=f"trend={trd}")
axes[1].plot(idx[:24*21], (true_log_trend - true_log_trend[0])[:24*21], "k--", label="истинный")
axes[1].set_title("Первые 3 недели: узкое окно даёт волнообразные отклонения")
axes[1].legend()
plt.tight_layout(); plt.show()


fig, ax = plt.subplots(figsize=(13, 4.5))
for seas in (7, 25, 101):
    r = STL(ls, period=168, seasonal=seas, trend=673, robust=True).fit()
    prof = r.seasonal.groupby((idx.dayofweek * 24 + idx.hour)).mean()
    ax.plot(prof.values, lw=1, label=f"seasonal={seas}")
ax.set_title("Средний сезонный профиль недели (log-шкала) при разных `seasonal`")
ax.set_xlabel("час недели (0 = понедельник 00:00)")
ax.legend(); plt.show()

for seas in (7, 25, 101):
    r = STL(ls, period=168, seasonal=seas, trend=673, robust=True).fit()
    weeks = r.seasonal.values.reshape(10, 168)
    print(f"seasonal={seas:>3}: разброс профиля между неделями (СКО по неделям, среднее по часам) = {weeks.std(axis=0).mean():.4f}")


true_s24 = np.log(true_daily) - np.log(true_daily).mean()
true_s168 = np.log(true_weekly) - np.log(true_weekly).mean()

def rmse_c(est, truth):
    d = np.asarray(est) - truth
    return np.sqrt(np.mean((d - d.mean()) ** 2))

rows = []
mstl_fits = {}
for win in [(11, 15), (25, 25), (25, 101), (53, 101), (101, 201)]:
    m = MSTL(ls, periods=(24, 168), windows=win).fit()
    mstl_fits[win] = m
    a = acf(m.resid, nlags=168)
    rows.append({
        "windows": win,
        "СКО остатка": m.resid.std(),
        "ACF(24)": a[24], "ACF(168)": a[168],
        "ошибка суточной (24)": rmse_c(m.seasonal["seasonal_24"], true_s24),
        "ошибка недельной (168)": rmse_c(m.seasonal["seasonal_168"], true_s168),
    })
pd.DataFrame(rows).set_index("windows").round(4)

mstl_final = MSTL(ls, periods=(24, 168), windows=(53, 101)).fit()

fig = mstl_final.plot()
fig.set_size_inches(13, 10)
fig.suptitle("MSTL (финальные параметры): periods=(24, 168), windows=(53, 101)", y=1.01)
plt.show()

daily_factor = np.exp(mstl_final.seasonal["seasonal_24"]).groupby(idx.hour).mean()
weekly_factor = np.exp(mstl_final.seasonal["seasonal_168"]).groupby(idx.dayofweek).mean()
level = np.exp(mstl_final.trend)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(level, label="восстановленный (MSTL)")
axes[0].plot(idx, true_trend, "k--", label="истинный")
axes[0].set_title("Тренд (уровень, в исходных единицах)"); axes[0].legend()

axes[1].plot(daily_factor.index, daily_factor.values, "o-", label="MSTL")
axes[1].plot(range(24), (true_daily[:24] / np.exp(np.log(true_daily[:24]).mean())), "k--", label="истинный")
axes[1].set_title("Суточный множитель по часам"); axes[1].set_xlabel("час суток"); axes[1].legend()

axes[2].bar(["Пн","Вт","Ср","Чт","Пт","Сб","Вс"], weekly_factor.values, label="MSTL")
axes[2].plot(["Пн","Вт","Ср","Чт","Пт","Сб","Вс"], np.array([1.05,1.07,1.06,1.05,1.00,0.85,0.82]) / np.exp(np.log([1.05,1.07,1.06,1.05,1.00,0.85,0.82]).mean()), "ko--", label="истинный")
axes[2].set_title("Недельный множитель по дням недели"); axes[2].legend()
plt.tight_layout(); plt.show()

final_stl = STL(ls, period=168, seasonal=25, trend=673, robust=True).fit()

def log_resid_final(name):
    return {"classic add 168": log_resid("classic add 168"),
            "classic mul 168": log_resid("classic mul 168"),
            "STL 168 (default)": stl168.resid,
            "STL 168 (seasonal=25, trend=673)": final_stl.resid,
            "MSTL (default)": mstl.resid,
            "MSTL (windows=53,101)": mstl_final.resid}[name].dropna()

final_names = ["classic add 168", "classic mul 168", "STL 168 (default)",
               "STL 168 (seasonal=25, trend=673)", "MSTL (default)", "MSTL (windows=53,101)"]
final_cmp = resid_table(final_names, log_resid_final)
final_cmp


lb = {}
for name in final_names:
    r = log_resid_final(name)
    lb[name] = acorr_ljungbox(r, lags=[24, 168], return_df=True)["lb_pvalue"].values
pd.DataFrame(lb, index=["p-value, lag 24", "p-value, lag 168"]).T.map(lambda v: f"{v:.2g}")


true_season_total = np.log(true_daily) + np.log(true_weekly)
true_season_total = true_season_total - true_season_total.mean()

def rmse_valid(est, truth):
    est = pd.Series(np.asarray(est), index=idx); ok = est.notna().values
    d = est.values[ok] - truth[ok]
    return np.sqrt(np.mean((d - d.mean()) ** 2))

cm = classic[("mul", 168)]
rows = {
    "classic mul 168": (np.log(cm.trend), np.log(cm.seasonal)),
    "STL 168 (default)": (stl168.trend, stl168.seasonal),
    "STL 168 (seasonal=25, trend=673)": (final_stl.trend, final_stl.seasonal),
    "MSTL (default)": (mstl.trend, mstl.seasonal.sum(axis=1)),
    "MSTL (windows=53,101)": (mstl_final.trend, mstl_final.seasonal.sum(axis=1)),
}
truth_cmp = pd.DataFrame(
    {name: {"ошибка тренда": rmse_valid(tr, true_log_trend),
            "ошибка суммарной сезонности": rmse_valid(se, true_season_total)}
     for name, (tr, se) in rows.items()}).T.round(4)
truth_cmp


fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
cmp = final_cmp
axes[0].barh(cmp.index, cmp["СКО остатка"])
axes[0].axvline(ar.std(), color="k", ls="--", label=f"истинный шум ≈ {ar.std():.3f}")
axes[0].set_title("СКО остатка (log-шкала)"); axes[0].legend(); axes[0].invert_yaxis()
axes[1].barh(cmp.index, cmp["доля значимых лагов 1..168"], color="tab:orange")
axes[1].set_title("Доля значимых лагов ACF остатка (1..168)"); axes[1].invert_yaxis()
plt.tight_layout(); plt.show()