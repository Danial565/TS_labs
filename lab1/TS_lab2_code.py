import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

plt.rcParams["figure.figsize"] = (12, 4)
plt.rcParams["axes.grid"] = True


rng = np.random.default_rng(2)
n = 144
idx = pd.date_range("2012-01-01", periods=n, freq="MS")

e = rng.normal(0, 2, n + 1)
w = np.zeros(n)
for t in range(n):
    w[t] = (0.5 * w[t - 1] if t > 0 else 0) + e[t + 1] + 0.3 * e[t] - (0.6 * e[t - 11] if t >= 11 else 0)

# сезонное накопление со стартовым годовым профилем
z = np.zeros(n)
m_ = np.arange(12)
z[:12] = 5 * np.sin(2 * np.pi * m_ / 12) + 2 * np.cos(4 * np.pi * m_ / 12)
for t in range(12, n):
    z[t] = z[t - 12] + w[t]

# накопление со сносом (линейный тренд 0.8 в месяц)
y = 100 + np.cumsum(0.8 + z)

df = pd.DataFrame({"date": idx, "value": y})
df.to_csv("time_series.csv", index=False)
df.head()


# In[3]:


# Читаем сохранённый файл обратно — дальше работаем именно с ним
ts_df = pd.read_csv("time_series.csv", parse_dates=["date"], index_col="date")
ts_df.index.freq = "MS"
ts = ts_df["value"]
print(ts.shape)
ts.describe()


# ## 2. Визуализация временного ряда

# In[4]:


fig, ax = plt.subplots()
ax.plot(ts, color="tab:blue")
ax.set_title("Исходный временной ряд")
ax.set_xlabel("Дата")
ax.set_ylabel("Значение")
plt.show()



fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(ts, lags=36, ax=axes[0], title="ACF исходного ряда")
plot_pacf(ts, lags=36, ax=axes[1], method="ywm", title="PACF исходного ряда")
plt.show()



dec = seasonal_decompose(ts, model="additive", period=12)
fig = dec.plot()
fig.set_size_inches(12, 8)
plt.show()


resid = dec.resid.dropna()
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(resid, lags=24, ax=axes[0], title="ACF остатков декомпозиции")
axes[1].hist(resid, bins=20, edgecolor="k")
axes[1].set_title("Распределение остатков")
plt.show()
print("Среднее остатка: %.3f, СКО остатка: %.3f" % (resid.mean(), resid.std()))



def adf_report(series, name):
    series = series.dropna()
    stat, pvalue, usedlag, nobs, crit, icbest = adfuller(series, autolag="AIC")
    print(f"--- {name} ---")
    print(f"ADF statistic : {stat:.4f}")
    print(f"p-value       : {pvalue:.6f}")
    print(f"Лагов         : {usedlag}, наблюдений: {nobs}")
    print("Критические значения:", {k: round(v, 3) for k, v in crit.items()})
    print("Вывод:", "ряд СТАЦИОНАРЕН (H0 отвергается)" if pvalue < 0.05 else "ряд НЕстационарен (H0 не отвергается)")
    print()
    return pvalue

series_variants = {
    "Исходный ряд": ts,
    "Первая разность (d=1)": ts.diff(),
    "Сезонная разность (D=1, лаг 12)": ts.diff(12),
    "d=1 и D=1": ts.diff().diff(12),
}
adf_pvalues = {name: adf_report(s, name) for name, s in series_variants.items()}
pd.Series(adf_pvalues, name="p-value").to_frame()



ts_stat = ts.diff().diff(12).dropna()

fig, axes = plt.subplots(3, 1, figsize=(12, 9))
axes[0].plot(ts_stat); axes[0].set_title("Ряд после d=1 и D=1 (лаг 12)")
plot_acf(ts_stat, lags=36, ax=axes[1], title="ACF стационарного ряда")
plot_pacf(ts_stat, lags=36, ax=axes[2], method="ywm", title="PACF стационарного ряда")
plt.tight_layout()
plt.show()




h = 24
train, test = ts.iloc[:-h], ts.iloc[-h:]
print("train:", train.index[0].date(), "->", train.index[-1].date(), len(train))
print("test :", test.index[0].date(), "->", test.index[-1].date(), len(test))




def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse, mape(y_true, y_pred)

candidates = [
    ((2, 1, 0), (0, 1, 1, 12)),   # выбранная по ACF/PACF
    ((2, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 1), (0, 1, 1, 12)),
    ((1, 1, 0), (0, 1, 1, 12)),
    ((1, 1, 1), (1, 1, 1, 12)),
    ((1, 1, 0), (1, 1, 0, 12)),
]
rows = []
for order, sorder in candidates:
    m = SARIMAX(train, order=order, seasonal_order=sorder).fit(disp=False)
    pred = m.get_forecast(h).predicted_mean
    mae_, rmse_, mape_ = evaluate(test, pred)
    rows.append({"order": order, "seasonal_order": sorder, "AIC": round(m.aic, 1),
                 "BIC": round(m.bic, 1), "MAE": round(mae_, 2), "RMSE": round(rmse_, 2), "MAPE, %": round(mape_, 2)})
pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)




order, seasonal_order = (2, 1, 0), (0, 1, 1, 12)
model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
res = model.fit(disp=False)
print(res.summary())



fc = res.get_forecast(steps=h)
forecast = fc.predicted_mean
conf = fc.conf_int(alpha=0.05)

fig, ax = plt.subplots(figsize=(13, 5))
ax.plot(ts, label="Исходные данные", color="tab:blue")
ax.plot(forecast, label="Прогноз SARIMA(2,1,0)(0,1,1,12)", color="tab:red", lw=2)
ax.fill_between(conf.index, conf.iloc[:, 0], conf.iloc[:, 1], color="tab:red", alpha=0.15, label="95% доверительный интервал")
ax.axvline(test.index[0], color="gray", ls="--", label="Начало тестовой выборки")
ax.set_title("Прогноз модели и исходные данные")
ax.set_xlabel("Дата"); ax.set_ylabel("Значение")
ax.legend()
plt.show()



res.plot_diagnostics(figsize=(13, 8))
plt.tight_layout()
plt.show()

mae_, rmse_, mape_ = evaluate(test, forecast)
metrics = pd.DataFrame({"Значение": [mae_, rmse_, mape_]}, index=["MAE", "RMSE", "MAPE, %"]).round(3)
print(metrics)

seasonal_naive = ts.shift(12).iloc[-h:]
mae_n, rmse_n, mape_n = evaluate(test, seasonal_naive)
pd.DataFrame({
    "SARIMA(2,1,0)(0,1,1,12)": [mae_, rmse_, mape_],
    "Сезонный наивный (y[t-12])": [mae_n, rmse_n, mape_n],
}, index=["MAE", "RMSE", "MAPE, %"]).round(3)


err = test - forecast
fig, ax = plt.subplots()
ax.bar(err.index, err.values, width=20, color="tab:purple")
ax.axhline(0, color="k", lw=0.8)
ax.set_title("Ошибка прогноза (факт − прогноз) на тестовой выборке")
plt.show()
