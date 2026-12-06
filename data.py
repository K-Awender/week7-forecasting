# Name: Korbin Awender
# Course: CSCI 130 - 41083
# Project: 7 Forecasting
# Date: 12/6/2026

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
DAYS = 365

day = np.arange(DAYS)
trend = 100 + 0.15 * day
weekly = 20 * np.sin(2 * np.pi * day / 7)
noise = rng.normal(0, 8, DAYS)

volume = trend + weekly + noise

split = 300
train, test = volume[:split], volume[split:]

def mae(actual, predicted):
    return np.mean(np.abs(np.asarray(actual) 
                          - np.asarray(predicted)))

avg_pred = np.full(len(test), np.mean(train))
avg_mae = mae(test, avg_pred)

naive_pred = volume[split-1:-1]
naive_mae = mae(test, naive_pred)

seasonal_pred = volume[split-7:-7]
seasonal_mae = mae(test, seasonal_pred)

coef = np.polyfit(day[:split], train, 1)
linreg = np.polyval(coef, day[split:])

linreg_mae = mae(test, linreg)

X = np.column_stack(
    [day[:split]] +
    [(day[:split] % 7 == k).astype(float) for k in range(7)]
)

beta, *_ = np.linalg.lstsq(X, train, rcond=None)

Xt = np.column_stack(
    [day[split:]] +
    [(day[split:] % 7 == k).astype(float) for k in range(7)]
)

better = Xt @ beta

better_mae = mae(test, better)

print(better_mae)

print(f"Average: {avg_mae:.2f}")
print(f"Naive: {naive_mae:.2f}")
print(f"Seasonal Naive: {seasonal_mae:.2f}")
print(f"Linear Regression: {linreg_mae:.2f}")