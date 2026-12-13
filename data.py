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

# Part 1.1: Full-year chart
plt.figure(figsize=(10, 5))
plt.plot(day, volume)
plt.title("Synthetic Daily Volume - Full Year")
plt.xlabel("Day")
plt.ylabel("Volume")
plt.grid(True)
plt.show()

# Part 1.1: First 30 days chart
plt.figure(figsize=(10, 5))
plt.plot(day[:30], volume[:30])
plt.title("Synthetic Daily Volume - First 30 Days")
plt.xlabel("Day")
plt.ylabel("Volume")
plt.grid(True)
plt.show()

split = 300
train, test = volume[:split], volume[split:]

def mae(actual, predicted):
    return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))

# Average forecast
avg_pred = np.full(len(test), np.mean(train))
avg_mae = mae(test, avg_pred)

# Naive forecast
naive_pred = volume[split - 1:-1]
naive_mae = mae(test, naive_pred)

# Seasonal naive forecast
seasonal_pred = volume[split - 7:-7]
seasonal_mae = mae(test, seasonal_pred)

# Simple linear regression
coef = np.polyfit(day[:split], train, 1)
linreg = np.polyval(coef, day[split:])
linreg_mae = mae(test, linreg)

# Improved regression with day-of-week effects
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

print("MAE Results")
print(f"Average: {avg_mae:.2f}")
print(f"Naive: {naive_mae:.2f}")
print(f"Seasonal Naive: {seasonal_mae:.2f}")
print(f"Linear Regression: {linreg_mae:.2f}")
print(f"Improved Regression: {better_mae:.2f}")