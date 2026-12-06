# Name: Korbin Awender
# Course: CSCI 130 - 41083
# Project: 7 Forecasting
# Date: 12/6/2026

Part 1 - Make the date
    Part 1.2:
        Both the 30-day and full-year plots show a repeating pattern where order volume rises and falls throughout the week. The main difference is that the 30-day plot makes the weekly cycle easier to see because it focuses on a shorter time period. The full-year plot also shows the weekly fluctuations, but it places more emphasis on the overall upward trend across the year.

    Part 1.3:
        We hold back the last 65 days so we can evaluate the model on data it has never seen before. If the model were tested on the same data it was trained on, the results would not accurately reflect how well it can predict future order volumes. Using separate training and testing data provides a more realistic measure of performance.

Part 2 - Three baselines, no machine learning
    Results:
        Baseline    MAE
        Average     28.59
        Naive       14.25
        Seasonal    8.99

        The seasonal naive model performed best with an MAE of 8.99. It had an advantage because it used the weekly pattern in the data by predicting that each day would be similar to the same weekday from the previous week. The average baseline ignored both trend and seasonality, while the naive model only looked at the previous day. Since the data contains a strong weekly cycle, the seasonal naive model was able to make more accurate predictions.

Part 3 - Build a model, and lose
    Results:
        Naive   14.25
        Linear  14.58

        The linear regression model lost because it only learned the overall upward trend in the data. A straight line can see that order volume gradually increases throughout the year, but it cannot capture the repeating weekly pattern shown in the 30-day plot. Since the weekly cycle has a large effect on order volume, the regression model misses important information. The naive baseline indirectly captures some short-term behavior by using the previous day's value, allowing it to slightly outperform the regression model.

Part 4 - Tell the model what to look at
    Part 4.1:
        After adding weekday information, the model's MAE decreased to 6.59. This is a significant improvement over all previous models and baselines because the model now has information about the weekly pattern that was missing before.

    Part 4.2:
        The theoretical minimum MAE is approximately 6.0 because the remaining variation is random noise that cannot be predicted. My improved model achieved an MAE of 6.59, which is only 0.59 higher than the theoretical limit. This suggests that the model has captured nearly all of the predictable structure in the data, including the trend and weekly seasonality. Because most of the remaining error comes from random noise, there is very little room left for further improvement.