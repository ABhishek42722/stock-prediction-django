# Final evaluation protocol

Written and committed before the test set was used.

## Frozen choices
- **Inputs (14):** rsi, macd, macd_signal, dist_ma10, dist_ma20, dist_ma50, volatility20, sentiment, has_news, covered, n_articles, volume_ratio, earnings_flag, earn_size. Earnings proximity features are not used (no clear gain on validation).
- **earn_size:** each ticker's mean absolute next-day move on flagged **training** rows, times earnings_flag. Built from the training table only and applied to test rows. Tickers with no training rows get the mean of the others.
- **Training data:** the training split only (2018-03 to 2020-06), exactly as validated.
- **Models:** (1) logistic regression, class_weight="balanced", scaled inputs; (2) random forest, 200 trees, min_samples_leaf=20, random_state=42. No other settings.
- **Targets:** big move at 5% (absolute next-day return >= 5%, main) and big rise at 5% (secondary). Both reported whatever the result.
- **Metrics:** average precision (AP); lift = AP / test base rate; real events among the top K days, K = round(64 / 8738 * number of test rows) = 82.
- **Reference run:** the same logistic regression with the 12 inputs that have no earnings features (without earnings_flag and earn_size), to check the earnings finding out of sample.

## Rules
- The script `ml/final_test.py` is run once. If it crashes before printing any numbers, the bug is fixed and it is rerun.
- After any numbers are printed, nothing changes: no new features, settings, models or targets. Whatever the result, it is reported.
- The validation numbers (logistic balanced, 14 inputs, move at 5%: AP 0.239, lift 4.4) are slightly flattered because many variants were compared on that set, so some shrinkage on test is expected.

## My prediction (written before the run)
- Expected lift of the logistic regression on the 5% move on test: 4.0
- Reason (one or two lines, e.g. base rate in 2022, selection on validation): selection on validation,hence shrinkage
- I will say the model "holds up" if the test lift is at least: 3.5
- I expect the 14-input model to beat the 12-input model on test by about: +0.05 AP