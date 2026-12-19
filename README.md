# Stock Prediction Service (Backend API)

A REST API built with Django, Django REST Framework, and PostgreSQL that stores stock price records and model predictions, and exposes a per-stock prediction history. The prediction model itself is planned (see the Roadmap).

## Status

| Area | Status |
|---|---|
| Data model, migrations, database constraints | Done |
| REST API: stocks, predictions, per-stock history | Done |
| Layered validation | Done |
| Automated API tests (7) | Done |
| Data collection and ML model | Planned |
| Prediction endpoint and CSV batch upload | Planned |
| Deployment | Planned |

## Tech stack

Python, Django, Django REST Framework, PostgreSQL, psycopg, python-dotenv

## Setup

**Prerequisites:** Python 3.12 or newer and PostgreSQL.

1. Clone the repository and create a virtual environment:
   ```
   git clone https://github.com/ABhishek42722/stock-prediction-django.git
   cd stock-prediction-django
   python -m venv venv
   venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Create the database (in `psql`):
   ```sql
   CREATE USER stock_user WITH PASSWORD 'choose-a-password';
   CREATE DATABASE stockpredictor OWNER stock_user;
   ALTER USER stock_user CREATEDB;
   ```
3. Create your `.env` file from the template and set the password:
   ```
   copy .env.example .env       # macOS/Linux: cp .env.example .env
   ```
4. Build the tables and start the server:
   ```
   python manage.py migrate
   python manage.py createsuperuser
   python manage.py runserver
   ```

The API is then available at `http://127.0.0.1:8000/api/`.

## API endpoints

| Method | URL | Description |
|---|---|---|
| GET, POST | `/api/stocks/` | List stocks, create a stock |
| GET, PUT, PATCH, DELETE | `/api/stocks/<id>/` | Retrieve, update, or delete one stock |
| GET | `/api/stocks/<id>/predictions/` | Prediction history for one stock (404 if the stock does not exist) |
| GET, POST | `/api/predictions/` | List predictions, create a prediction |
| GET, PUT, PATCH, DELETE | `/api/predictions/<id>/` | Retrieve, update, or delete one prediction |

**Example:** create a prediction

```
POST /api/predictions/
{"stock": 1, "threshold": 5, "probability": 0.64}
```
```
201 Created
{
    "id": 2,
    "stock": 1,
    "threshold": 5,
    "probability": 0.64,
    "predicted_at": "2026-10-31T15:54:12.419935Z"
}
```


### Data notes

- **News:** FNSPID (public dated financial news), filtered to 2018-01-01 through 2023. The dataset window runs 2018 to 2023.
- **Prices:** Yahoo Finance via `yfinance`, split- and dividend-adjusted.
- **Ticker universe:** 23 of the 30 planned tickers. COIN, META, RIVN, PLTR, UPST, AFRM and MRNA have no usable news in FNSPID. I checked all 8,552 symbols in the file. The only near-match, `FB` (Facebook's old symbol), has 433 articles between Feb and Jun 2020, which is too few to use, so META was dropped.
- **Reproduce the check:** `python ml/check_symbols.py`

## Data Split

The model data is split into train, validation and test sets by date.

A **big rise** is a stock whose close the next trading day is at least 9% higher than its close today (`label_return >= 9`). This is the rare event the model tries to catch.

| Split | Dates | Rows | Big rises | Share of rows |
| --- | --- | --- | --- | --- |
| Train | 2018-03-14 to 2020-06-30 | 12,738 | 118 | 0.93% |
| Validation | 2020-07-01 to 2021-12-31 | 8,738 | 58 | 0.66% |
| Test | 2022-01-03 to 2023-12-08 | 11,201 | 101 | 0.90% |

The train and validation end dates (`TRAIN_END` and `VALID_END`) are stored in `ml/config.py` and read by `ml/split.py`. The test set starts the day after `VALID_END` and runs to the end of the data, which is set by the cutoff date in the same file.

**Why by date and not shuffled:** a model is only useful if it predicts the future from the past, so it must train on earlier days and be tested on later ones. A random split would train on days that come after the test days. It would also put rows from the same day, or from neighbouring days, on both sides: rolling features such as `dist_ma50` share almost all their prices from one day to the next, so the test rows would partly copy the training rows. Both effects make the test score look better than it is.

**Read the scores with the base rate in mind:** the share of big rises differs between the splits (validation is calmer than the test period), and precision depends on how common big rises are.


## Experiments and findings

**Goal.** Rank trading days by how likely a stock is to make a large move the next trading day, using price indicators, FinBERT news sentiment and earnings dates. This is a research exercise, not a trading signal.

**Setup.** 23 tickers, 2018-03-14 to 2023-12-08. Split by date: train 2018-03 to 2020-06, validation 2020-07 to 2021-12 (8,738 rows), test 2022-01 to 2023-12 (11,201 rows). **The test set has not been used.** All results below are on validation.

**Targets.**
- *Big rise at X%*: the next trading day's close is at least X% above today's (X = 9 or 5).
- *Big move at 5%*: the absolute next-day return is at least 5% (either direction).

**Metrics.** Big events are rare, so accuracy is meaningless. I report average precision (AP), the *lift* (AP divided by the base rate: how many times better than chance the ranking is), and the number of real events among the 64 highest-ranked days. Base rates on validation: 0.66% (rise at 9%), 3.2% (rise at 5%), 5.4% (move at 5%). Measured noise: about 0.003 in AP for logistic regression, and about 0.002 in AP and 3 hits in the top 64 for the random forest (random row draws), so smaller differences are not interpreted.

| Experiment | Result (validation) |
| --- | --- |
| Class weights, rise at 9% (58 positives), logistic plain / balanced | AP 0.028 / 0.047 (lift 4.3 / 7.1) |
| 5-day carry-forward of sentiment on days without news | No measurable difference (dropped) |
| Removing the neutral score | No loss (dropped) |
| Price-only inputs vs all news inputs, rise at 9% | AP 0.027 / 0.046 vs 0.028 / 0.047: within noise |
| Rise at 5%: logistic plain / balanced | AP 0.099 / 0.102 (lift 3.1 / 3.2) |
| Rise at 5%: random forest, min leaf 20 / 100 / 300 | AP 0.097 / 0.102 / 0.100 (lift 3.1 / 3.2 / 3.2) |
| Adding `volume_ratio` (volume / previous 20-day average), rise at 5% | Logistic 0.099 / 0.102 to 0.106 / 0.111; forest 0.105 to 0.106 |
| Big move at 5%: price-only vs 12 inputs, logistic plain / balanced | AP 0.171 / 0.179 vs 0.186 / 0.193 (lift 3.4 / 3.6) |
| **Adding `earnings_flag`, move at 5%**, logistic plain / balanced | **AP 0.186 / 0.193 to 0.227 / 0.227 (lift 4.2 / 4.2); real moves in the top 64: 15 / 17 to 29 / 23** |
| **Adding `earnings_flag`, rise at 5%**, logistic plain / balanced | **AP 0.106 / 0.111 to 0.120 / 0.122 (lift 3.8 / 3.9); real rises in the top 64: 11 / 9 to 18 / 14** |

**What I found.**
- Class weighting helped most where the event is rarest (rise at 9%), and made no difference at 5%.
- Daily news sentiment added at most a very small effect. Different models (logistic regression and a random forest, at several settings) all land at about 3 times chance, so the model type is not the limit. The limit is the information in the inputs.
- Large one-day moves are largely earnings reactions. An earnings flag (placed on the row whose next-day return contains the report's reaction: the report date for reports at 16:00 or later, the previous trading day for earlier ones) raised AP by about 0.03 to 0.04 for big moves, ten times the noise, and nearly doubled the real moves in the top 64 for the plain model. For the big-rise target the gain is smaller (about +0.01), because the flag says when a large move is likely, not its direction. Earnings dates are scheduled and public in advance, so using them is not leakage.

**Limitations.**
- Many variants were compared on the same validation set (58 to 276 positives for rises), which flatters the best one slightly. The test set stays sealed for one final evaluation.
- The earnings flag was chosen after a count over 2018 to 2023, which includes the test period. The effect was large and the reason is standard, but such checks should be run on training data only.
- No trading rule, costs or backtest were tested. This is not a trading signal.

**Pipeline** (adjust to your file names): `download_prices.py` → `filter_news.py` → `score_headlines.py` → `build_sentiment.py` → `download_earnings.py` → `features.py` → `join_sentiment.py` → `split.py` → `train_baseline.py`.

**Next steps.** Check the earnings flag with the random forest, try SMOTE (training set only), consider a gap between the splits, and run one final evaluation on the test set.

**Goal.** Rank trading days by how likely a stock is to make a large move the next trading day, using price indicators, FinBERT news sentiment, volume and earnings timing. This is a research exercise, not a trading signal.

**Setup.** 23 tickers, 2018-03-14 to 2023-12-08, split by date: train 2018-03 to 2020-06 (12,738 rows), validation 2020-07 to 2021-12 (8,738 rows), test 2022-01 to 2023-12 (11,201 rows). **The test set has not been used.** All results below are on validation.

**Targets.**
- *Big rise at X%*: the next trading day's close is at least X% above today's (X = 9 or 5).
- *Big move at 5%*: the absolute next-day return is at least 5% (either direction).

**Inputs (14 in the final set).** RSI, MACD and its signal line, distance to the 10, 20 and 50-day averages, 20-day volatility, daily news sentiment, news flags (`has_news`, `covered`, `n_articles`), `volume_ratio` (volume divided by the previous 20-day average), `earnings_flag` (the row whose next-day return contains an earnings reaction) and `earn_size` (the ticker's typical absolute move on report days, computed on training rows only and set to 0 on non-report days).

**Metrics.** Big events are rare, so accuracy is meaningless. I report average precision (AP), the *lift* (AP divided by the base rate, i.e. how many times better than chance the ranking is) and the number of real events among the 64 highest-ranked validation days. Base rates on validation: 0.66% (rise at 9%), 3.2% (rise at 5%), 5.4% (move at 5%). Measured noise: about 0.003 AP for logistic regression and about 0.002 AP and 3 hits for the random forest at leaf 100 (not measured at leaf 20), so smaller differences are not interpreted.

| Experiment | Result (validation) |
| --- | --- |
| Class weights, rise at 9% (58 positives), logistic plain / balanced | AP 0.028 / 0.047 (lift 4.3 / 7.1) |
| 5-day carry-forward of sentiment on days without news | No measurable difference (dropped) |
| Removing the neutral sentiment score | No loss (dropped) |
| Price-only vs news inputs, rise at 9% | AP 0.027 / 0.046 vs 0.028 / 0.047: within noise |
| Rise at 5%: logistic plain / balanced | AP 0.099 / 0.102 (lift 3.1 / 3.2) |
| Rise at 5%: random forest, min leaf 20 / 100 / 300 | AP 0.097 / 0.102 / 0.100 |
| Adding `volume_ratio`, rise at 5% | Logistic 0.099 / 0.102 to 0.106 / 0.111; forest 0.105 to 0.106 |
| Big move at 5%: price-only vs 12 inputs, logistic plain / balanced | AP 0.171 / 0.179 vs 0.186 / 0.193 (lift 3.4 / 3.6) |
| **Adding `earnings_flag`, move at 5%**, logistic plain / balanced | **AP 0.186 / 0.193 to 0.227 / 0.227 (lift 4.2); real moves in the top 64: 15 / 17 to 29 / 23** |
| **Adding `earnings_flag`, rise at 5%**, logistic plain / balanced | **AP 0.106 / 0.111 to 0.120 / 0.122 (lift 3.8 / 3.9); real rises in the top 64: 11 / 9 to 18 / 14** |
| `earnings_flag` in the random forest, move at 5% | Leaf 100: 0.184 to 0.190 (small); leaf 20: 0.187 to 0.214 (top-64 hits 20 to 24). The forest needs small leaves to use a flag that covers only about 1.6% of rows |
| Adding `earn_size`, move at 5%, logistic plain / balanced | AP 0.227 / 0.227 to 0.235 / 0.239 (lift 4.4) |
| Adding `earn_size`, rise at 5%, logistic plain / balanced | AP 0.120 / 0.122 to 0.125 / 0.126: within noise |
| Adding `earn_size`, forest leaf 20 | Move: 0.214 to 0.235 (top-64 hits 24 to 31). Rise: 0.109 to 0.115 |
| Adding `days_to_earn` and `days_since_earn` (capped at 10 days), 14 to 16 inputs | AP changes of +0.002 to +0.005 in all six runs, mostly within noise: no clear gain (not used) |
| SMOTE (training rows only), logistic, move / rise | AP 0.240 / 0.123, against 0.239 / 0.126 for class weights: no gain |
| SMOTE (training rows only), forest leaf 20, move | AP 0.216 against 0.235 without it: worse (the forest overfits the synthetic rows) |

**Current best (validation).** Logistic regression with class weights, 14 inputs, big move at 5%: AP 0.239, lift 4.4, 28 real moves in the top 64 days. Random forest (leaf 20): AP 0.235, lift 4.3, 31 in the top 64.

**What I found.**
- Class weighting helped most where the event is rarest (rise at 9%) and made little difference at 5%. SMOTE did no better than class weights, and hurt the forest.
- Daily news sentiment added at most a very small effect. Different models (logistic regression, random forest at several settings) land at about the same level, so the model type is not the limit. The limit is the information in the inputs.
- Large one-day moves are largely earnings reactions. An earnings flag (on the row whose next-day return contains the reaction: the report date for reports at 16:00 or later, the previous trading day for earlier ones) was the largest single gain: AP up by about 0.04 for big moves, about ten times the noise, and nearly twice as many real moves in the top 64. For the big-rise target the gain is smaller (about +0.01), because the flag says *when* a large move is likely, not its direction. Earnings dates are scheduled and public, so using them is not leakage.
- Each further earnings feature added less than the one before (flag +0.04, `earn_size` +0.01, proximity +0.004), because they overlap the flag.

**Limitations.**
- Many variants were compared on the same validation set, which flatters the best one slightly. The test set stays sealed for one final evaluation.
- The earnings flag was chosen after a count over 2018 to 2023, which includes the test period. Such checks should use training data only.
- `earn_size` rests on about 8 reports per ticker in the training period, and each training row's own label is part of its ticker's average (this inflates the feature on training rows only). A ticker with no training rows (DKNG) gets the average of the others.
- No trading rule, costs or backtest were tested. This is not a trading signal.

**Pipeline** (adjust to your file names): `download_prices.py` → `filter_news.py` → `score_headlines.py` → `build_sentiment.py` → `download_earnings.py` → `features.py` → `join_sentiment.py` → `split.py` → `train_baseline.py`.

**Next steps.** One final evaluation on the test set with the frozen choices (14 inputs, logistic regression with class weights and the random forest), then add the result here.


## Validation

Invalid data is rejected with a `400` response that names the field.

| Rule | Enforced by |
|---|---|
| One record per symbol and date | Serializer, plus a database unique constraint |
| Price must be greater than 0 | Serializer (`validate_price`) |
| Threshold must be 3, 5, 7, or 9 | Model `choices`, reused by the serializer |
| Probability must be between 0 and 1 | Model validators (reused by the serializer), plus a database check constraint |
| A prediction must reference an existing stock | Serializer (foreign key check) |

## Design decisions

- **Layered validation.** The serializer gives clear API errors, model validators cover the admin and forms, and database constraints guarantee integrity for every code path (the Django shell and scripts skip validators).
- **One row per stock per day.** `price` and `date` live on `Stock`, so name and symbol repeat on every row. A cleaner design would split this into `Stock` and `PriceRecord`. I kept it simple for this version.
- **Foreign key with `CASCADE`.** Deleting a stock deletes its predictions.
- **Timestamps are stored in UTC.**
- **Secrets stay out of the code.** Database credentials are read from environment variables (`.env`, which is not committed).

## Prediction target

The thresholds (3%, 5%, 7%, 9%) follow the high-increase thresholds in the paper below. A prediction at threshold X% is the model's estimated probability that a stock's closing price on the **next trading day** is **at least X%** higher than its closing price on the reference day.


## Experiments and findings

All results are on the validation set (2020-07-01 to 2021-12-31, 8,738 rows). The test set (2022-01 to 2023-12) has not been used.

**Target.** A "big rise" is the next trading day's close being at least X% above today's. I used X = 9 (58 validation examples, rate 0.66%) and X = 5 (about 276 validation examples, rate 3.2%). Because big rises are rare, accuracy is meaningless, so I report average precision (AP) and the lift (AP divided by the base rate, i.e. how many times better than chance the ranking is). I also report how many real big rises fall among the 64 highest-ranked days.

**Inputs.** Price indicators (RSI, MACD, MACD signal, distance from 10/20/50-day moving averages, 20-day volatility) and news features built from FinBERT scores on headlines (daily sentiment, a has-news flag, an article count, a covered flag).

| Experiment (validation) | Result |
| --- | --- |
| Logistic regression, 9% target, plain / balanced class weights | AP 0.028 / 0.047 (lift 4.3 / 7.1) |
| Capped 5-day carry-forward of sentiment on no-news days | No measurable difference |
| Removing the `neutral` score | No loss (slightly higher AP) |
| Price-only inputs (no news features) | AP 0.027 / 0.046, within noise of the run with news |
| Logistic regression, 5% target, plain / balanced | AP 0.099 / 0.102 (lift 3.1 / 3.2) |
| Random forest, 5% target, min leaf 20 / 100 / 300 | AP 0.097 / 0.102 / 0.100 (lift 3.1 / 3.2 / 3.2) |

**What I found.**
- Class weighting helped most at the 9% target, where the event is rarest; at 5% it made no difference.
- Daily news sentiment added at most a very small effect that I could not separate from noise. The validation set has only 58 big rises at 9%, so differences of about 0.01 in AP are not reliable.
- A nonlinear model (random forest) did not beat logistic regression. Five different setups all land at roughly 3 times better than chance at the 5% target, so the model type does not look like the limiting factor. The limit is more likely the inputs or how hard the target is: large one-day moves are mostly driven by events that price indicators and headline sentiment do not capture.
- This is a research exercise, not a trading signal.

**Next steps.** Test other inputs (volume, market-wide moves, earnings dates, previous returns) and other target definitions; check an embargo gap between splits; use the test set only once at the end.


## Results

**Final test (run once; protocol written and committed beforehand in `ml/FINAL_PROTOCOL.md`).** Models trained on the training split only, scored on the untouched test split (2022-01 to 2023-12, 11,201 rows). The top-K slice is 82 days, the same share of days as the 64 used on validation.

| Model | Target | Test base rate | AP | Lift | Real events in top 82 |
| --- | --- | --- | --- | --- | --- |
| Logistic regression (class weights), 14 inputs | Move at 5% | 7.65% | 0.296 | 3.87 | 38 |
| Random forest (leaf 20), 14 inputs | Move at 5% | 7.65% | 0.263 | 3.44 | 33 |
| Logistic regression, 12 inputs (no earnings features) | Move at 5% | 7.65% | 0.242 | 3.17 | 28 |
| Logistic regression (class weights), 14 inputs | Rise at 5% | 3.93% | 0.157 | 4.01 | 16 |
| Random forest (leaf 20), 14 inputs | Rise at 5% | 3.93% | 0.151 | 3.84 | 19 |
| Logistic regression, 12 inputs | Rise at 5% | 3.93% | 0.133 | 3.39 | 18 |

The model ranks large-move days about 3.9 times better than chance (lift) on unseen data, with 38 of the 82 top-ranked days being real 5% moves. Lift is lower than on validation (4.4), as expected after choosing settings on validation. The earnings features also helped on the test set (move: AP 0.242 to 0.296), so that finding holds out of sample. AP is higher than on validation only because 2022 had more large moves (base rate 7.65% against 5.4%).

## Tests

```
python manage.py test
```

## Roadmap

- Collect historical prices and dated news
- Compute technical indicators (RSI, MACD, moving averages) and FinBERT sentiment scores
- Train and evaluate a classifier per threshold, using a time-based split and resampling for class imbalance
- Prediction endpoint and CSV batch upload
- Deployment

## Reference

Inspired by: *Predicting high increases in stock prices using text mining and data resampling techniques*, Applied Soft Computing, 2025.