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