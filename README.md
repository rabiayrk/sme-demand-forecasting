# sme-demand-forecasting

[![CI](https://github.com/rabiayrk/sme-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/rabiayrk/sme-demand-forecasting/actions/workflows/ci.yml)

A small shop has to decide every week how much to order. This project takes its raw invoices and answers two questions for each product, for the next four weeks: how many units will probably sell, and how many are needed to be safe in 9 weeks out of 10.

It uses [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), two years of real invoices from a UK online shop that sells gifts. The data has no physical stores, so I use the customer's country in that role. A series is one product in one country.

## How it works

```mermaid
flowchart LR
    uci[(UCI)] --> ingest

    subgraph dag [Airflow, every Monday]
        ingest --> clean --> features --> evaluate --> train --> predict
    end

    clean --> weekly[(weekly sales)]
    train --> model[(model)]
    predict --> csv[(forecasts.csv)]
    weekly --> api[FastAPI]
    model --> api
    api --> user([GET /forecast])
```

Each step is a plain Python module that reads one file and writes the next one. Airflow only decides when they run, so everything also works without it.

## Run it

With Docker:

```bash
docker compose up --build
```

The first run starts by itself and takes a few minutes. You can follow it in Airflow at http://localhost:8080, and the API is ready on port 8000 when it finishes.

To go back in time, trigger `weekly_forecast` with a date in the `as_of` field. With `2011-06-05` the pipeline ignores everything after that day.

Without Docker you need [uv](https://docs.astral.sh/uv/):

```bash
make setup
make pipeline
make api
```

On a Mac, LightGBM also needs `brew install libomp`.

Then ask for a forecast:

```bash
curl "localhost:8000/forecast?country=United%20Kingdom&stock_code=85123A&weeks=2"
```

```json
{
  "country": "United Kingdom",
  "stock_code": "85123A",
  "last_known_week": "2011-11-28",
  "forecast": [
    {"week": "2011-12-05", "units": 700.8, "units_p90": 1566.6},
    {"week": "2011-12-12", "units": 493.2, "units_p90": 1178.8}
  ]
}
```

`make test` runs the linter and the tests.

## Results

Average of six test periods from mid June to early December 2011, four weeks each. The model never sees the weeks it is tested on.

| Model | WAPE | MAPE | Bias |
|---|---:|---:|---:|
| Same week last year | 0.997 | 289% | +18% |
| 12-week moving average | 0.736 | 187% | -7% |
| LightGBM, median | **0.644** | **114%** | -34% |
| **LightGBM, mean (used)** | 0.706 | 206% | **-2%** |

WAPE is the total error divided by total sales. Bias shows if the forecast is too high or too low overall. The P90 was high enough in 89% of the weeks.

The gain over a moving average is real but small, about 4%, and in two of the six periods the moving average was better. I picked the model by looking only at the first four periods. On the last two it scored 0.659 against 0.683, so the gain holds. Most products sell only a few units a week and one wholesale order can change everything, so I would not expect a much lower error from this data alone.

## Why I did it this way

**The model with the best score is not the one I use.** The median model wins on both WAPE and MAPE, but it forecasts 34% less than what was sold. Sales are skewed: many quiet weeks and a few very big ones. The median ignores the big ones, and the error metrics like that. A shop that orders with those numbers runs out of stock, so I took the model that gets the total right.

**MAPE is in the table, but I don't decide with it.** It is not defined for weeks without sales, which are 23% of the rows, and being wrong by 2 units on a product that sells 1 counts as 200%.

**Cancelled orders are removed completely.** Someone ordered 80,995 paper craft birds and cancelled 12 minutes later. If you only delete the cancellation line, the order stays and looks like demand. Partial returns are different: the customer wanted the product that week, so the sale stays.

**The two sheets of the source file overlap.** Both contain 1-9 December 2010. Joining them directly counts 22,523 lines twice, in the busiest season.

**LightGBM and not Prophet or ARIMA.** Those fit one model per series. Here there are about 2,500 series, many of them short and full of zeros. One model for all of them can learn from similar products, and there is only one model to look after. Prophet would be my choice for a few long series with clear seasonality. XGBoost would probably do just as well. LightGBM is fast on this many rows and has the Tweedie and quantile objectives built in.

**One model for all four weeks.** The horizon is a feature, so week 4 is predicted directly from what we know today. The other option is to feed the week 1 forecast back in to get week 2, but then the errors add up.

**Features are built from the past only.** Each row describes a product at the end of one week, and a test checks that changing future sales does not change it. The API uses the same function, so training and serving cannot drift apart.

**A bad model is not released.** If LightGBM loses to the moving average, the `train` step fails and the API keeps the previous model.

**Airflow and not cron.** For six steps on one machine cron could do it. I wanted to see which step failed, retry only the download, and rerun a past week from the UI.

## Limits

- Sales are not the same as demand. If a product was out of stock, the data shows zero.
- Only products that sold in at least 6 of the last 12 weeks get a forecast. They make up 85% of the units sold in that period.
- 91% of the forecast series are in the United Kingdom, so the country dimension is thin.
- With two years of data the model has seen each season only once or twice.
- The dataset ends in December 2011, so without `as_of` the weekly run gives the same result every time.
- P90 values are per week. Adding four of them gives too much stock for the month.
- `airflow standalone` is made for a local machine, not for production.

## Data

Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D, licensed under CC BY 4.0. It is downloaded by the pipeline and not stored here. The code is under the MIT license.
