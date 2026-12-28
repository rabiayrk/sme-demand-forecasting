import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

# The project has its own virtualenv, so its packages never clash with Airflow's.
PYTHON = os.environ.get("SME_PYTHON", "python")


def step(module: str, **kwargs) -> BashOperator:
    return BashOperator(
        task_id=module,
        bash_command=f"{PYTHON} -m sme_forecast.{module}",
        env={"SME_AS_OF": "{{ params.as_of or '' }}"},
        append_env=True,
        **kwargs,
    )


with DAG(
    dag_id="weekly_forecast",
    schedule="0 5 * * 1",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,  # runs write to the same files
    params={
        "as_of": Param(
            None,
            type=["null", "string"],
            format="date",
            description="Run as if it was this day, for example 2011-06-05",
        )
    },
):
    # only the download can fail for a reason that goes away by itself
    ingest = step("ingest", retries=3, retry_delay=timedelta(minutes=2))
    (
        ingest
        >> step("clean")
        >> step("features")
        >> step("evaluate")
        >> step("train")
        >> step("predict")
    )
