# imports
from pathlib import Path

import altair as alt
from altair.datasets import data
import pandas as pd

from configs.config import PLOTS_PATH, STATE_FIPS, TARGET_COLUMN

# using the states altair dataset for boundaries
STATES = alt.topo_feature(data.us_10m.url, feature="states")


# summarizing the prices by state
def summarize_prices_by_state(df: pd.DataFrame):
    summary = (
        df.dropna(subset=["state", TARGET_COLUMN])
        .groupby("state", as_index=False)
        .agg(
            average_price=(TARGET_COLUMN, "mean"),
            listing_count=(TARGET_COLUMN, "count"),
        )
    )
    summary["average_price"] = summary["average_price"].round(2)
    return summary

# creating the choropleth for the state data


def create_state_choropleth(summary: pd.DataFrame):
    map_data = summary.assign(id=summary["state"].map(STATE_FIPS))
    map_data = map_data.dropna(subset=["id"]).copy()
    map_data["id"] = map_data["id"].astype(int)

    return (
        alt.Chart(STATES)
        .transform_lookup(
            lookup="id",
            from_=alt.LookupData(
                data=map_data,
                key="id",
                fields=["state", "average_price", "listing_count"],
            ),
        )
        .mark_geoshape(stroke="white", strokeWidth=0.75)
        .encode(
            color=alt.Color(
                "average_price:Q",
                title="Average listing price (USD)",
                scale=alt.Scale(scheme="plasma", type="log"),
                legend=alt.Legend(format="$,.0f"),
            ),
            tooltip=[
                alt.Tooltip("state:N", title="State"),
                alt.Tooltip(
                    "average_price:Q", title="Average price", format="$,.0f"
                ),
                alt.Tooltip("listing_count:Q", title="Listings", format=","),
            ],
        )
        .project(type="albersUsa")
        .properties(
            title="Average Home Listing Price by State",
            width=700,
            height=450,
        )
        .configure_view(strokeWidth=0)
    )


# running the descriptive analysis
def run_descriptive_analysis(df: pd.DataFrame):
    summary = summarize_prices_by_state(df)
    chart = create_state_choropleth(summary)

    PLOTS_PATH.mkdir(parents=True, exist_ok=True)
    chart.save(PLOTS_PATH / "state_average_prices.png")
    summary.to_csv(PLOTS_PATH / "state_price_summary.csv", index=False)

    return summary
