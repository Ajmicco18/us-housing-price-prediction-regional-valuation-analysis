from configs.config import PLOTS_PATH
from src.data_preprocessing import clean_data, load_data
from src.descriptive.descriptive import run_descriptive_analysis


def main():
    raw_data = load_data()
    clean_df = clean_data(raw_data)
    summary, _ = run_descriptive_analysis(clean_df)

    lowest = summary.loc[summary["average_price"].idxmin()]
    highest = summary.loc[summary["average_price"].idxmax()]
    print(f"Loaded {len(raw_data):,} listings; {len(clean_df):,} remain after cleaning.")
    print(
        f"Average listing prices range from {lowest['state']} "
        f"(${lowest['average_price']:,.0f}) to {highest['state']} "
        f"(${highest['average_price']:,.0f})."
    )
    print(f"State price summary saved to: {PLOTS_PATH / 'state_price_summary.csv'}")
    print(f"Choropleth saved to: {PLOTS_PATH / 'state_average_prices.png'}")


if __name__ == "__main__":
    main()
