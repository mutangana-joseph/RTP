
# ==========================================
# URBAN TRAFFIC INTELLIGENCE
# DATA LOADING AND INSPECTION
# ==========================================

from pathlib import Path
import pandas as pd

# 1. Locate the project and dataset
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "df_model_eda.csv"


# 2. Load the dataset
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["date_time"]
    )

    return df


# 3. Inspect the dataset
def inspect_dataset(df):

    print("\n========== DATASET OVERVIEW ==========")

    print(f"Dataset shape: {df.shape}")

    print("\nFirst five records:")
    print(df.head())

    print("\nColumn information:")
    df.info()

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate timestamps:")
    print(df["date_time"].duplicated().sum())


def inspect_duplicate_records(df):
    print("\n========== DUPLICATE TIMESTAMP ANALYSIS ==========")

    # Find timestamps that appear more than once
    duplicate_rows = df[
        df["date_time"].duplicated(keep=False)
    ].sort_values("date_time")

    print(f"Rows belonging to duplicate groups: {len(duplicate_rows)}")

    # Display a few examples
    print("\nFirst 15 records with duplicate timestamps:")
    print(
        duplicate_rows[
            [
                "date_time",
                "traffic_volume",
                "weather_main",
                "temp_celsius",
                "rain_1h",
                "clouds_all"
            ]
        ].head(15).to_string(index=False)
    )

    # Check whether traffic volume differs within the same timestamp
    traffic_counts = (
        duplicate_rows.groupby("date_time")["traffic_volume"].nunique()
    )

    different_traffic = (traffic_counts > 1).sum()

    print("\n========== TRAFFIC VOLUME CHECK ==========")
    print(
        "Duplicate timestamp groups with different traffic volumes:",
        different_traffic
    )

    # Check how many weather descriptions exist per timestamp
    weather_counts = (
        duplicate_rows.groupby("date_time")["weather_main"].nunique()
    )

    different_weather = (weather_counts > 1).sum()

    print(
        "Duplicate timestamp groups with different weather descriptions:",
        different_weather
    )


def inspect_weather_duplicates(df):

    print("\n========== WEATHER CATEGORY ANALYSIS ==========")

    # Count weather categories for each timestamp
    weather_counts = (
        df.groupby(["date_time", "weather_main"])
        .size()
        .reset_index(name="count")
    )

    # Find timestamps with more than one weather category
    weather_counts_per_time = (
        weather_counts.groupby("date_time")["weather_main"]
        .nunique()
    )

    multiple_weather = weather_counts_per_time[
        weather_counts_per_time > 1
    ]

    print(
        "Timestamps with multiple weather categories:",
        len(multiple_weather)
    )

    # Show the most frequent weather categories overall
    print("\nWeather category frequencies:")
    print(df["weather_main"].value_counts())

    # Show examples of weather category counts
    print("\nFirst 20 repeated timestamp weather counts:")
    examples = weather_counts[
        weather_counts["date_time"].isin(
            multiple_weather.index
        )
    ]

    print(examples.head(20).to_string(index=False))

def clean_duplicate_timestamps(df):

    print("\n========== CLEANING DUPLICATE TIMESTAMPS ==========")

    original_rows = len(df)

    # Keep the first record for each timestamp
    cleaned_df = (
        df.sort_values("date_time", kind="stable")
        .drop_duplicates(subset="date_time", keep="first")
        .reset_index(drop=True)
    )

    removed_rows = original_rows - len(cleaned_df)

    print(f"Original records: {original_rows}")
    print(f"Removed repeated records: {removed_rows}")
    print(f"Remaining records: {len(cleaned_df)}")
    print(
        "Remaining duplicate timestamps:",
        cleaned_df["date_time"].duplicated().sum()
    )

    return cleaned_df


def inspect_missing_records(df):

    print("\n========== MISSING VALUE INVESTIGATION ==========")

    columns_with_missing = df.columns[df.isnull().any()]

    for column in columns_with_missing:

        print(f"\n--- {column} ---")

        missing_rows = df[df[column].isnull()]

        print(missing_rows.to_string(index=False))

    print("\nTotal missing values:", df.isnull().sum().sum())


def verify_missing_value_decisions(df):

    print("\n========== MISSING VALUE SUMMARY ==========")

    print("Total records:", len(df))

    print("\nMissing values by column:")
    print(df.isnull().sum())

    print("\nTemperature placeholder check:")
    print("Records where temp equals zero:", (df["temp"] == 0).sum())

    print("\nRainfall missing records:")
    print(
        df.loc[
            df["rain_1h"].isnull(),
            ["date_time", "weather_main", "rain_1h", "rain_category"]
        ].to_string(index=False)
    )

    print("\nTemperature missing records:")
    print(
        df.loc[
            df["temp_celsius"].isnull(),
            ["date_time", "temp", "temp_celsius", "temp_category"]
        ].to_string(index=False)
    )


def prepare_traffic_data(df):
    """
    Prepare input features (X) and target (y)
    for the traffic volume prediction model.
    """

    feature_columns = [
        "month_sin",
        "month_cos",
        "day_of_week",
        "hour_sin",
        "hour_cos"
    ]

    target_column = "traffic_volume"

    # Select the input features
    X = df[feature_columns].copy()

    # Select the target variable
    y = df[target_column].copy()

    return X, y


def split_traffic_data(X, y):
    """
    Split traffic data chronologically into
    training (80%) and testing (20%) sets.
    """

    split_index = int(len(X) * 0.80)

    # Training data: first 80%
    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]

    # Testing data: remaining 20%
    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    dataset = load_dataset()

    # inspect_dataset(dataset)

    # inspect_duplicate_records(dataset)
    # inspect_weather_duplicates(dataset)
    cleaned_df = clean_duplicate_timestamps(dataset)
    #inspect_missing_records(cleaned_df)
    #verify_missing_value_decisions(cleaned_df)

    X_traffic, y_traffic = prepare_traffic_data(cleaned_df)

    X_train, X_test, y_train, y_test = split_traffic_data(
    X_traffic,
    y_traffic)

    print("\n========== TRAFFIC DATA SPLIT ==========")

    print("Training input shape:", X_train.shape)
    print("Testing input shape:", X_test.shape)

    print("Training target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("\nTraining period:")
    print(cleaned_df.iloc[0]["date_time"], "to",
        cleaned_df.iloc[len(X_train) - 1]["date_time"])

    print("\nTesting period:")
    print(cleaned_df.iloc[len(X_train)]["date_time"], "to",
        cleaned_df.iloc[-1]["date_time"])




    
   
    
