from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression
import pandas as pd
import joblib
from src.preprocessing import PROJECT_ROOT
from src.preprocessing import (
    load_dataset,
    clean_duplicate_timestamps,
    prepare_traffic_data,
    split_traffic_data
)

def evaluate_baseline(y_train, y_test):

    # Calculate average traffic volume from training data
    baseline_prediction = y_train.mean()

    # Repeat the same prediction for every testing observation
    y_baseline = [baseline_prediction] * len(y_test)

    # Evaluate baseline predictions
    baseline_mae = mean_absolute_error(y_test, y_baseline)
    baseline_r2 = r2_score(y_test, y_baseline)

    print("\n========== BASELINE MODEL RESULTS ==========")
    print(f"Baseline prediction: {baseline_prediction:.2f} vehicles")
    print(f"MAE: {baseline_mae:.2f} vehicles")
    print(f"R²: {baseline_r2:.4f}")

    return baseline_prediction, baseline_mae, baseline_r2


def train_linear_regression(X_train, y_train):

    # 1. Create the Linear Regression model
    model = LinearRegression()

    # 2. Train the model
    model.fit(X_train, y_train)

    return model

def predict_traffic(model, X_test):

    # Generate traffic volume predictions
    y_pred = model.predict(X_test)

    return y_pred

def evaluate_model(y_test, y_pred):

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Display results
    print("\n========== LINEAR REGRESSION RESULTS ==========")
    print(f"MAE: {mae:.2f} vehicles")
    print(f"R²: {r2:.4f}")

    return mae, r2
def inspect_predictions(y_test, y_pred):

    # Create a comparison table
    results = pd.DataFrame({
        "Actual Traffic": y_test.values,
        "Predicted Traffic": y_pred
    })

    # Calculate absolute prediction error
    results["Absolute Error"] = (
        results["Actual Traffic"] - results["Predicted Traffic"]
    ).abs()

    # Display the first 10 predictions
    print("\n========== PREDICTION COMPARISON ==========")

    print(
        results.head(10).round(2).to_string(index=False)
    )

def save_model(model):

    # Define the model file location
    model_path = PROJECT_ROOT / "models" / "traffic_model.pkl"

    # Save the trained model
    joblib.dump(model, model_path)

    print(f"\nModel saved successfully: {model_path}")


if __name__ == "__main__":

    # 1. Load the dataset
    dataset = load_dataset()

    # 2. Clean duplicate timestamps
    cleaned_df = clean_duplicate_timestamps(dataset)

    # 3. Prepare input features and target
    X_traffic, y_traffic = prepare_traffic_data(cleaned_df)

    # 4. Split data chronologically
    X_train, X_test, y_train, y_test = split_traffic_data(
        X_traffic,
        y_traffic
    )

    # 5. Evaluate baseline
    evaluate_baseline(y_train, y_test)

    # 6. Train Linear Regression
    linear_model = train_linear_regression(
        X_train,
        y_train
    )

    # 7. Generate predictions
    y_pred = predict_traffic(
        linear_model,
        X_test
    )

    # 8. Evaluate Linear Regression
    evaluate_model(
        y_test,
        y_pred
    )
    # 9. Inspect actual and predicted traffic volumes
    inspect_predictions(y_test, y_pred)
    
    #10 Save the trained model
    save_model(linear_model)