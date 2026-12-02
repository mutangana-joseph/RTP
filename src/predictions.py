
import numpy as np
import pandas as pd
import joblib

from src.preprocessing import PROJECT_ROOT
MODEL_PATH = PROJECT_ROOT / "models" / "traffic_model.pkl"

def load_traffic_model():
    model = joblib.load(MODEL_PATH)
    return model

def predict_traffic_volume(model, month, day_of_week, hour):

    # 1. Transform month into sine and cosine
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    # 2. Transform hour into sine and cosine
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    # 3. Arrange the five features in training order
    input_data = pd.DataFrame([{
        "month_sin": month_sin,
        "month_cos": month_cos,
        "day_of_week": day_of_week,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos
    }])

    # 4. Generate traffic prediction
    prediction = model.predict(input_data)

    # 5. Return the predicted traffic volume
    return prediction[0]
