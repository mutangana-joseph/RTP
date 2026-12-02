# RTP – Road Traffic Prediction

**Historical Traffic Volume Prediction Using Machine Learning**

## 1. Project Overview

RTP (Road Traffic Prediction) is a Machine Learning project that explores historical traffic patterns and predicts hourly traffic volume at a monitored location along Interstate 94 in Minneapolis–Saint Paul, Minnesota, USA.

The project uses historical traffic and weather data collected between 2012 and 2018 to train a Machine Learning model capable of estimating traffic volume based on selected time conditions.

An interactive Streamlit application allows users to select a month, day of the week, and hour to obtain an estimated traffic volume and understand its relative intensity.

## 2. Dataset

This project uses the **Metro Interstate Traffic Volume Dataset**, obtained from the UCI Machine Learning Repository.

Dataset characteristics:

- Location: Interstate 94, Minneapolis–Saint Paul, Minnesota, USA.
- Historical period: 2012–2018.
- Original dataset: 48,204 hourly observations.
- Prediction target: `traffic_volume`.

The dataset contains historical traffic volume, date and time information, temperature, rainfall, snowfall, cloud coverage, and weather conditions.

## 3. Project Objectives

- Explore historical traffic patterns across different months, days of the week, and hours.
- Understand how weather conditions relate to traffic volume.
- Apply Machine Learning techniques to predict hourly traffic volume.
- Develop an interactive dashboard for exploring traffic predictions.
- Classify predicted traffic volume into relative intensity levels.

## 4. Main Application Features

- Select a month using a slider.
- Select a day of the week using a slider.
- Select an hour using a dropdown.
- Predict hourly traffic volume using a trained Machine Learning model.
- Display predicted traffic volume as a number of vehicles.
- Calculate traffic percentage relative to the historical maximum.
- Classify predicted traffic intensity as Low, Medium, or High.
- Visualize results using an interactive circular gauge and dashboard cards.

## 5. Traffic Intensity Classification

The application uses statistical quartiles calculated from the cleaned historical dataset.

| Traffic Volume | Classification |
|---|---|
| Below 1,248.5 (Q1) | Low |
| 1,248.5–4,952 (Q1–Q3) | Medium |
| Above 4,952 (Q3) | High |

These thresholds describe relative traffic volume intensity based on historical observations. They are not official traffic congestion measurements.

## 6. Traffic Percentage Calculation

The dashboard calculates predicted traffic volume as a percentage of the maximum historical traffic volume.

**Formula:**

Traffic Percentage = (Predicted Traffic Volume / Maximum Historical Traffic Volume) × 100

The maximum recorded traffic volume in the cleaned dataset is 7,280 vehicles.

This percentage indicates how close the predicted volume is to the highest recorded historical volume. It does not represent road capacity utilization.

## 7. Technology Stack

- **Python:** Main programming language.
- **Pandas:** Data processing and analysis.
- **Scikit-learn:** Machine Learning model development.
- **Streamlit:** Interactive web application.
- **Plotly:** Data visualization.

## 8. Project Limitations

The Machine Learning model is trained using historical traffic observations collected between 2012 and 2018.

Consequently, predictions represent estimates based on historical patterns and should not be interpreted as verified current traffic conditions.

The dataset does not contain vehicle speed, traffic density, or road capacity measurements. Therefore, the application predicts traffic volume and classifies relative traffic intensity rather than directly measuring actual road congestion.

## 9. Project Scope

The project focuses on hourly traffic volume prediction at one monitored location along Interstate 94 in Minneapolis–Saint Paul.

It demonstrates how historical traffic data, data analysis, and Machine Learning can be combined to understand traffic patterns and estimate traffic volume under different time conditions.

---

**RTP – Road Traffic Prediction**

*Historical Traffic Volume Prediction Using Machine Learning*