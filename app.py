
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime
import pandas as pd
from src.predictions import (load_traffic_model, predict_traffic_volume)
from src.preprocessing import clean_duplicate_timestamps
import plotly
st.set_page_config(
    page_title="Road Traffic and Congestion Prediction",
    page_icon=":house:",
    layout="wide"
)


st.markdown("""
<style>

/* Main sidebar background */
[data-testid="stSidebar"] {
    background-color: #172B45;
}

/* Sidebar headings and text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #FFFFFF;
}

/* Sidebar selectbox and slider labels */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #263F5E;
    color: white;
    border-color: #496583;
}

/* Selected dropdown text */
[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: white;
}

/* Slider selected track */
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div {
    color: #42A5F5;
}

/* Slider number values */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    color: white;
}

</style>
""", unsafe_allow_html=True)


# SIDEBAR
with st.sidebar:    
    st.sidebar.title("ROAD TRAFFIC")
    st.sidebar.subheader("CONGESTION PREDICTION")

    st.sidebar.write(
        "Traffic patterns and prediction analysis "
        "Minneapolis–Saint Paul · 2012–2018"
    )

    st.sidebar.divider()
    months = {
        1: "January", 2: "February", 3: "March",
        4: "April", 5: "May", 6: "June",
        7: "July", 8: "August", 9: "September",
        10: "October", 11: "November", 12: "December"
    }

    weekdays = {
        1: "Monday", 2: "Tuesday", 3: "Wednesday",
        4: "Thursday", 5: "Friday", 6: "Saturday",
        7: "Sunday"
    }

    month = st.sidebar.slider(
        "Select Month",
        1, 12,
        help="Choose the month for traffic prediction."
    )

    week_day = st.sidebar.slider(
        "Select Day of Week",
        1, 7,
        help="Choose the day for traffic prediction."
    )

    hour = st.sidebar.selectbox(
        "Select Hour of Day",
        list(range(24)),
        format_func=lambda x: datetime.strptime(
            str(x), "%H"
        ).strftime("%I:%M %p")
    )

    # PREDICTION
    model = load_traffic_model()
    prediction = predict_traffic_volume(model, month, week_day, hour)

    month_name = months[month]
    day_name = weekdays[week_day]
    formatted_hour = datetime.strptime(str(hour), "%H").strftime("%I:%M %p")

# TRAFFIC CALCULATIONS
# Load your processed dataset here if it is not already loaded.
# df must contain the traffic_volume column.
df = pd.read_csv("data/df_model_eda.csv")
df_cleaned=clean_duplicate_timestamps(df)
max_traffic = df["traffic_volume"].max()

traffic_percentage = (prediction / max_traffic) * 100

q1 = df_cleaned["traffic_volume"].quantile(0.25)
q3 = df_cleaned["traffic_volume"].quantile(0.75)

if prediction < q1:
    traffic_level = "LOW"
    status_color = "#DDF4E5"
    status_text_color = "#187744"

elif prediction <= q3:
    traffic_level = "MEDIUM"
    status_color = "#FFF0D9"
    status_text_color = "#A66A00"

else:
    traffic_level = "HIGH"
    status_color = "#FADBD8"
    status_text_color = "#B42318"



# MAIN REPORT CONTAINER
with st.container(border=True):

    st.markdown("""
        <h2 style="color:black; margin-bottom:20px;">
            TRAFFIC PREDICTION RESULTS
        </h2>
    """, unsafe_allow_html=True)

    # INFORMATION CARDS
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
            <div style="background:#DCEBFA; padding:10px;margin:10px 0;
            border-radius:10px; color:#174A80;">
                <small>MONTH</small>
                <h3 style="margin:5px 0;">{month_name}</h3>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div style="background:#DDF4EC; padding:10px; margin:10px 0;
            border-radius:10px; color:#12634F;">
                <small>DAY</small>
                <h3 style="margin:5px 0;">{day_name}</h3>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div style="background:#FFF0D9; padding:10px;margin:10px 0;
            border-radius:10px; color:#92500C;">
                <small>HOUR</small>
                <h3 style="margin:5px 0;">{formatted_hour}</h3>
            </div>
        """, unsafe_allow_html=True)

    st.divider()

    # GAUGE AND TRAFFIC ANALYSIS
    gauge_col, info_col = st.columns([1.2, 0.8])

    with gauge_col:

        st.markdown("### Predicted Traffic Volume")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            number={
                "valueformat": ",.0f",
                "suffix": " vehicles"
            },
            gauge={
                "axis": {"range": [0, max_traffic]},
                "bar": {"color": "#2196F3"},
                "steps": [
                    {
                        "range": [0, max_traffic * 0.5],
                        "color": "#DDF4E5"
                    },
                    {
                        "range": [max_traffic * 0.5, max_traffic * 0.8],
                        "color": "#FFF0D9"
                    },
                    {
                        "range": [max_traffic * 0.8, max_traffic],
                        "color": "#FADBD8"
                    }
                ]
            }
        ))

        fig.update_layout(
            height=280,
            margin=dict(l=30, r=30, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with info_col:

        st.markdown("### Traffic Analysis")
        # TRAFFIC PERCENTAGE CARD
        st.markdown(f"""
            <div style="background:#EAE2FA; padding:12px;
            border-radius:10px; color:#59358C; margin-top:5px;">
                <small>TRAFFIC LEVEL</small>
                <h3 style="margin:1px 0;">{traffic_percentage:.1f}%</h3>
                <small>Of maximum recorded traffic</small>
            </div>
        """, unsafe_allow_html=True)

        # CONGESTION STATUS CARD
        st.markdown(f"""
            <div style="background:{status_color}; padding:12px;
            border-radius:10px; color:{status_text_color};
            margin-top:10px;">
                <small>TRAFFIC INTENSITY STATUS</small>
                <h4 style="margin:1px 0;">{traffic_level}</h4>
                <small>Based on traffic percentage</small>
            </div>
        """, unsafe_allow_html=True)
