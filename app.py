import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import plotly.graph_objects as go

# --- Page Configuration ---
# Must be the first Streamlit command.
# Adds a page title, an icon, and sets a wide layout.
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide"
)

# --- Load Artifacts ---
@st.cache_resource
def load_artifacts():
    """Loads the saved model and scaler from disk."""
    try:
        model = joblib.load('predictive_maintenance_model.joblib')
        scaler = joblib.load('feature_scaler.joblib')
        return model, scaler
    except FileNotFoundError:
        st.error(
            "Error: Model or scaler file not found. "
            "Please ensure 'predictive_maintenance_model.joblib' and "
            "'feature_scaler.joblib' are in the same directory."
        )
        return None, None

model, scaler = load_artifacts()

# --- Feature Definitions ---
MODEL_FEATURE_NAMES = [
    'Air temperature K', 'Process temperature K', 'Rotational speed rpm',
    'Torque Nm', 'Tool wear min', 'Type_L', 'Type_M', 'Power Nm*rpm', 'Temp_diff K'
]

# --- UI Enhancement: Gauge Chart Function ---
def create_gauge_chart(probability):
    """Creates a Plotly gauge chart for the failure probability."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': "Failure Probability", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "rgba(0,0,0,0)"}, # Transparent bar
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'green'},
                {'range': [50, 75], 'color': 'orange'},
                {'range': [75, 100], 'color': 'red'}
            ],
        }
    ))
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    return fig

# --- Main App UI ---

# UI Enhancement: Banner Image
banner_image_url = "https://images.unsplash.com/photo-1555949963-ff9fe0c870eb?q=80&w=2070&auto=format&fit=crop"
st.image(banner_image_url, use_column_width=True)

st.title("Predictive Maintenance Dashboard")
st.markdown(
    "Monitor machine health in real-time. Enter sensor data to predict potential failures "
    "and receive actionable recommendations."
)
st.divider()

# --- Sidebar for Inputs ---
with st.sidebar:
    # UI Enhancement: Logo
    st.sidebar.image("https://www.onepointltd.com/wp-content/uploads/2020/03/inno2.png", width=100)
    st.header("Machine Sensor Inputs")
    
    air_temp = st.number_input("Air Temperature [K]", 290.0, 310.0, 300.1, 0.1)
    process_temp = st.number_input("Process Temperature [K]", 300.0, 320.0, 310.2, 0.1)
    rotational_speed = st.number_input("Rotational Speed [rpm]", 1000, 3000, 1500, 10)
    torque = st.number_input("Torque [Nm]", 0.0, 100.0, 45.5, 0.1)
    tool_wear = st.number_input("Tool Wear [min]", 0, 300, 108, 1)
    machine_type = st.selectbox("Machine Type", ['L', 'M', 'H'])

    predict_button = st.button("📊 Analyze and Predict", use_container_width=True)
    
    st.divider()
    st.info("This app uses a machine learning model to predict failures based on sensor readings.")

# --- Prediction Logic and Output Display ---
if predict_button:
    if model is None or scaler is None:
        st.warning("Cannot make a prediction because the model artifacts could not be loaded.")
        st.stop()

    input_data = {
        'Air temperature [K]': air_temp, 'Process temperature [K]': process_temp,
        'Rotational speed [rpm]': rotational_speed, 'Torque [Nm]': torque,
        'Tool wear [min]': tool_wear, 'Type': machine_type
    }
    input_df = pd.DataFrame([input_data])

    with st.spinner("Analyzing data..."):
        # Preprocessing pipeline
        input_df_processed = pd.get_dummies(input_df, columns=['Type'])
        input_df_processed['Power [Nm*rpm]'] = input_df_processed['Torque [Nm]'] * input_df_processed['Rotational speed [rpm]']
        input_df_processed['Temp_diff [K]'] = input_df_processed['Process temperature [K]'] - input_df_processed['Air temperature [K]']
        cleaned_columns = [re.sub(r'[\[\]<]', '', col) for col in input_df_processed.columns]
        input_df_processed.columns = cleaned_columns
        input_df_processed = input_df_processed.reindex(columns=MODEL_FEATURE_NAMES, fill_value=0)
        
        scaled_features_array = scaler.transform(input_df_processed)
        scaled_features_df = pd.DataFrame(scaled_features_array, columns=MODEL_FEATURE_NAMES)
        
        # Prediction
        prediction = model.predict(scaled_features_df)
        prediction_proba = model.predict_proba(scaled_features_df)
        prob_of_failure = prediction_proba[0][1]

    st.subheader("Prediction Result")
    
    # UI Enhancement: Using columns for a better layout
    col1, col2 = st.columns([0.6, 0.4])

    with col1:
        if prediction[0] == 1:
            st.error("**Status: FAILURE IMMINENT**", icon="🚨")
            st.warning(
                "**Recommendation:** High risk detected. Schedule immediate maintenance to prevent downtime and damage."
            )
        else:
            st.success("**Status: Normal Operation**", icon="✅")
            st.info(
                "**Recommendation:** The machine is operating within normal parameters. No immediate action is required."
            )

    with col2:
        # Display the gauge chart
        fig = create_gauge_chart(prob_of_failure)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Show Detailed Input Data"):
        st.write("This is the final data sent to the model after preprocessing:")
        st.dataframe(input_df_processed)