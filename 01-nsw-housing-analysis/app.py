import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Page configuration
st.set_page_config(
    page_title="NSW House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load model and features
model = joblib.load("house_price_model.pkl")
features = joblib.load("model_features.pkl")

# Title and description
st.title("🏠 NSW House Price Prediction App")
st.markdown("""
This app predicts residential property prices in New South Wales using a **Random Forest** machine learning model.  
The model was trained on real property sales data and considers key factors such as location, size, and property features.
""")

st.markdown("---")

# Create two columns
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Enter Property Details")

    num_bed = st.slider("Number of Bedrooms", 1, 8, 3)
    num_bath = st.slider("Number of Bathrooms", 1, 6, 2)
    num_parking = st.slider("Parking Spaces", 0, 5, 1)
    property_size = st.number_input("Property Size (m²)", min_value=50, max_value=3000, value=500, step=10)
    suburb_population = st.number_input("Suburb Population", min_value=500, max_value=50000, value=8000, step=100)
    suburb_median_income = st.number_input("Suburb Median Income ($)", min_value=20000, max_value=150000, value=45000, step=1000)
    km_from_cbd = st.slider("Distance from CBD (km)", 0.0, 120.0, 25.0, step=0.5)

    predict_button = st.button("Predict Price", use_container_width=True)

with col2:
    st.subheader("Prediction Result")

    if predict_button:
        input_data = pd.DataFrame({
            'num_bath': [num_bath],
            'num_bed': [num_bed],
            'num_parking': [num_parking],
            'property_size': [property_size],
            'suburb_population': [suburb_population],
            'suburb_median_income': [suburb_median_income],
            'km_from_cbd': [km_from_cbd]
        })

        prediction = model.predict(input_data)[0]

        st.success(f"### Estimated Price: ${prediction:,.0f}")
        
        st.info("This is an estimated market price based on the trained model.")

        st.markdown("#### Input Summary")
        st.dataframe(input_data, use_container_width=True)

    else:
        st.write("👆 Fill in the property details and click **Predict Price** to see the estimated value.")

# Extra information
st.markdown("---")
st.markdown("### About this Model")
st.markdown("""
- **Algorithm**: Random Forest Regressor  
- **R² Score**: 0.638  
- **Key Insight**: Distance from the CBD is the most important factor influencing price.  
- **Built by**: Rifa Tamanna | Master’s Student in Mathematical Sciences (Data Science) – University of Wollongong
""")
