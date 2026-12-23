# NSW Housing Price Analysis

## Project Overview
This project analyses residential property sales data in New South Wales (NSW), Australia. The goal is to understand the key factors that influence house prices and to build a predictive model.

**Dataset:** Domain property sales data (11,160 properties)

## Key Questions
- What factors most strongly influence property prices in NSW?
- How does distance from the CBD affect price?
- Can we build a model to predict property prices with reasonable accuracy?

## Tools & Libraries
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Random Forest Regressor)

## Main Findings

- **Distance from CBD (`km_from_cbd`)** is the most important factor influencing property prices.
- Number of bedrooms, bathrooms, and property size also have significant impact.
- The Random Forest model achieved:
  - **R² Score:** 0.638 (explains ~64% of price variation)
  - **Mean Absolute Error:** ≈ $395,000

## Project Structure
- `NSW_housing_analysis.ipynb` → Full analysis notebook
- `data/domain_properties.csv` → Dataset (or link to source)

## Future Improvements
- Try more advanced models (XGBoost / LightGBM)
- Add more features (property age, school quality, etc.)
- Create an interactive Streamlit dashboard
- Improve model performance through feature engineering

## Author
Rifa Tamanna  
Master’s Student in Mathematical Sciences (Data Science)  
University of Wollongong
