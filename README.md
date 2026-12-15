# Customer Churn Predictor

Live app: <paste your Streamlit link here>

Predicts which telecom customers are likely to leave, and suggests actions to keep them.

## Key findings
- Month-to-month customers churn at 42.7%, compared with 2.8% on two-year contracts
- Customers in their first 12 months churn at 47.4%, falling to 9.5% after 4 years
- Electronic check users churn at 45.3%, versus 15-19% for other payment methods
- Customers without tech support churn at 41.6%, versus 15.2% with it

## Model
Logistic Regression (class_weight="balanced", C = 1), catching 78% of customers who leave (recall on the held-out 20% test set, ROC AUC 0.84).

## Project files
- `app.py`: Streamlit app
- `telco_churn.csv`: Telco Customer Churn dataset (7,043 customers)
- `Churn_Project.ipynb`: full analysis notebook
- `requirements.txt`: Python packages

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Built with
Python, pandas, scikit-learn, Streamlit, Plotly. Data from Kaggle.
