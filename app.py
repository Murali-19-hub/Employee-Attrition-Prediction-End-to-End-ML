
import streamlit as st
import pandas as pd
import pickle
import csv

from pathlib import Path
from datetime import datetime


# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👥",
    layout="wide"
)


# --------------------------------------------------
# 2. File Paths
# --------------------------------------------------

MODEL_PATH = Path(__file__).parent / "employee_attrition_model.pkl"
LOG_PATH = Path(__file__).parent / "prediction_logs.csv"


# --------------------------------------------------
# 3. Load Saved ML Pipeline
# --------------------------------------------------

@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model_bundle = pickle.load(file)

    return model_bundle


try:
    model_bundle = load_model()

    pipeline = model_bundle["pipeline"]
    input_features = model_bundle["input_features"]

except FileNotFoundError:
    st.error(
        "Model file not found. Please place "
        "employee_attrition_model.pkl in the project folder."
    )
    st.stop()

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# --------------------------------------------------
# 4. Prediction Logging Function
# --------------------------------------------------

def log_prediction(prediction, left_probability, stayed_probability):

    log_exists = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        # Create column headers for a new log file
        if not log_exists:
            writer.writerow([
                "Timestamp",
                "Prediction",
                "Probability_Left",
                "Probability_Stayed"
            ])

        # Record prediction details
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            prediction,
            round(left_probability * 100, 2),
            round(stayed_probability * 100, 2)
        ])


# --------------------------------------------------
# 5. Application Title and Description
# --------------------------------------------------

st.title("👥 Employee Attrition Prediction System")

st.write(
    """
    This application predicts whether an employee is likely to
    **Leave** or **Stay** based on employee-related information.

    Enter the employee details below and click the Predict button.
    """
)

st.divider()


# --------------------------------------------------
# 6. Employee Input Form
# --------------------------------------------------

st.subheader("Employee Information")

with st.form("employee_form"):

    # Numerical Information
    st.markdown("### Numerical Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

        years_at_company = st.number_input(
            "Years at Company",
            min_value=0,
            max_value=60,
            value=5
        )

        monthly_income = st.number_input(
            "Monthly Income",
            min_value=0,
            value=50000
        )

    with col2:

        number_of_promotions = st.number_input(
            "Number of Promotions",
            min_value=0,
            max_value=50,
            value=1
        )

        distance_from_home = st.number_input(
            "Distance from Home",
            min_value=0,
            value=10
        )

        number_of_dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=20,
            value=1
        )

    with col3:

        company_tenure = st.number_input(
            "Company Tenure",
            min_value=0,
            max_value=60,
            value=5
        )

    st.divider()

    # Employee Satisfaction and Work Information
    st.markdown("### Employee Satisfaction and Work Information")

    col1, col2 = st.columns(2)

    with col1:

        work_life_balance = st.selectbox(
            "Work-Life Balance",
            ["Poor", "Fair", "Good", "Excellent"]
        )

        job_satisfaction = st.selectbox(
            "Job Satisfaction",
            ["Low", "Medium", "High", "Very High"]
        )

        performance_rating = st.selectbox(
            "Performance Rating",
            ["Low", "Below Average", "Average", "High"]
        )

        education_level = st.selectbox(
            "Education Level",
            [
                "High School",
                "Associate Degree",
                "Bachelor’s Degree",
                "Master’s Degree",
                "PhD"
            ]
        )

    with col2:

        job_level = st.selectbox(
            "Job Level",
            ["Entry", "Mid", "Senior"]
        )

        company_size = st.selectbox(
            "Company Size",
            ["Small", "Medium", "Large"]
        )

        company_reputation = st.selectbox(
            "Company Reputation",
            ["Poor", "Fair", "Good", "Excellent"]
        )

        employee_recognition = st.selectbox(
            "Employee Recognition",
            ["Low", "Medium", "High", "Very High"]
        )

    st.divider()

    # Employee Demographics and Work Environment
    st.markdown("### Employee Demographics and Work Environment")

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        job_role = st.selectbox(
            "Job Role",
            ["Education", "Media", "Healthcare", "Technology", "Finance"]
        )

        overtime = st.selectbox(
            "Overtime",
            ["No", "Yes"]
        )

        marital_status = st.selectbox(
            "Marital Status",
            ["Married", "Divorced", "Single"]
        )

    with col2:

        remote_work = st.selectbox(
            "Remote Work",
            ["No", "Yes"]
        )

        leadership_opportunities = st.selectbox(
            "Leadership Opportunities",
            ["No", "Yes"]
        )

        innovation_opportunities = st.selectbox(
            "Innovation Opportunities",
            ["No", "Yes"]
        )

    predict_button = st.form_submit_button(
        "Predict Employee Attrition",
        use_container_width=True
    )


# --------------------------------------------------
# 7. Prediction
# --------------------------------------------------

if predict_button:

    try:

        # Calculate Promotion Rate automatically
        promotion_rate = (
            number_of_promotions / years_at_company
            if years_at_company != 0
            else 0.0
        )

        # Prepare employee input data
        input_data = {

            "Age": age,
            "Years at Company": years_at_company,
            "Monthly Income": monthly_income,
            "Number of Promotions": number_of_promotions,
            "Distance from Home": distance_from_home,
            "Number of Dependents": number_of_dependents,
            "Company Tenure": company_tenure,

            "Work-Life Balance": work_life_balance,
            "Job Satisfaction": job_satisfaction,
            "Performance Rating": performance_rating,
            "Education Level": education_level,
            "Job Level": job_level,
            "Company Size": company_size,
            "Company Reputation": company_reputation,
            "Employee Recognition": employee_recognition,

            "Gender": gender,
            "Job Role": job_role,
            "Overtime": overtime,
            "Marital Status": marital_status,
            "Remote Work": remote_work,
            "Leadership Opportunities": leadership_opportunities,
            "Innovation Opportunities": innovation_opportunities,

            "Promotion Rate": promotion_rate
        }

        # Convert input into DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=input_features
        )

        # Generate prediction
        prediction = pipeline.predict(input_df)[0]

        # Generate prediction probabilities
        probabilities = pipeline.predict_proba(input_df)[0]

        classes = pipeline.classes_

        probability_dict = dict(
            zip(classes, probabilities)
        )

        left_probability = probability_dict.get("Left", 0)
        stayed_probability = probability_dict.get("Stayed", 0)


        # --------------------------------------------------
        # 8. Display Prediction Result
        # --------------------------------------------------

        st.divider()
        st.subheader("Prediction Result")

        if prediction == "Left":

            st.error(
                "⚠️ Prediction: Employee is likely to Leave"
            )

        else:

            st.success(
                "✅ Prediction: Employee is likely to Stay"
            )

        # Display probability metrics
        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Probability of Leaving",
                f"{left_probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Probability of Staying",
                f"{stayed_probability * 100:.2f}%"
            )

        st.caption(
            "Note: Predictions are model estimates, "
            "not guarantees of actual employee behavior."
        )


        # --------------------------------------------------
        # 9. Save Prediction to CSV Log
        # --------------------------------------------------

        try:

            log_prediction(
                prediction,
                left_probability,
                stayed_probability
            )

            st.success(
                "✅ Prediction saved to logs successfully!"
            )

        except Exception as log_error:

            st.warning(
                f"Prediction completed, but logging failed: {log_error}"
            )


    except Exception as e:

        st.error(f"Prediction failed: {e}")


# --------------------------------------------------
# 10. Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Employee Attrition Prediction System | Machine Learning Project"
)


# --------------------------------------------------
# 10. Prediction Monitoring Dashboard
# --------------------------------------------------

st.divider()
st.header("📊 Prediction Monitoring Dashboard")

if LOG_PATH.exists():

    logs_df = pd.read_csv(LOG_PATH)

    if not logs_df.empty:

        total_predictions = len(logs_df)

        left_count = (logs_df["Prediction"] == "Left").sum()
        stayed_count = (logs_df["Prediction"] == "Stayed").sum()

        left_percentage = (left_count / total_predictions) * 100
        stayed_percentage = (stayed_count / total_predictions) * 100

        # Display summary metrics
        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", total_predictions)
        col2.metric("Predicted Leave", int(left_count))
        col3.metric("Predicted Stay", int(stayed_count))

        # Display prediction percentages
        col1, col2 = st.columns(2)

        col1.metric("Leave Percentage", f"{left_percentage:.2f}%")
        col2.metric("Stay Percentage", f"{stayed_percentage:.2f}%")

        # Display prediction history
        st.subheader("Prediction History")

        st.dataframe(
            logs_df.sort_values("Timestamp", ascending=False),
            use_container_width=True
        )

    else:
        st.info("No predictions recorded yet.")

else:
    st.info("Prediction log file has not been created yet.")
