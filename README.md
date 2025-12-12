# 🏦 Bank Customer Churn Predictor

A machine learning application built with **Streamlit** and **TensorFlow** to predict whether a bank customer is likely to churn (leave the bank) based on their profile and activity.

## 🚀 Overview

This app uses a trained **Artificial Neural Network (ANN)** to analyze customer demographics and financial behaviors. It takes inputs such as credit score, geography, age, and balance, and outputs a probability score indicating the likelihood of the customer exiting.

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **Machine Learning:** TensorFlow (Keras), Scikit-Learn
* **Data Processing:** Pandas, NumPy, Joblib
* **Language:** Python 3.13

## 📂 Project Structure

```text
├── app.py              # Main Streamlit application
├── model.h5            # Trained Keras Neural Network model
├── scaler.pkl          # Saved StandardScaler for normalizing inputs
├── features.pkl        # List of feature column names for alignment
├── requirements.txt    # List of dependencies
└── README.md           # Project documentation

⚙️ Installation & Usage
1. Clone the Repository
Bash

git clone [https://github.com/YOUR_USERNAME/BankChurnGuard.git](https://github.com/YOUR_USERNAME/BankChurnGuard.git)
cd BankChurnGuard
2. Install Dependencies
Make sure you have Python installed (Python 3.13 recommended).

Bash

pip install -r requirements.txt
3. Run the App
Bash

streamlit run app.py
The app will open automatically in your browser at http://localhost:8501.

🧠 Model Details
Architecture: The model is a deep learning Neural Network (ANN) with multiple dense layers.

Input Features: * Credit Score

Geography (France, Spain, Germany)

Gender

Age, Tenure, Balance

Number of Products, Credit Card Status, Active Membership, Estimated Salary

Preprocessing: Categorical variables are One-Hot Encoded, and numerical variables are scaled using StandardScaler.
