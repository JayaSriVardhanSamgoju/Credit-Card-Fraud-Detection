<h1 align="center">💳 Credit Card Fraud Detection System</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/Machine%20Learning-Data%20Science-brightgreen?style=for-the-badge" alt="Machine Learning">
</p>

<p align="center">
  <i>An end-to-end Machine Learning project to accurately detect and prevent fraudulent credit card transactions.</i>
</p>

<hr>

## 💼 Internship Details

- **Author:** Jaya Sri Vardhan Samgoju
- **Intern ID:** CITS3800
- **Email:** [srivardhansamgoju@gmail.com](mailto:srivardhansamgoju@gmail.com)

---

## 📌 Project Overview

Fraudulent transactions are a major issue in the financial industry, leading to significant monetary loss and loss of customer trust. Traditional rule-based systems are often too rigid and slow to adapt to complex fraud patterns. 

This project aims to solve this issue by building an intelligent **Machine Learning Model** capable of automatically identifying fraudulent transactions from a highly imbalanced dataset. The system incorporates robust data preprocessing, balancing techniques (SMOTE), and an interactive web application for live predictions.

---

## ✨ Key Features

- **Automated Data Processing**: Effortlessly cleans raw data and handles missing values or duplicates.
- **Advanced Imbalance Handling**: Utilizes **SMOTE (Synthetic Minority Oversampling Technique)** to balance legitimate and fraudulent class distributions.
- **Deep Exploratory Data Analysis (EDA)**: Visualizes transaction distributions, feature correlations, and class imbalances.
- **Algorithm Comparison**: Evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost models side-by-side.
- **Interactive UI**: A sleek, user-friendly **Streamlit Web Application** for testing new transaction records.

---

## 🛠️ Technologies & Libraries

- **Programming Language**: Python 3
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn
- **Class Imbalance**: Imbalanced-Learn (SMOTE)
- **Deployment & UI**: Streamlit
- **Serialization**: Pickle

---

## 🧠 Methodology & Workflow

1. **Data Ingestion**: Loaded the Kaggle `creditcard.csv` dataset, which contains PCA-transformed features, Time, and Amount.
2. **Exploratory Data Analysis (EDA)**: Analyzed the extreme class imbalance (vast majority of transactions are legitimate).
3. **Data Cleaning & Feature Engineering**: 
   - Removed duplicates to prevent bias.
   - Standardized `Time` and `Amount` features to align with PCA features.
4. **Resampling Strategy**: Applied **SMOTE** exclusively to the training set to prevent data leakage and ensure the model learns complex fraud patterns without bias.
5. **Model Training**: Trained multiple classifiers, prioritizing **Recall** as the primary evaluation metric (minimizing false negatives is critical for fraud detection).
6. **Model Selection**: **Random Forest Classifier** was finalized due to its excellent balance of high Recall and precision.

---

## 📊 Evaluation Metrics

Due to the extreme class imbalance, standard accuracy is highly misleading. Therefore, the models were evaluated based on:

- **Recall**: The most critical metric. Missing a fraudulent transaction (False Negative) is financially disastrous.
- **Precision**: Ensures we do not overwhelm the system with False Positives.
- **F1 Score**: The harmonic mean of Precision and Recall.
- **ROC-AUC**: The ability of the model to distinguish between fraud and legitimate classes.

> *The Random Forest Classifier was selected as the final production model to absolutely maximize the detection of fraudulent activities while maintaining reasonable precision.*

---

## 🚀 How to Run the Project Locally

Follow these steps to set up the project on your local machine:

### 1. Clone the Repository & Install Dependencies
```bash
git clone <your-github-repo-url>
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
```

### 2. Fetch the Dataset
Place the `creditcard.csv` file from Kaggle inside the `data/` folder.

### 3. Train the Machine Learning Model
Execute the core pipeline to train the model and save the required `.pkl` files (ensure data is present):
```bash
python fraud_detection_model.py
```

### 4. Start the Application
Launch the interactive Streamlit server:
```bash
streamlit run app.py
```
*The app will automatically open in your default web browser.*

---

## 📂 Repository Structure

```text
Credit-Card-Fraud-Detection/
│
├── data/                      # Contains the raw creditcard.csv dataset
├── notebooks/                 # Jupyter notebook with detailed EDA (fraud_detection.ipynb)
├── saved_model/               # Pickled best model and scaler
├── app.py                     # Streamlit Web Application
├── fraud_detection_model.py   # Core ML training and preprocessing script
├── create_notebook.py         # Script to generate Jupyter Notebooks
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
└── .gitignore                 # Git ignored files
```

---

## 🔮 Future Improvements

While this system performs exceptionally well, future iterations could include:
- **Deep Learning Architectures**: Implementing Autoencoders or Neural Networks for sophisticated anomaly detection.
- **Real-Time Streaming Integration**: Connecting the classification engine to Apache Kafka for live, high-throughput fraud detection.
- **API Deployment**: Wrapping the model using FastAPI or Flask for cross-platform integration with banking platforms.

---

<p align="center">
  <i>Developed with ❤️ by Jaya Sri Vardhan Samgoju</i>
</p>
