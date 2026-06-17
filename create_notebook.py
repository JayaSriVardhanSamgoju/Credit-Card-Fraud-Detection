import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

# Section A: Data Loading
cells.append(nbf.v4.new_markdown_cell("""\
# Credit Card Fraud Detection Project

## A. Data Loading

**What we are doing:** Loading the dataset using pandas.
**Why we are doing it:** To read the tabular data into a DataFrame so we can process and analyze it. The dataset contains 28 anonymized features (V1-V28), plus Time, Amount, and Class. The Class is 1 for fraud and 0 for non-fraud.
**What recruiters may ask:** "Why did you choose pandas for loading data?"
*Answer:* Pandas is the industry standard for tabular data manipulation in Python. It offers fast data reading and rich, intuitive functions to analyze and clean data.
"""))

cells.append(nbf.v4.new_code_cell("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('../data/creditcard.csv')
df.head()
"""))

# Section B: Data Understanding
cells.append(nbf.v4.new_markdown_cell("""\
## B. Data Understanding

**What we are doing:** Checking the dataset shape, data types, null values, and summary statistics, as well as the class distribution.
**Why we are doing it:** To understand the basic layout of our data and verify if there are any missing values. We also check the class distribution to see how imbalanced the dataset is.
**What recruiters may ask:** "What is class imbalance? Why is imbalance a challenge?"
*Answer:* Class imbalance occurs when one class (e.g., non-fraud) vastly outnumbers the other (fraud). It's a challenge because a model could just predict the majority class and get 99% accuracy, but it would fail to detect any actual fraud.
"""))

cells.append(nbf.v4.new_code_cell("""\
print("Dataset shape:", df.shape)
print("\\nColumn Names:", df.columns.tolist())
print("\\nMissing Values:\\n", df.isnull().sum().max())
print("\\nClass Distribution:\\n", df['Class'].value_counts())
df.describe()
"""))

# Section C: Data Cleaning
cells.append(nbf.v4.new_markdown_cell("""\
## C. Data Cleaning

**What we are doing:** Removing duplicate rows.
**Why we are doing it:** Duplicates can bias the model and inflate performance metrics during evaluation.
**What recruiters may ask:** "What preprocessing steps did you apply?"
*Answer:* We checked for null values (none found) and removed duplicate rows to ensure the model isn't trained on redundant data, which improves generalization.
"""))

cells.append(nbf.v4.new_code_cell("""\
print("Duplicates before:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicates after:", df.duplicated().sum())
print("New shape:", df.shape)
"""))

# Section D: Exploratory Data Analysis
cells.append(nbf.v4.new_markdown_cell("""\
## D. Exploratory Data Analysis (EDA)

**What we are doing:** Visualizing the data distribution, feature correlations, and the difference between fraud and non-fraud transactions.
**Why we are doing it:** To discover patterns. For instance, fraudulent transactions might have different amount distributions or occur at specific times.
**What recruiters may ask:** "What insights did you gain from EDA?"
*Answer:* We saw that fraud is extremely rare (highly imbalanced). The correlation heatmap showed that most V-features are entirely uncorrelated with each other (likely due to PCA), but some correlate with 'Class'. Boxplots revealed different distributions of transaction amounts for fraud vs. legitimate.
"""))

cells.append(nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(1, 2, figsize=(15, 5))

# 1. Fraud vs Non-Fraud transaction count
sns.countplot(x='Class', data=df, ax=ax[0], palette='Set2')
ax[0].set_title('Class Distribution (0: Legitimate, 1: Fraud)')

# 2. Transaction amount distribution (Log scale)
sns.histplot(df['Amount'], bins=50, ax=ax[1], kde=True, color='purple')
ax[1].set_yscale('log')
ax[1].set_title('Transaction Amount Distribution (Log Scale)')
plt.show()

# 3. Correlation Heatmap
plt.figure(figsize=(12, 10))
corr = df.corr()
sns.heatmap(corr, cmap='coolwarm_r', annot_kws={'size':20})
plt.title('Correlation Heatmap')
plt.show()

# 4. Boxplot for fraudulent vs legitimate transaction amount
plt.figure(figsize=(8, 6))
sns.boxplot(x='Class', y='Amount', data=df, palette='Set1')
plt.title('Boxplot: Transaction Amount by Class')
plt.ylim(-10, 500) # zooming in for better view
plt.show()

# 5. Time vs transaction frequency
plt.figure(figsize=(15, 5))
sns.histplot(df[df['Class'] == 0]['Time'], bins=50, color='blue', label='Legitimate', kde=True, stat='density')
sns.histplot(df[df['Class'] == 1]['Time'], bins=50, color='red', label='Fraud', kde=True, stat='density')
plt.title('Time vs Transaction Frequency')
plt.legend()
plt.show()
"""))

# Section E: Feature Engineering
cells.append(nbf.v4.new_markdown_cell("""\
## E. Feature Engineering

**What we are doing:** Separating features and the target variable, and applying SMOTE to handle the class imbalance.
**Why we are doing it:** To create a balanced training set so the model can learn patterns from both classes equally.
**What recruiters may ask:** "What is SMOTE and why did you use it?"
*Answer:* SMOTE stands for Synthetic Minority Oversampling Technique. It generates synthetic examples for the minority class (fraud) by interpolating between existing minority instances. We use it so the model doesn't become biased toward predicting only the majority class.
"""))

cells.append(nbf.v4.new_code_cell("""\
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

X = df.drop('Class', axis=1)
y = df['Class']

# Scaling Amount and Time
scaler = StandardScaler()
X[['Time', 'Amount']] = scaler.fit_transform(X[['Time', 'Amount']])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Before SMOTE, y_train class distribution:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\\nAfter SMOTE, y_train class distribution:")
print(y_train_smote.value_counts())
"""))

# Section F & G: Model Training & Evaluation Metrics
cells.append(nbf.v4.new_markdown_cell("""\
## F & G. Model Training and Evaluation Metrics

**What we are doing:** Training multiple models (Logistic Regression, Decision Tree, Random Forest, XGBoost) and evaluating them using Precision, Recall, F1 Score, and ROC-AUC.
**Why we are doing it:** Different algorithms capture different patterns. We compare them to find the best performer. We use metrics beyond Accuracy because Accuracy is misleading for imbalanced data.
**What recruiters may ask:** "Why not rely only on accuracy? Why does recall matter more?"
*Answer:* If 99.8% of transactions are legitimate, a model predicting "legitimate" every time has 99.8% accuracy but detects 0 frauds. In fraud detection, missing a fraud case (False Negative) is very costly, so Recall (the ability to find all actual frauds) is our most critical metric.
"""))

cells.append(nbf.v4.new_code_cell("""\
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=50, max_depth=5, random_state=42, use_label_encoder=False, eval_metric='logloss')
}

results = []

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train_smote, y_train_smote)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred)
    
    results.append([name, acc, prec, rec, f1, roc_auc])

results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC'])
display(results_df)
"""))

# Section H & I: Best Model Selection and Saving
cells.append(nbf.v4.new_markdown_cell("""\
## H & I. Best Model Selection and Saving

**What we are doing:** Selecting the best model (usually Random Forest or XGBoost) based on high Recall and F1 Score, and saving it to a file.
**Why we are doing it:** We want to deploy the most effective model in our app. We save it using `pickle` so we don't have to retrain it every time the app runs.
**What recruiters may ask:** "How did you decide the best model? Why use pickle?"
*Answer:* I chose the model that provided the best balance between Recall (catching frauds) and Precision (minimizing false alarms). Pickle is used to serialize the trained model object into a file format that can be easily loaded later during deployment.
"""))

cells.append(nbf.v4.new_code_cell("""\
import pickle
import os

# Assuming Random Forest is our chosen model
best_model = models["Random Forest"]

# We also need to save the scaler to scale user inputs exactly like training data
os.makedirs('../saved_model', exist_ok=True)
with open('../saved_model/model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
    
with open('../saved_model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Model and Scaler saved successfully.")
"""))

nb['cells'] = cells
nbf.write(nb, 'notebooks/fraud_detection.ipynb')
print("Notebook created successfully!")
