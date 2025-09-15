import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# --- 1. Load the Dataset ---
# Reads the data from your CSV file
df = pd.read_csv('bank_dataset_1000.csv')

# --- 2. Prepare the Data ---
# For this example, we create a new target variable.
# We'll predict if a customer has a 'High_Credit_Score' (1) or not (0).
df['High_Credit_Score'] = (df['Credit_Score'] > 650).astype(int)

# Define the features (input variables) and the target (what we want to predict)
features = ['Customer_Age', 'Monthly_Income', 'Loan_Amount', 'Years_with_Bank', 'Savings']
target = 'High_Credit_Score'

X = df[features]
y = df[target]

# Split data into a training set and a testing set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. Scale the Features ---
# Scaling is important for logistic regression to work well.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Train the Logistic Regression Model ---
model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# (Optional) Check the model's accuracy on the test set
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# --- 5. Save the Model and Scaler using Pickle ---
# 'wb' means 'write binary', which is the mode for pickle files
with open(r'model.pkl', 'wb') as model_file:
    pickle.dump(model, model_file)

with open('scaler.pkl', 'wb') as scaler_file:
    pickle.dump(scaler, scaler_file)

print("\nModel and scaler have been saved to 'model.pkl' and 'scaler.pkl'")
