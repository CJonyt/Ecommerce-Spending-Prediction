import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

# Load dataset
df = pd.read_csv("Ecommerce_Customers.csv")

#Data Exploration
print(df.head())
print(df.info())
print(df.describe())

# Check correlations visually
plt.figure(figsize=(8,6))
sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap (Numeric Features Only)")
plt.show()

#Select Features and Target 
X = df[['Avg Session Length', 'Time on App', 'Time on Website', 'Length of Membership']]
y = df['Yearly Amount Spent']

#Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Make Predictions 
y_pred = model.predict(X_test)

# Evaluate Model 
print("Intercept (b0):", model.intercept_)
print("Coefficients (b1..bn):")
for feature, coef in zip(X.columns, model.coef_):
    print(f"   {feature}: {coef}")

print("\nMean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Visualize Actual vs Predicted 
plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.xlabel("Actual Yearly Amount Spent")
plt.ylabel("Predicted Yearly Amount Spent")
plt.title("Actual vs Predicted Yearly Spending")
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')  # line y=x for reference
plt.show()
