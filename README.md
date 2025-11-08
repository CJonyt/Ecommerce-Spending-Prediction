
# E-Commerce Customer Spending Prediction

This project develops a **multiple linear regression model** to predict the yearly spending of e-commerce customers based on their activity data.

---

## 📊 Overview
The dataset contains detailed information about customers, such as:
- **Average Session Length**
- **Time on App**
- **Time on Website**
- **Length of Membership**
- **Yearly Amount Spent**

The goal is to understand which customer behaviors influence yearly spending and to build a predictive model based on these factors.

---

## 🧠 Project Steps
1. **Data Analysis**
   - Loaded the dataset with pandas and inspected the data structure.
   - Displayed key statistics and checked for missing values.

2. **Visualization**
   - Generated a correlation heatmap for numerical features.
   - Compared predicted vs actual values with a scatter plot.

3. **Model Training**
   - Applied **Multiple Linear Regression** using scikit-learn.
   - Used features:  
     `Avg Session Length`, `Time on App`, `Time on Website`, `Length of Membership`
   - Target variable: `Yearly Amount Spent`.

4. **Model Evaluation**
   - Evaluated model using **Mean Squared Error (MSE)** and **R² score**.
   - Interpreted coefficients to identify the most influential factors.

---

## 🧩 Technologies Used
- Python 3  
- pandas, numpy  
- matplotlib, seaborn  
- scikit-learn

---

## 🚀 Run the Project
1. Clone the repository:
   ```bash
   git clone https://github.com/CJonyt/Ecommerce-Spending-Prediction.git
