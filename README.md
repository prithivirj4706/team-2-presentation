# 📈 Stock Market Direction Prediction using Logistic Regression

This project uses **Machine Learning (Logistic Regression)** to predict whether a stock's price will go **UP or DOWN** based on its current closing price.  
The dataset is fetched from a public GitHub source and processed using **Pandas, NumPy, Scikit-learn, and Matplotlib**.

---

## 🧠 Project Overview

The model learns a simple rule:
> If tomorrow’s closing price is higher than today’s → **Market Up (1)**  
> Else → **Market Down (0)**

We train a **Logistic Regression model** to classify stock price movement and visualize the **Sigmoid Curve (S-curve)** to understand prediction probabilities.

---

## 📂 Features

- Loads real stock market data from a public URL  
- Preprocesses data and creates a target variable  
- Splits data into training and testing sets  
- Trains a Logistic Regression model  
- Evaluates model accuracy and confusion matrix  
- Visualizes:
  - Stock Price vs Market Direction  
  - Sigmoid Curve (Probability vs Price)  
  - Actual vs Predicted S-Curve  
- Predicts market direction for custom stock prices  

---

## ⚙️ Tech Stack

- **Python**
- **Pandas** – Data handling
- **NumPy** – Numerical operations
- **Matplotlib** – Visualization
- **Scikit-learn** – Machine Learning

---

## 📊 Dataset

Source:  
```
https://raw.githubusercontent.com/mwitiderrick/stockprice/master/NSE-TATAGLOBAL.csv
```

**Feature Used:**  
- `Close` → Closing stock price

**Target Created:**  
- `1` → Price goes UP tomorrow  
- `0` → Price goes DOWN tomorrow  

---

## 🚀 How It Works

### Step 1: Load Data
The stock dataset is loaded directly from a public GitHub URL.

### Step 2: Preprocessing
A new column `Target` is created:
```python
Target = 1 if tomorrow_price > today_price else 0
```

### Step 3: Train-Test Split
- 80% Training Data  
- 20% Testing Data  

### Step 4: Model Training
A Logistic Regression model is trained to learn the relationship between price and direction.

### Step 5: Evaluation
- Accuracy Score  
- Confusion Matrix  
- Prediction comparison (Actual vs Predicted)  

### Step 6: Visualization
- Scatter plot of price vs direction  
- Sigmoid curve showing probability of market going UP  
- Actual vs Predicted S-curve  

---

## 🧪 Sample Output

Example prediction:
```
Will the market go up if the price is 150?
Prediction (0=No, 1=Yes): 1
Probability: 78.45%
```

---

## 🖥️ Installation & Run

### 1️⃣ Install Dependencies
```bash
pip install pandas numpy matplotlib scikit-learn
```

### 2️⃣ Run the Program
```bash
python stock_prediction.py
```

---

## 📈 Visual Outputs

- Stock Price vs Market Direction  
- Sigmoid Curve (Buying Probability)  
- Actual vs Predicted Trend Line  

---

## 🎯 Learning Outcomes

- Understand Logistic Regression  
- Learn real-world stock data preprocessing  
- Visualize ML model predictions  
- Perform classification and evaluation  
- Interpret probability-based predictions  

---

## 🏆 Author

**Prithiviraj**  
🎓 BE AIML Student | ML Developer | Game & Web Enthusiast  
📌 Rathinam Technical Campus  

---

## 📜 License

This project is open-source and free to use for educational purposes.

---

🔥 *If you like this project, don’t forget to star the repository!* ⭐
