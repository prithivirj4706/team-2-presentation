import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# --- 1. Load the data ---
# We use a public URL to keep it simple and independent of local files
url = "https://raw.githubusercontent.com/mwitiderrick/stockprice/master/NSE-TATAGLOBAL.csv"
df = pd.read_csv(url)

# --- 2. Preprocessing (Format like your Insurance Example) ---
# Feature: Current Closing Price
# Target: 1 if tomorrow's price is higher than today's, else 0
df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

# Preview the data
print(df.head())
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Basic statistics
print("\nStatistics:\n", df.describe())

# Initial Visualization: Price vs Direction
plt.scatter(df['Close'], df['Target'], color='blue', alpha=0.3)
plt.xlabel('Closing Price')
plt.ylabel('Market Direction (0 = Down, 1 = Up)')
plt.title('Stock Price vs Market Direction')
plt.grid(True)
# plt.show()

# --- 3. Feature and Target Selection ---
# X = Current Price (2D), y = Direction (1D)
# We drop the last row because it doesn't have a "tomorrow" to predict
X = df[['Close']][:-1] 
y = df['Target'][:-1]

# --- 4. Split into training and testing ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# --- 5. Create and train the model ---
model = LogisticRegression()
model.fit(X_train, y_train)
print("\nCoefficients:", model.coef_)
print("Intercept:", model.intercept_)

# --- 6. Predict on test data ---
y_pred = model.predict(X_test)

# Show predictions (Format: list style)
print("Predicted:", y_pred[:10].tolist())
print("Actual:   ", y_test[:10].tolist())

# --- 7. Evaluation ---
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)

# --- 8. Sigmoid Curve Visualization ---
# Testing the model across a full range of possible stock prices
# We use DataFrame columns to match our training data ('Close')
prices_list = np.linspace(X['Close'].min(), X['Close'].max(), 500).reshape(-1, 1)
prices_df = pd.DataFrame(prices_list, columns=['Close'])
probs = model.predict_proba(prices_df)[:, 1]


plt.plot(prices_list, probs, color='green')
plt.xlabel('Stock Price')
plt.ylabel('Probability of Buying/Price Going Up')
plt.title('Sigmoid Curve - Stock Market Logic')
plt.grid(True)
# plt.show()

# --- 9. Practical Prediction Test ---
# Predict if the market goes up if the current price is 150
# We use a DataFrame so we don't get a "feature names mismatch" warning
test_val = pd.DataFrame([[150]], columns=['Close'])
print("\nWill the market go up if the price is 150?")
print("Prediction (0=No, 1=Yes):", model.predict(test_val)[0])
print(f"Probability: {model.predict_proba(test_val)[0][1]:.2%}")

# --- 10. Actual vs Predicted S-Curve ---
# Sort test set for a smooth visual curve
X_test_sorted = X_test.sort_values(by='Close')
y_test_sorted = y_test.loc[X_test_sorted.index]
y_pred_sorted = model.predict_proba(X_test_sorted)[:, 1]

plt.figure(figsize=(10, 6))
plt.scatter(X_test_sorted['Close'], y_test_sorted, color='blue', label='Actual Direction')
plt.plot(X_test_sorted['Close'], y_pred_sorted, color='red', linewidth=2, label='Predicted Probability (Sigmoid)')
plt.xlabel('Stock Price')
plt.ylabel('Market Direction')
plt.title('Actual vs Predicted with Logistic Regression S-Curve')
plt.legend()
plt.grid(True)