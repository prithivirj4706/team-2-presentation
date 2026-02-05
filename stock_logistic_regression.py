import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# ---------------- SEABORN THEME & PAGE CONFIG ----------------
sns.set_theme(style="darkgrid")
st.set_page_config(
    page_title="Stock Trend AI - Team 2 Presentation",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2530;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.3);
    }
    .card {
        background: #161b22;
        padding: 2.5rem;
        border-radius: 1.5rem;
        border: 1px solid #30363d;
        margin-bottom: 2rem;
    }
    h1, h2, h3 {
        color: #4cc9f0 !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🛠️ Model Configuration")
test_size = st.sidebar.slider("Test Data Size (%)", 10, 40, 20) / 100
random_seed = st.sidebar.number_input("Random Seed", value=42)
st.sidebar.markdown("---")
st.sidebar.info("This project uses Logistic Regression to predict if a stock price will go UP or DOWN based on the current closing price.")

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align:center;'>📈 Stock Trend Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#9ca3af; font-size:1.2rem;'>Powered by Machine Learning (Logistic Regression)</p>", unsafe_allow_html=True)

# ---------------- DATA SOURCE ----------------
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/mwitiderrick/stockprice/master/NSE-TATAGLOBAL.csv"
    df = pd.read_csv(url)
    # Feature engineering: 1 if tomorrow's price > today's price
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    df.dropna(inplace=True)
    return df

df = load_data()

# ---------------- TABS ----------------
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🧠 Model Analysis", "🔮 Prediction"])

with tab1:
    st.subheader("Market Snapshot")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Data Points", len(df))
    with col2:
        st.metric("Mean Price", f"₹{df['Close'].mean():.2f}")
    with col3:
        up_days = df['Target'].sum()
        st.metric("Historical 'Up' Days", f"{(up_days/len(df))*100:.1f}%")
        
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=df, x=df.index, y='Close', color='#4cc9f0', ax=ax)
    ax.set_title("Historical Closing Prices (NSE-TATAGLOBAL)", color='white')
    ax.set_facecolor('#0e1117')
    fig.patch.set_facecolor('#0e1117')
    ax.tick_params(colors='white')
    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------- TRAINING ----------------
X = df[['Close']]
y = df['Target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed)

model = LogisticRegression()
model.fit(X_train, y_train)

# Save the model as requested
joblib.dump(model, "stock_model.pkl")

with tab2:
    st.subheader("Model Performance Evaluation")
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown(f"### Accuracy Score: **{accuracy*100:.2f}%**")
        st.markdown("#### Confusion Matrix")
        fig_cm, ax_cm = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_xlabel('Predicted')
        ax_cm.set_ylabel('Actual')
        st.pyplot(fig_cm)
        
    with col_b:
        st.markdown("#### Sigmoid Logic Curve")
        price_range = np.linspace(df['Close'].min(), df['Close'].max(), 500).reshape(-1, 1)
        price_range_df = pd.DataFrame(price_range, columns=['Close'])
        probs = model.predict_proba(price_range_df)[:, 1]
        
        fig_s, ax_s = plt.subplots()
        ax_s.plot(price_range, probs, color='#f72585', linewidth=3)
        ax_s.set_xlabel('Stock Price')
        ax_s.set_ylabel('Probability of Upward Trend')
        st.pyplot(fig_s)

with tab3:
    st.subheader("Live Market Prediction")
    st.write("Enter a stock price to see the model's prediction for the following day.")
    
    input_price = st.number_input("Stock Price (₹)", min_value=0.0, value=float(df['Close'].iloc[-1]))
    
    if st.button("Predict Trend"):
        test_df = pd.DataFrame([[input_price]], columns=['Close'])
        prediction = model.predict(test_df)[0]
        probability = model.predict_proba(test_df)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.success(f"### Prediction: **UP 📈**")
        else:
            st.error(f"### Prediction: **DOWN 📉**")
            
        st.info(f"The model is **{probability if prediction==1 else 1-probability:.2%}** confident in this prediction.")
        
        # Visualization of the point on the curve
        fig_p, ax_p = plt.subplots(figsize=(8, 4))
        ax_p.plot(price_range, probs, color='#4cc9f0', alpha=0.5)
        ax_p.scatter([input_price], [probability], color='#f72585', s=100, zorder=5)
        ax_p.annotate(f"Current Input: ₹{input_price}", (input_price, probability), xytext=(10, 10), textcoords='offset points', color='white')
        ax_p.set_xlabel('Price')
        ax_p.set_ylabel('Up-Trend Probability')
        st.pyplot(fig_p)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("<p style='text-align:center;'>Team 2 Presentation Project | © 2026</p>", unsafe_allow_html=True)