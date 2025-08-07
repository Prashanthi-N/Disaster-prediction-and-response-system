# import streamlit as st
# import pandas as pd
# import joblib
# import sqlite3
# import requests
# from chat import DisasterChatBot
#
# # Load model and label encoder
# model = joblib.load("disaster_classifier_top5_gb_model.pkl")
# label_encoder = joblib.load("label_encoder_top5.pkl")
#
# # Load dataset to populate dropdowns
# df_main = pd.read_csv("DisasterDeclarationsSummaries.csv", low_memory=False)
# df_main['declarationDate'] = pd.to_datetime(df_main['declarationDate'], errors='coerce')
# df_main['month'] = df_main['declarationDate'].dt.month
# def get_season(month):
#     if month in [12, 1, 2]: return 'Winter'
#     elif month in [3, 4, 5]: return 'Spring'
#     elif month in [6, 7, 8]: return 'Summer'
#     elif month in [9, 10, 11]: return 'Fall'
#     return 'Unknown'
# df_main['season'] = df_main['month'].apply(get_season)
#
# # Top 5 incident types
# top_5_types = df_main['incidentType'].value_counts().head(5).index.tolist()
#
# # SQLite setup
# conn = sqlite3.connect('users.db')
# c = conn.cursor()
# c.execute('''CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, password TEXT, email TEXT, age INTEGER, place TEXT)''')
# conn.commit()
#
# # Session state for login
# if 'logged_in' not in st.session_state:
#     st.session_state.logged_in = False
#     st.session_state.username = None
#
# # --- Registration Page ---
# def registration_page():
#     st.title("Register")
#     with st.form("register_form"):
#         name = st.text_input("Username")
#         password = st.text_input("Password", type="password")
#         email = st.text_input("Email")
#         age = st.number_input("Age", min_value=0, max_value=120)
#         place = st.text_input("Place")
#         submit = st.form_submit_button("Register")
#         if submit and name and password:
#             try:
#                 c.execute("INSERT INTO users (name, password, email, age, place) VALUES (?, ?, ?, ?, ?)", (name, password, email, age, place))
#                 conn.commit()
#                 st.success("✅ Registration successful. You can now log in.")
#             except sqlite3.IntegrityError:
#                 st.error("❌ Username already exists. Please choose another.")
#
# import random
# import json
# import torch
# import streamlit as st
#
# from model import NeuralNet
# from nltk_utils import bag_of_words, tokenize
#
#
# class DisasterChatBot:
#     def __init__(self, model_path="Diaster.pth", intents_path="intents.json"):
#         self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#         self.bot_name = "Response ChatBot"
#
#         with open(intents_path, 'r', errors="ignore") as json_data:
#             self.intents = json.load(json_data)
#
#         data = torch.load(model_path)
#
#         self.input_size = data["input_size"]
#         self.hidden_size = data["hidden_size"]
#         self.output_size = data["output_size"]
#         self.all_words = data['all_words']
#         self.tags = data['tags']
#         model_state = data["model_state"]
#
#         self.model = NeuralNet(self.input_size, self.hidden_size, self.output_size).to(self.device)
#         self.model.load_state_dict(model_state)
#         self.model.eval()
#
#     def get_response(self, msg):
#         sentence = tokenize(msg)
#         X = bag_of_words(sentence, self.all_words)
#         X = X.reshape(1, X.shape[0])
#         X = torch.from_numpy(X).to(self.device)
#
#         output = self.model(X)
#         _, predicted = torch.max(output, dim=1)
#
#         tag = self.tags[predicted.item()]
#         probs = torch.softmax(output, dim=1)
#         prob = probs[0][predicted.item()]
#
#         if prob.item() > 0.75:
#             for intent in self.intents['intents']:
#                 if tag == intent["tag"]:
#                     return random.choice(intent['responses'])
#         return "I do not understand..."
#
#
# # ========== Streamlit App ==========
# def main():
#     st.set_page_config(page_title="Disaster ChatBot", page_icon="🌪️", layout="centered")
#     st.title("🌪️ AI-Based Disaster Response ChatBot")
#     st.markdown("Ask about disaster response strategies, emergency protocols, and more.")
#
#     # Initialize chatbot and message history
#     if "chatbot" not in st.session_state:
#         st.session_state.chatbot = DisasterChatBot()
#     if "messages" not in st.session_state:
#         st.session_state.messages = []
#
#     # Show chat history
#     for chat in st.session_state.messages:
#         with st.chat_message(chat["role"]):
#             st.markdown(chat["content"])
#
#     # User input with Streamlit's chat input UI
#     user_input = st.chat_input("Type your message here...")
#
#     if user_input:
#         # Append user message to history
#         st.session_state.messages.append({"role": "user", "content": user_input})
#         with st.chat_message("user"):
#             st.markdown(user_input)
#
#         # Generate and show chatbot response
#         response = st.session_state.chatbot.get_response(user_input)
#         st.session_state.messages.append({"role": "assistant", "content": response})
#         with st.chat_message("assistant"):
#             st.markdown(response)
#
#
#
# # --- Login Page ---
# def login_page():
#     st.title("Login")
#     with st.form("login_form"):
#         name = st.text_input("Username")
#         password = st.text_input("Password", type="password")
#         submit = st.form_submit_button("Login")
#         if submit and name and password:
#             c.execute("SELECT * FROM users WHERE name=? AND password=?", (name, password))
#             user = c.fetchone()
#             if user:
#                 st.session_state.logged_in = True
#                 st.session_state.username = name
#                 st.success("✅ Logged in successfully.")
#             else:
#                 st.error("❌ Invalid credentials.")
#
# # --- Prediction Page ---
# def prediction_page():
#     st.title("Manual Disaster Type Prediction")
#     with st.form("prediction_form"):
#         state = st.selectbox("State", df_main['state'].dropna().unique())
#         region = st.selectbox("Region", df_main['region'].dropna().unique())
#         fyDeclared = st.selectbox("Fiscal Year Declared", sorted(df_main['fyDeclared'].dropna().unique()))
#         tribalRequest = st.selectbox("Tribal Request", df_main['tribalRequest'].dropna().unique())
#         fipsStateCode = st.selectbox("FIPS State Code", df_main['fipsStateCode'].dropna().unique())
#         fipsCountyCode = st.selectbox("FIPS County Code", df_main['fipsCountyCode'].dropna().unique())
#         declarationType = st.selectbox("Declaration Type", df_main['declarationType'].dropna().unique())
#         month = st.selectbox("Month", range(1, 13))
#         season = get_season(month)
#         submitted = st.form_submit_button("Predict Disaster Type")
#
#     if submitted:
#         input_data = pd.DataFrame([{"state": state, "region": region, "fyDeclared": fyDeclared,
#                                     "tribalRequest": tribalRequest, "fipsStateCode": fipsStateCode,
#                                     "fipsCountyCode": fipsCountyCode, "declarationType": declarationType,
#                                     "month": month, "season": season}])
#         y_pred = model.predict(input_data)
#         prediction = label_encoder.inverse_transform(y_pred)[0]
#
#         st.markdown(f"<h2 style='color:red;'>Predicted Disaster: {prediction}</h2>", unsafe_allow_html=True)
#
#         rec_map = {
#             'Flood': ["Elevate critical utilities.", "Install sump pumps.", "Move valuables upstairs.", "Have a boat ready if necessary.", "Stock up on water purification."],
#             'Hurricane': ["Install storm shutters.", "Secure roof structures.", "Trim trees.", "Store emergency food.", "Know your evacuation route."],
#             'Tornado': ["Create a safe room.", "Use tornado sirens.", "Practice drills.", "Reinforce house walls.", "Keep emergency radios ready."],
#             'Fire': ["Install smoke detectors.", "Clear brush around home.", "Use fire-resistant materials.", "Create an evacuation plan.", "Prepare emergency kits."],
#             'Severe Ice Storm': ["Insulate pipes.", "Stock heaters & fuel.", "Avoid travel.", "Charge power backups.", "Store non-perishable food."]
#         }
#
#         st.subheader("Recommendations:")
#         for point in rec_map.get(prediction, []):
#             st.markdown(f"- {point}")
#
#         TELEGRAM_TOKEN = "7047754135:AAG8fFEA1lDVe21bQYYTozv3gb_wpf3-5hs"
#         TELEGRAM_CHAT_ID = "1893904443"
#         message = f"🚨 Disaster Alert: {prediction}\nState: {state}, Region: {region}, Month: {month}"
#         url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
#         data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
#         requests.post(url, data=data)
#         st.success("Telegram alert sent!")
#
# # --- Main App Logic ---
# page = st.sidebar.radio("Navigation", ["Login", "Register"])
# if page == "Register":
#     registration_page()
# elif page == "Login":
#     login_page()
#     if st.session_state.logged_in:
#         prediction_page()
#         main()
#     else:
#         st.warning("Please login first.")
#

import streamlit as st
import pandas as pd
import joblib
import sqlite3
import requests
import random
import json
import torch

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize

# -------------------------------
# ChatBot Class
# -------------------------------
st.sidebar.title("Ai Based disaster Prediction and Response System")
st.image("coverpage.png")
st.sidebar.image("s2.png")
# Constants for file paths
FILE_NAME = "organ_donation.csv"

st.markdown("""
# 🌪️ AI-Based Disaster Prediction and Response System

Welcome to the **AI-Powered Disaster Prediction and Response System**. This intelligent platform integrates machine learning with natural language processing to provide:

### 🧠 Disaster Type Prediction
Using a Gradient Boosting model trained on official U.S. FEMA disaster declaration data, our system can predict the **most likely disaster** based on inputs such as:
- **State and Region**
- **Fiscal Year**
- **Declaration Type**
- **FIPS codes**
- **Month and Season**
- **Tribal Request Flag**

After prediction, the system:
- 📝 Displays the predicted disaster in a highlighted format.
- 📋 Provides **custom safety recommendations** for that specific disaster.
- 📲 **Sends an instant Telegram alert** to stakeholders.

---

###  User Management
The system includes full **user registration and login** capability, allowing secure access to:
- Model prediction interface.
- Real-time chatbot assistant.
- Personalized interaction logs.

---

###  Powered By:
- **Machine Learning (Gradient Boosting Classifier)**
- **PyTorch Neural Network for ChatBot**
- **NLTK Tokenization & Bag-of-Words**
- **Streamlit UI**
- **Telegram Bot API for Notifications**

---

###  Try It Out!
Login or register from the sidebar, make a prediction, ask questions in the chatbot, and stay informed. This system is designed to assist individuals, responders, and policymakers in **proactive disaster management**.
""")

st.sidebar.markdown("""

### 💬 AI ChatBot Assistant
Our integrated AI-powered chatbot uses deep learning to respond to natural language queries. You can:
- Ask about different types of disasters.
- Request safety tips.
- Understand disaster declarations and emergency protocols.
- Get information instantly in **plain language**.

The chatbot learns from a curated intents dataset and responds based on trained context, ensuring relevant and accurate answers.

---
""")
st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"] {{
            background-color: {"#ef7e58"};
            color: {"#00000"};
        }}
        </style>
        """,
        unsafe_allow_html=True)

st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {"#ffffff"};
        }}
        </style>
        """,
        unsafe_allow_html=True
)

class DisasterChatBot:
    def __init__(self, model_path="Diaster.pth", intents_path="intents.json"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.bot_name = "Response ChatBot"

        with open(intents_path, 'r', errors="ignore") as json_data:
            self.intents = json.load(json_data)

        data = torch.load(model_path)

        self.input_size = data["input_size"]
        self.hidden_size = data["hidden_size"]
        self.output_size = data["output_size"]
        self.all_words = data['all_words']
        self.tags = data['tags']
        model_state = data["model_state"]

        self.model = NeuralNet(self.input_size, self.hidden_size, self.output_size).to(self.device)
        self.model.load_state_dict(model_state)
        self.model.eval()

    def get_response(self, msg):
        sentence = tokenize(msg)
        X = bag_of_words(sentence, self.all_words)
        X = X.reshape(1, X.shape[0])
        X = torch.from_numpy(X).to(self.device)

        output = self.model(X)
        _, predicted = torch.max(output, dim=1)

        tag = self.tags[predicted.item()]
        probs = torch.softmax(output, dim=1)
        prob = probs[0][predicted.item()]

        if prob.item() > 0.75:
            for intent in self.intents['intents']:
                if tag == intent["tag"]:
                    return random.choice(intent['responses'])
        return "I do not understand..."

# -------------------------------
# Load Assets
# -------------------------------
model = joblib.load("disaster_classifier_top5_gb_model.pkl")
label_encoder = joblib.load("label_encoder_top5.pkl")

df_main = pd.read_csv("DisasterDeclarationsSummaries.csv", low_memory=False)
df_main['declarationDate'] = pd.to_datetime(df_main['declarationDate'], errors='coerce')
df_main['month'] = df_main['declarationDate'].dt.month

def get_season(month):
    if month in [12, 1, 2]: return 'Winter'
    elif month in [3, 4, 5]: return 'Spring'
    elif month in [6, 7, 8]: return 'Summer'
    elif month in [9, 10, 11]: return 'Fall'
    return 'Unknown'

df_main['season'] = df_main['month'].apply(get_season)

# -------------------------------
# SQLite User Table
# -------------------------------
conn = sqlite3.connect('users.db')
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, password TEXT, email TEXT, age INTEGER, place TEXT)''')
conn.commit()

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = None

# -------------------------------
# Registration
# -------------------------------
def registration_page():
    st.title("Register")
    with st.form("register_form"):
        name = st.text_input("Username")
        password = st.text_input("Password", type="password")
        email = st.text_input("Email")
        age = st.number_input("Age", min_value=0, max_value=120)
        place = st.text_input("Place")
        submit = st.form_submit_button("Register")
        if submit and name and password:
            try:
                c.execute("INSERT INTO users (name, password, email, age, place) VALUES (?, ?, ?, ?, ?)", (name, password, email, age, place))
                conn.commit()
                st.success("✅ Registration successful. You can now log in.")
            except sqlite3.IntegrityError:
                st.error("❌ Username already exists. Please choose another.")

# -------------------------------
# Login
# -------------------------------
def login_page():
    st.title("Login")
    with st.form("login_form"):
        name = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")
        if submit and name and password:
            c.execute("SELECT * FROM users WHERE name=? AND password=?", (name, password))
            user = c.fetchone()
            if user:
                st.session_state.logged_in = True
                st.session_state.username = name
                st.success("✅ Logged in successfully.")
            else:
                st.error("❌ Invalid credentials.")

# -------------------------------
# Prediction + ChatBot
# -------------------------------
def prediction_page():
    st.title("Manual Disaster Type Prediction")

    # Prediction Form
    with st.form("prediction_form"):
        state = st.selectbox("State", df_main['state'].dropna().unique())
        region = st.selectbox("Region", df_main['region'].dropna().unique())
        fyDeclared = st.selectbox("Fiscal Year Declared", sorted(df_main['fyDeclared'].dropna().unique()))
        tribalRequest = st.selectbox("Tribal Request", df_main['tribalRequest'].dropna().unique())
        fipsStateCode = st.selectbox("FIPS State Code", df_main['fipsStateCode'].dropna().unique())
        fipsCountyCode = st.selectbox("FIPS County Code", df_main['fipsCountyCode'].dropna().unique())
        declarationType = st.selectbox("Declaration Type", df_main['declarationType'].dropna().unique())
        month = st.selectbox("Month", range(1, 13))
        season = get_season(month)
        submitted = st.form_submit_button("Predict Disaster Type")

    if submitted:
        input_data = pd.DataFrame([{
            "state": state, "region": region, "fyDeclared": fyDeclared,
            "tribalRequest": tribalRequest, "fipsStateCode": fipsStateCode,
            "fipsCountyCode": fipsCountyCode, "declarationType": declarationType,
            "month": month, "season": season
        }])
        y_pred = model.predict(input_data)
        prediction = label_encoder.inverse_transform(y_pred)[0]

        st.markdown(f"<h2 style='color:red;'>Predicted Disaster: {prediction}</h2>", unsafe_allow_html=True)

        rec_map = {
            'Flood': ["Elevate critical utilities.", "Install sump pumps.", "Move valuables upstairs.", "Have a boat ready if necessary.", "Stock up on water purification."],
            'Hurricane': ["Install storm shutters.", "Secure roof structures.", "Trim trees.", "Store emergency food.", "Know your evacuation route."],
            'Tornado': ["Create a safe room.", "Use tornado sirens.", "Practice drills.", "Reinforce house walls.", "Keep emergency radios ready."],
            'Fire': ["Install smoke detectors.", "Clear brush around home.", "Use fire-resistant materials.", "Create an evacuation plan.", "Prepare emergency kits."],
            'Severe Ice Storm': ["Insulate pipes.", "Stock heaters & fuel.", "Avoid travel.", "Charge power backups.", "Store non-perishable food."]
        }

        st.subheader("Recommendations:")
        for point in rec_map.get(prediction, []):
            st.markdown(f"- {point}")

        # Telegram Alert
        TELEGRAM_TOKEN = "7910556679:AAHfslzNX8ROWUF5XRXeRCON1ouilP6c8aw"
        TELEGRAM_CHAT_ID = "6666095374"
        message = f"🚨 Disaster Alert: {prediction}\nState: {state}, Region: {region}, Month: {month}"
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        requests.post(url, data=data)
        st.success("Telegram alert sent!")

    # ------------- ChatBot Section -------------
    # ------------- ChatBot Section (Instant Response on Enter) -------------

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💬 AI Disaster ChatBot")
    st.sidebar.markdown("<div style='color:black;'>Ask me anything about disaster types, responses, and safety.</div>",
                        unsafe_allow_html=True)

    # Initialize chatbot and message history
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = DisasterChatBot()
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "last_input" not in st.session_state:
        st.session_state.last_input = ""

    # Chat input inside sidebar
    user_input = st.sidebar.text_input("Type your message here...", key="sidebar_input")

    # Handle input when Enter is pressed (only if it's a new message)
    if user_input and user_input != st.session_state.last_input:
        st.session_state.last_input = user_input
        st.session_state.chat_messages.append({"role": "user", "content": user_input})
        response = st.session_state.chatbot.get_response(user_input)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})

    # Display message history in sidebar
    for chat in st.session_state.chat_messages:
        role = "🧑 You" if chat["role"] == "user" else "🤖 Bot"
        st.sidebar.markdown(f"<div style='color:black; padding: 5px 0;'><b>{role}:</b><br>{chat['content']}</div>",
                            unsafe_allow_html=True)


# -------------------------------
# Main Routing
# -------------------------------

# Force sidebar chat text to black
st.markdown("""
    <style>
    section[data-testid="stSidebar"] .stMarkdown {
        color: black !important;
    }
    section[data-testid="stSidebar"] .stChatMessage {
        color: black !important;
    }
    </style>
""", unsafe_allow_html=True)

page = st.sidebar.radio("Navigation", ["Login", "Register"])
if page == "Register":
    registration_page()
elif page == "Login":
    login_page()
    if st.session_state.logged_in:
        prediction_page()
    else:
        st.warning("Please login first.")
