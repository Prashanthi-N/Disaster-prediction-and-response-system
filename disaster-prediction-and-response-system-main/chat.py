import random
import json
import torch
import streamlit as st

from model import NeuralNet
from nltk_utils import bag_of_words, tokenize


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


# ========== Streamlit App ==========
def main():
    st.set_page_config(page_title="Disaster ChatBot", page_icon="🌪️", layout="centered")
    st.title("🌪️ AI-Based Disaster Response ChatBot")
    st.markdown("Ask about disaster response strategies, emergency protocols, and more.")

    # Initialize chatbot and message history
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = DisasterChatBot()
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show chat history
    for chat in st.session_state.messages:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])

    # User input with Streamlit's chat input UI
    user_input = st.chat_input("Type your message here...")

    if user_input:
        # Append user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate and show chatbot response
        response = st.session_state.chatbot.get_response(user_input)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


if __name__ == "__main__":
    main()
