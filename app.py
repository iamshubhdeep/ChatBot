import streamlit as st
import json
import random
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences



model = load_model('model/chatbot_model.keras')


tokenizer = pickle.load(open('model/tokenizer.pkl', 'rb'))
encoder = pickle.load(open('model/label_encoder.pkl', 'rb'))


with open('data/intents.json') as f:
    intents = json.load(f)


max_len = 20


def chatbot_response(user_input):
    user_input = user_input.lower()

    sequence = tokenizer.texts_to_sequences([user_input])
    padded = pad_sequences(sequence, maxlen=20)

    prediction = model.predict(padded)
    tag = encoder.inverse_transform([np.argmax(prediction)])[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])



st.title("🤖 AI Customer Support Assistant")
user_input = st.text_input("You:")


if user_input:
    response = chatbot_response(user_input)
    st.text(f"Bot: {response}")