import json
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM
from sklearn.preprocessing import LabelEncoder
import pickle
import os

with open('data/intents.json') as f:
    data = json.load(f)

texts = []
labels = []
responses = {}

for intent in data['intents']:
    responses[intent['tag']] = intent['responses']
    for pattern in intent['patterns']:
        tokens = pattern.lower().split()   
        texts.append(" ".join(tokens))
        labels.append(intent['tag'])

encoder = LabelEncoder()
labels_encoded = encoder.fit_transform(labels)

vocab_size = 1000
max_len = 20

tokenizer = Tokenizer(num_words=vocab_size)
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, maxlen=max_len)

model = Sequential([
    Embedding(vocab_size, 16, input_length=max_len),
    LSTM(16),
    Dense(len(set(labels)), activation='softmax')
])

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(padded, labels_encoded, epochs=200)

print("✅ Training completed")

os.makedirs("model", exist_ok=True)
model.save("model/chatbot_model.keras")
print("✅ Model saved successfully")
with open('model/tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

with open('model/label_encoder.pkl', 'wb') as f:
    pickle.dump(encoder, f)
