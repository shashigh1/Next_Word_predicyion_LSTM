import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------
# Load the saved model & tokenizer
# ---------------------------
@st.cache_resource
def load_model_and_tokenizer():
    model = tf.keras.models.load_model("next_word_lstm.h5")
    with open("tokenizer.pickle", "rb") as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

model, tokenizer = load_model_and_tokenizer()

# ---------------------------
# Prediction function
# ---------------------------
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]  # Trim to match sequence length
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)[0]
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Next Word Prediction App")
st.write("Enter a phrase and the model will predict the next word.")

input_text = st.text_input("Enter your text:", "")

if st.button("Predict Next Word"):
    if input_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        max_sequence_len = model.input_shape[1] + 1
        next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
        if next_word:
            st.success(f"Predicted Next Word: **{next_word}**")
        else:
            st.error("Could not predict the next word.")

st.markdown("---")
st.markdown("Model: **LSTM** | Built with TensorFlow & Streamlit")
