# Next_Word_predicyion_LSTM
# 📖 Next Word Prediction using LSTM

This project uses an **LSTM (Long Short-Term Memory)** neural network to predict the next word in a given text sequence.  
The model is trained on Shakespeare's *Hamlet* from the NLTK Gutenberg corpus and deployed using **Streamlit**.

---

## 🚀 Live Demo
You can try the app here:  
👉 [**Next Word Prediction Streamlit App**](https://nextwordpredicyionlstm-skk.streamlit.app/)

---

## 🧠 Project Overview
The model:
- Downloads and processes **Shakespeare's Hamlet** from the NLTK Gutenberg dataset.
- Tokenizes text into sequences for training.
- Uses an **Embedding layer + LSTM layers** to learn word patterns.
- Predicts the most likely next word for any given input phrase.

---

## 📂 Dataset
- **Source:** NLTK Gutenberg Corpus  
- **File:** `shakespeare-hamlet.txt`  
- The text is preprocessed and tokenized using **Keras Tokenizer**.

---

## 🏗️ Model Architecture
1. **Embedding Layer** – Converts word indices into dense vector representations.
2. **LSTM Layer (150 units)** – Captures sequential dependencies.
3. **Dropout (0.2)** – Prevents overfitting.
4. **LSTM Layer (100 units)** – Further sequence learning.
5. **Dense Softmax Output Layer** – Predicts the next word from the vocabulary.

---

## 📜 Training
- **Loss Function:** `categorical_crossentropy`  
- **Optimizer:** `adam`  
- **Metrics:** `accuracy`  
- **Epochs:** `50`  
- **Data Split:** Train/Test using `train_test_split`
