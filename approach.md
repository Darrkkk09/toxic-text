# Toxic Text Classification - Implementation Approach

This document provides a comprehensive overview of the **Toxic Text Classification** project, covering the architecture, algorithms, and step-by-step implementation from data processing to model inference.

---

## 🚀 Overview
The goal of this project is to build a robust Natural Language Processing (NLP) model that can detect and categorize "toxic" content in text. It identifies multiple levels of toxicity, including:
- **Toxic**
- **Severe Toxic**
- **Obscene**
- **Threat**
- **Insult**
- **Identity Hate**

This is a **Multi-Label Classification** problem, meaning a single comment can belong to multiple categories simultaneously.

---

## 🧠 Model Architecture & Algorithm

### 1. Word Embeddings: Word2Vec
Instead of using simple frequency-based methods (like Bag-of-Words), this project utilizes **Gensim's Word2Vec**.
- **What it does**: It converts words into dense vectors of a fixed size (100 in this case).
- **Why?**: It captures semantic relationships. For example, "hate" and "anger" will have similar vector representations.
- **Parameters**: `vector_size=100`, `window=5`, `min_count=1`.

### 2. Deep Learning: LSTM (Long Short-Term Memory)
The core classifier is built using a **Recurrent Neural Network (RNN)** architecture, specifically **LSTM**.
- **Algorithm**: LSTM is designed to handle sequential data and solve the "vanishing gradient" problem of standard RNNs.
- **Why?**: Toxic comments often depend on the context and order of words. LSTM remembers "long-term dependencies," making it ideal for text.
- **Layers**:
    - **LSTM Layer**: 100 units to extract temporal features.
    - **Dense Layer**: 6 units with **Sigmoid activation** for multi-label output.

---

## 🛠️ Implementation: A to Z

### A. Data Preprocessing
1. **Cleaning**: Removing newlines, special characters (using Regex), and converting text to lowercase.
2. **Stopword Removal**: Using NLTK to remove common words (e.g., "the", "is", "at") that don't contribute to toxicity.
3. **Tokenization**: Splitting sentences into individual words (tokens).

### B. Feature Engineering
1. **Embedding Generation**: Training the Word2Vec model on the cleaned tokens to learn the vocabulary.
2. **Vectorization**: Converting tokens into their respective 100-dimensional vectors.
3. **Padding**: Ensuring every input has the same length (**200 tokens**). If a comment is shorter, it's padded with zeros; if longer, it's truncated.

### C. Model Building & Training
1. **Model Definition**: Using `Sequential` API from Keras.
2. **Compilation**: 
   - **Loss Function**: `binary_crossentropy` (standard for multi-label classification).
   - **Optimizer**: `Adam` (efficient stochastic gradient descent).
3. **Training**: Fitting the model on the padded embeddings with a batch size of 32 and 5 epochs.

### D. Saving the Model
The project saves two critical components:
1. `words2vec.model`: The learned vocabulary and word vectors.
2. `toxic.h5`: The trained LSTM weights and architecture.

### E. Inference (Prediction)
To predict on new text:
1. Clean and filter the input sentence.
2. Convert words to vectors using the saved Word2Vec model.
3. Pad the sequence to 200.
4. Pass it through the LSTM model.
5. Apply a **threshold of 0.5** to determine the final labels.

---

## 📈 Summary of Technologies
| Stage | Tools/Libraries |
| :--- | :--- |
| **Language** | Python |
| **Data Handling** | Pandas, NumPy |
| **NLP** | NLTK, Gensim (Word2Vec) |
| **Deep Learning** | TensorFlow / Keras (LSTM) |
| **Cleaning** | Re (Regex) |

---

## 📖 How to Run
1. **Install Dependencies**: `pip install pandas numpy gensim nltk tensorflow`
2. **Download Data**: Place `train.csv` in the expected directory.
3. **Run Training**: Execute the script to train Word2Vec and LSTM.
4. **Predict**: Use the `predict()` logic provided in the script to test custom strings.
