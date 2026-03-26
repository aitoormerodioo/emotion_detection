# 🧠 Emotion Detection from Text — NLP Deep Dive

> Multi-class emotion classification across **32 emotion categories** using classical ML, deep learning, and transformer-based architectures on a 20K+ sample conversational dataset.

---

## 📌 Project Overview

This project tackles **fine-grained emotion classification** from natural language text — a challenging NLP task due to the subtle semantic differences between emotions like *afraid*, *terrified*, *nervous*, or *anxious*.

The pipeline goes from raw text all the way to fine-tuned transformer models, systematically benchmarking every major NLP approach along the way.

**Dataset:** [`empathetic_dialogues_llm`](https://huggingface.co/datasets/Estwld/empathetic_dialogues_llm) — 20K+ real conversational situations labeled with 32 distinct emotions.

---

## 🗂️ Notebooks

| Notebook | Description |
|----------|-------------|
| [`01_data_processing.ipynb`](./01_data_processing.ipynb) | Data loading, EDA, tokenization, stemming, stopword analysis, n-gram exploration, Bag of Words |
| [`02_models_ml_dl.ipynb`](./02_models_ml_dl.ipynb) | Classical ML (Random Forest, SVM, Decision Tree) + Deep learning (CNN, LSTM, GRU with Attention) using Word2Vec embeddings |
| [`03_transformers_prompt_engineering.ipynb`](./03_transformers_prompt_engineering.ipynb) | DistilBERT & RoBERTa fine-tuning + Prompt Engineering (zero-shot, one-shot, few-shot, chain-of-thought) with Qwen2 |

---

## 🔬 Approach & Architecture Progression

### Phase 1 — Data Processing & EDA
- Loaded and split dataset into train/validation/test
- Word & sentence tokenization with NLTK
- Stemming analysis (SnowballStemmer) and stopword distribution
- N-gram frequency analysis and Bag-of-Words representation

### Phase 2 — Classical ML Baseline
- **Random Forest** on Bag-of-Words features
- **Linear SVM** on TF-IDF representations
- **Decision Tree** with hyperparameter search via RandomizedSearchCV
- Used F1, precision, recall and accuracy as evaluation metrics

### Phase 3 — Deep Learning with Word2Vec
- **CNN** (1D Convolutional) with pre-trained Google News Word2Vec embeddings (300d), tested with n-grams [2,3,4] and [3,4,5]
- **LSTM** with Word2Vec — limited performance due to sequence padding issues
- **GRU + Attention** — improved over LSTM by focusing on semantically meaningful tokens

### Phase 4 — Transformer Fine-Tuning
- **DistilBERT** (feature extraction) → Logistic Regression head
- **DistilBERT** full fine-tuning with `AutoModelForSequenceClassification` (32 labels)
- **RoBERTa** fine-tuning for comparison
- Evaluated with weighted F1 and accuracy

### Phase 5 — Prompt Engineering (Qwen2-1.5B)
- Zero-shot, one-shot, few-shot prompting
- **Chain-of-Thought** prompting — model explains emotion reasoning before generating examples
- Conclusion: chain-of-thought significantly improves output quality for emotion generation tasks

---

## 📊 Key Results

| Model | Approach | Notes |
|-------|----------|-------|
| Linear SVM | TF-IDF | Strong classical baseline |
| CNN + Word2Vec | n-grams [2,3,4] | Best deep learning baseline |
| GRU + Attention | Word2Vec | Improved over LSTM on this dataset |
| DistilBERT (fine-tuned) | Transformers | Best overall classification accuracy |
| RoBERTa (fine-tuned) | Transformers | Comparable to DistilBERT |
| Qwen2 + Chain-of-Thought | Prompt Engineering | Best qualitative generation results |

---

## 🛠️ Tech Stack

```
Python · PyTorch · HuggingFace Transformers · scikit-learn
NLTK · Gensim (Word2Vec) · pandas · NumPy · Matplotlib
DistilBERT · RoBERTa · Qwen2 · Google Colab
```

---

## 🚀 Getting Started

```bash
# Clone the repo
git clone https://github.com/aitoormerodioo/emotion-detection
cd emotion-detection

# Install dependencies
pip install torch transformers datasets nltk gensim scikit-learn pandas matplotlib

# Run notebooks in order
# 01 → 02 → 03
```

The notebooks are designed to run on **Google Colab** (GPU recommended for transformer fine-tuning).

---

## 📁 Structure

```
emotion-detection/
├── 01_data_processing.ipynb          # EDA & preprocessing
├── 02_models_ml_dl.ipynb             # ML & DL models
├── 03_transformers_prompt_engineering.ipynb  # Transformers & prompting
└── README.md
```

---

## 👤 Author

**Aitor Merodio** — [linkedin.com/in/aitormerodio](https://linkedin.com/in/aitormerodio) · [github.com/aitoormerodioo](https://github.com/aitoormerodioo)
