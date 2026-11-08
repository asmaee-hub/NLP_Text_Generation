# NLP Text Generation – N-gram Module

## 1. Project Description

This module implements statistical language models for text generation using the WikiText-2 dataset.

It is part of a Master-level NLP project comparing traditional statistical language models with pretrained language models such as GPT-2.

## 2. Implemented Models

- **Unigram:** Predicts the next word using individual word probabilities.
- **Bigram:** Predicts the next word based on the previous word.
- **Trigram:** Predicts the next word based on the two previous words.

## 3. Features

- WikiText-2 dataset loading and preprocessing.
- N-gram model training.
- Text generation from a user prompt.
- Backoff strategy.
- Add-k smoothing.
- Model evaluation using Cross-Entropy and Perplexity.
- Training and generation time measurement.

## 4. Technologies

- Python 3.11
- Hugging Face Datasets
- WikiText-2

## 5. Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd NLP_Text_Generation
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Usage

```python
from ngram_module.pipeline import NGramPipeline

# Initialize the pipeline
pipeline = NGramPipeline()

# Train all models
pipeline.train_all()

# Generate text
text = pipeline.generate(
    model_name="Trigram",
    prompt="the history of",
    max_tokens=50,
    temperature=0.8
)

print(text)

# Evaluate the model
metrics = pipeline.evaluate("Trigram")

print("Perplexity:", metrics["perplexity"])
print("Cross-Entropy:", metrics["cross_entropy"])
```

## 7. Dataset

**Dataset:** WikiText-2

- Source: Salesforce/wikitext
- Configuration: wikitext-2-raw-v1

## 8. Evaluation Metrics

The models are evaluated using:

- **Cross-Entropy:** Measures the prediction loss.
- **Perplexity:** Measures how well the model predicts the next token.
- **Training Time:** Measures the time required to train the model.
- **Generation Time:** Measures the time required to generate text.

## 9. Project Structure

```text
NLP_Text_Generation/
│
├── ngram_module/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── ngram_model.py
│   ├── evaluation.py
│   └── pipeline.py
│
├── test_model.py
├── test_pipeline.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 10. Team Project

**Master:** Science et Ingénierie de Données

**Project:** Text Generation – Comparing Language Models

**Module:** Statistical N-gram Language Models