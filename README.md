# NLP Text Generation – Comparing Language Models

## 1. Project Overview

This project focuses on **Natural Language Processing (NLP)** and automatic text generation through the implementation and comparison of statistical and pre-trained language models.

Developed as part of a Master's degree project in Data Science and Data Engineering, it aims to explore different approaches to text generation, from traditional statistical methods to modern transformer-based architectures.

The project uses the **WikiText-2 dataset** and provides an interactive application to generate and compare text produced by different language models.

## 2. Project Objectives

The main objectives are:

- Understand and implement statistical language models.
- Explore text generation using N-gram models.
- Integrate a pre-trained transformer-based language model.
- Compare traditional statistical approaches with deep learning approaches.
- Evaluate model performance using appropriate NLP metrics.
- Provide an interactive interface for text generation and experimentation.

## 3. Dataset

The project uses the **WikiText-2** dataset, available through Hugging Face Datasets.

- Dataset: WikiText-2
- Source: Salesforce / Hugging Face
- Configuration: `wikitext-2-raw-v1`
- Content: Wikipedia articles and paragraphs in English.

The dataset is used to train and evaluate the statistical language models and to experiment with text generation.

## 4. Implemented Models

### 4.1. Statistical N-gram Models

The N-gram module implements three statistical language models:

- **Unigram:** Predicts the next word based on individual word probabilities.
- **Bigram:** Predicts the next word based on the previous word.
- **Trigram:** Predicts the next word based on the two previous words.

Additional techniques include:

- Backoff strategy to handle unseen word sequences.
- Add-k smoothing to reduce zero-probability issues.
- Text generation based on a given prompt.

### 4.2. Pre-trained Language Model – DistilGPT-2

The project also integrates **DistilGPT-2**, a lightweight transformer-based language model derived from GPT-2.

It is used to generate coherent text based on a user-provided prompt.

This module allows experimentation with a neural language model and comparison with traditional N-gram approaches.

## 5. Interactive Application

The project includes an interactive web application developed with **Streamlit**.

The application allows users to:

- Select a language generation model.
- Enter a text prompt.
- Generate text using the selected model.
- Adjust generation parameters.
- Experiment with different generation configurations.
- Compare the outputs of different models.

## 6. Text Generation Parameters

The application provides generation parameters such as:

| Parameter | Description |
|---|---|
| Temperature | Controls the randomness of generated text. |
| Max Tokens | Defines the maximum number of tokens to generate. |
| Top-k | Limits the selection to the k most probable tokens. |
| Top-p | Uses nucleus sampling to select tokens from a cumulative probability distribution. |

The available parameters depend on the selected model and its implementation.

## 7. Model Evaluation

The project includes evaluation mechanisms for analyzing language model performance.

For the statistical N-gram models, the evaluation module uses:

- **Cross-Entropy:** Measures the average prediction uncertainty of a language model.
- **Perplexity:** Measures how well a language model predicts a sequence of words. Lower values generally indicate better predictive performance.

The project also considers:

- Training time.
- Text generation time.
- Generated text quality and coherence.

Quantitative comparisons should be interpreted according to the evaluation methods implemented for each model.

## 8. Technologies and Libraries

The project is developed using the following technologies:

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Streamlit | Interactive web application |
| Hugging Face Datasets | Dataset loading |
| Transformers | Pre-trained language models |
| PyTorch | Deep learning framework |
| NLTK | Natural Language Processing |
| NumPy | Numerical operations |

## 9. Project Architecture

```text
NLP_Text_Generation/
│
├── gpt2_module/
│   ├── __init__.py
│   └── pretrained_model.py
│
├── ngram_module/
│   ├── __init__.py
│   ├── evaluation.py
│   ├── ngram_model.py
│   ├── pipeline.py
│   └── preprocessing.py
│
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── test_gpt2_standalone.py
├── test_gpt2.py
├── test_model.py
└── test_pipeline.py
```

### Main Components

- `ngram_module/`: Contains the implementation of statistical language models, text preprocessing, pipeline management and evaluation.
- `gpt2_module/`: Contains the integration of the pre-trained DistilGPT-2 model.
- `app.py`: Main Streamlit application.
- `test_model.py`: Tests for the N-gram models.
- `test_pipeline.py`: Tests for the N-gram pipeline.
- `test_gpt2.py`: Tests for the GPT-2 module.
- `test_gpt2_standalone.py`: Standalone tests for GPT-2.

## 10. Installation and Setup

### Prerequisites

- Python 3.11 or later.
- Git.
- Internet connection for downloading the dataset and pre-trained model.

### Clone the Repository

```bash
git clone https://github.com/asmaee-hub/NLP_Text_Generation.git
cd NLP_Text_Generation
```

### Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 11. Run the Application

To launch the interactive Streamlit application, execute:

```bash
streamlit run app.py
```

The application will be available in your web browser at:

```text
http://localhost:8501
```

## 12. Run Tests

To execute the project tests:

```bash
python test_model.py
python test_pipeline.py
python test_gpt2.py
python test_gpt2_standalone.py
```

## 13. Academic Context

This project was developed as part of the **Master's program in Data Science and Data Engineering (MSID)**.

It explores the evolution of language modeling techniques, from statistical N-gram approaches to transformer-based architectures, through practical implementation, experimentation and comparison.

**Project Domain:** Natural Language Processing (NLP) – Text Generation

**Dataset:** WikiText-2

**Models:** Unigram, Bigram, Trigram and DistilGPT-2