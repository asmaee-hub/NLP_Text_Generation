
import time

from ngram_module import NGramModel, load_and_preprocess
from ngram_module.evaluation import evaluate_model


# 1. Charger les données
data = load_and_preprocess()

train_data = data["train"]
test_data = data["test"]


# 2. Tester Unigram, Bigram et Trigram
models = {
    "Unigram": NGramModel(n=1),
    "Bigram": NGramModel(n=2),
    "Trigram": NGramModel(n=3)
}


for name, model in models.items():

    print(f"\n========== {name} ==========")

    # Entraînement
    start = time.perf_counter()
    model.train(train_data)
    training_time = time.perf_counter() - start

    # Génération
    start = time.perf_counter()

    generated_text = model.generate(
        "the history of",
        max_tokens=30,
        temperature=0.8,
        seed=42
    )

    generation_time = time.perf_counter() - start

    # Évaluation
    metrics = evaluate_model(model, test_data)

    # Affichage
    print("Texte généré :", generated_text)

    print("Temps entraînement :", round(training_time, 4), "secondes")
    print("Temps génération :", round(generation_time, 6), "secondes")
    print("Cross-entropy :", round(metrics["cross_entropy"], 4))
    print("Perplexity :", round(metrics["perplexity"], 4))
    print("Tokens évalués :", metrics["evaluated_tokens"])
