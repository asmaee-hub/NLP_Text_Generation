import math

from gpt2_module import PretrainedModelGenerator
from ngram_module.preprocessing import load_and_preprocess

print("Chargement du jeu de données WikiText-2...")

data = load_and_preprocess()

# Utiliser 10 séquences pour un premier test rapide
test_sequences = data["test"][:10]

print("Chargement de DistilGPT-2...")

generator = PretrainedModelGenerator(model_name="distilgpt2")

print("Évaluation en cours...")

results = generator.evaluate(test_sequences)

print("\n===== Résultats de l'évaluation =====")

print(f"Cross-Entropy : {results['cross_entropy']:.4f}")

print(f"Perplexity : {results['perplexity']:.4f}")

print(f"Tokens évalués : {results['evaluated_tokens']}")

# Vérification automatique
assert math.isfinite(results["cross_entropy"])
assert math.isfinite(results["perplexity"])
assert results["cross_entropy"] >= 0
assert results["perplexity"] >= 1
assert results["evaluated_tokens"] > 0

print("\nTEST RÉUSSI : toutes les vérifications sont passées.")
