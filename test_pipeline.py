
from ngram_module.pipeline import NGramPipeline

# Initialiser le pipeline
pipeline = NGramPipeline()

# Entraîner les trois modèles
print("Entraînement des modèles...")
pipeline.train_all()

# Générer du texte
prompt = "the history of"

for name in ["Unigram", "Bigram", "Trigram"]:

    print(f"\n===== {name} =====")

    generated_text = pipeline.generate(
        model_name=name,
        prompt=prompt,
        max_tokens=30,
        temperature=0.8
    )

    print("Texte généré :", generated_text)

    metrics = pipeline.evaluate(name)

    print("Perplexity :", round(metrics["perplexity"], 4))
    print("Cross-entropy :", round(metrics["cross_entropy"], 4))
