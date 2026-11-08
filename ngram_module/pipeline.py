
from . import NGramModel, load_and_preprocess
from .evaluation import evaluate_model


class NGramPipeline:
    """Interface principale pour les modèles N-gram."""

    def __init__(self):
        self.models = {}

    def train_all(self):
        """Charger les données et entraîner les trois modèles."""

        data = load_and_preprocess()

        self.train_data = data["train"]
        self.test_data = data["test"]

        for name, n in [
            ("Unigram", 1),
            ("Bigram", 2),
            ("Trigram", 3)
        ]:
            model = NGramModel(n=n)
            model.train(self.train_data)
            self.models[name] = model

        return self.models

    def generate(self, model_name, prompt,
                 max_tokens=50, temperature=0.8):
        """Générer du texte avec le modèle choisi."""

        if model_name not in self.models:
            raise ValueError(
                f"Modèle {model_name} non entraîné."
            )

        return self.models[model_name].generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )

    def evaluate(self, model_name):
        """Évaluer un modèle sur le jeu de test."""

        if model_name not in self.models:
            raise ValueError(
                f"Modèle {model_name} non entraîné."
            )

        return evaluate_model(
            self.models[model_name],
            self.test_data
        )
