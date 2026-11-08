
from collections import defaultdict
import random

from .preprocessing import tokenize


class NGramModel:
    """
    Modèle statistique N-gram pour la génération de texte.

    n = 1 : Unigram
    n = 2 : Bigram
    n = 3 : Trigram
    """

    def __init__(self, n=3):
        if n < 1:
            raise ValueError("n doit être supérieur ou égal à 1.")

        self.n = n
        self.counts = defaultdict(lambda: defaultdict(int))
        self.is_trained = False

    def train(self, tokenized_sequences):
        """Entraîner le modèle sur une liste de séquences tokenisées."""

        self.counts.clear()

        for tokens in tokenized_sequences:

            for i, word in enumerate(tokens):

                # Enregistrer les contextes de longueur 0 à n-1
                max_context = min(self.n - 1, i)

                for context_length in range(max_context + 1):

                    if context_length == 0:
                        context = ()
                    else:
                        context = tuple(
                            tokens[i - context_length:i]
                        )

                    self.counts[context][word] += 1

        self.is_trained = True
        return self

    def predict_next(self, context, temperature=1.0, rng=None):
        """Prédire le prochain token avec backoff."""

        if not self.is_trained:
            raise RuntimeError("Le modèle doit être entraîné.")

        if temperature < 0:
            raise ValueError("La température ne peut pas être négative.")

        if rng is None:
            rng = random.Random()

        max_context = min(len(context), self.n - 1)

        # Backoff : chercher le contexte le plus long disponible
        for length in range(max_context, -1, -1):

            current_context = (
                tuple(context[-length:])
                if length > 0
                else ()
            )

            candidates = self.counts.get(current_context)

            if candidates:
                break

        else:
            return None

        words = list(candidates.keys())
        frequencies = list(candidates.values())

        # Température 0 : mot le plus fréquent
        if temperature == 0:
            return words[frequencies.index(max(frequencies))]

        # Échantillonnage selon les fréquences
        weights = [
            frequency ** (1 / temperature)
            for frequency in frequencies
        ]

        return rng.choices(words, weights=weights, k=1)[0]

    def generate(
        self,
        prompt,
        max_tokens=30,
        temperature=1.0,
        seed=42
    ):
        """Générer du texte à partir d'un prompt."""

        if not self.is_trained:
            raise RuntimeError("Le modèle doit être entraîné.")

        if max_tokens < 0:
            raise ValueError("max_tokens doit être positif ou nul.")

        tokens = tokenize(prompt.lower())
        rng = random.Random(seed)

        for _ in range(max_tokens):

            if self.n > 1:
                context = tokens[-(self.n - 1):]
            else:
                context = []

            next_word = self.predict_next(
                context,
                temperature,
                rng
            )

            if next_word is None:
                break

            tokens.append(next_word)

        return " ".join(tokens)

    def get_info(self):
        """Retourner les informations du modèle."""

        return {
            "model": f"{self.n}-gram",
            "n": self.n,
            "vocabulary_size": len(self.counts[()]),
            "is_trained": self.is_trained
        }
