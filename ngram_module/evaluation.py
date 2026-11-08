
import math


def evaluate_model(model, test_sequences, alpha=0.1):
    """
    Évaluer un modèle N-gram avec le lissage Add-k.

    Retourne la cross-entropy et la perplexité.
    """

    if not model.is_trained:
        raise RuntimeError("Le modèle doit être entraîné.")

    if alpha <= 0:
        raise ValueError("alpha doit être strictement positif.")

    vocabulary_size = len(model.counts[()])

    if vocabulary_size == 0:
        raise ValueError("Le vocabulaire du modèle est vide.")

    total_log_probability = 0.0
    total_tokens = 0

    for tokens in test_sequences:

        for i, word in enumerate(tokens):

            # Construire le contexte
            max_context = min(model.n - 1, i)
            context = tuple(tokens[i - max_context:i])

            # Backoff vers un contexte plus court
            for length in range(len(context), -1, -1):

                current_context = (
                    context[-length:] if length > 0 else ()
                )

                candidates = model.counts.get(current_context)

                if candidates:
                    break

            count = candidates.get(word, 0)
            total_context_count = sum(candidates.values())

            # Lissage Add-k
            probability = (
                (count + alpha) /
                (total_context_count + alpha * vocabulary_size)
            )

            total_log_probability += math.log(probability)
            total_tokens += 1

    if total_tokens == 0:
        raise ValueError("Le jeu de test ne contient aucun token.")

    cross_entropy = -total_log_probability / total_tokens
    perplexity = math.exp(cross_entropy)

    return {
        "cross_entropy": cross_entropy,
        "perplexity": perplexity,
        "evaluated_tokens": total_tokens
    }
