import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class PretrainedModelGenerator:
    """
    Modèle de génération de texte préentraîné (GPT-2) via Hugging Face Transformers.
    Permet de comparer les performances avec les modèles N-gram statistiques.
    """

    def __init__(self, model_name="gpt2"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.is_loaded = False

    def load_model(self):
        """Charger le tokenizer et le modèle préentraîné."""
        if not self.is_loaded:
            print(f"Chargement du modèle préentraîné '{self.model_name}'...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            # GPT-2 ne définit pas de token de padding par défaut, on l'associe à eos_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self.model.eval()  # Mode évaluation (désactive le dropout)
            self.is_loaded = True
        return self

    def generate(
        self,
        prompt,
        max_new_tokens=30,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        do_sample=True,
    ):
        """
        Générer du texte à partir d'un prompt en configurant les paramètres de génération.
        """
        if not self.is_loaded:
            self.load_model()

        # Vérifier que le prompt n'est pas vide
        if not prompt or not prompt.strip():
            raise ValueError("Le prompt ne peut pas être vide.")

        # Limiter la longueur du prompt
        max_context = self.model.config.n_positions
        max_prompt_tokens = max_context - max_new_tokens

        if max_prompt_tokens < 1:
            raise ValueError(
                "max_new_tokens doit être inférieur à la limite de contexte."
            )

        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
        )

        # Génération de texte avec désactivation du calcul du gradient
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        if do_sample:
            generation_kwargs.update(
                {
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                }
            )

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)

        # Décodage des tokens générés en texte lisible
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text

    def evaluate(self, test_sequences):
        """
        Évaluer DistilGPT-2 sur un ensemble de séquences tokenisées.

        Retourne la Cross-Entropy, la Perplexity
        et le nombre de tokens évalués.
        """
        if not self.is_loaded:
            self.load_model()

        if not test_sequences:
            raise ValueError("Le jeu de test est vide.")

        total_loss = 0.0
        total_tokens = 0

        device = next(self.model.parameters()).device

        # Longueur maximale acceptée par le modèle
        max_length = self.model.config.n_positions

        self.model.eval()

        with torch.no_grad():

            for tokens in test_sequences:

                if not tokens:
                    continue

                # Transformer les tokens en texte
                text = " ".join(tokens)

                # Tokenisation avec le tokenizer GPT-2
                inputs = self.tokenizer(
                    text, return_tensors="pt", add_special_tokens=False
                )

                input_ids = inputs["input_ids"].to(device)

                sequence_length = input_ids.size(1)

                if sequence_length < 2:
                    continue

                # Découpage pour respecter la fenêtre de contexte
                start = 0

                while start < sequence_length:

                    end = min(start + max_length, sequence_length)

                    chunk = input_ids[:, start:end]

                    if chunk.size(1) < 2:
                        break

                    outputs = self.model(input_ids=chunk, labels=chunk)

                    # Le modèle prédit chaque token à partir du précédent
                    evaluated_tokens = chunk.size(1) - 1

                    total_loss += outputs.loss.item() * evaluated_tokens

                    total_tokens += evaluated_tokens

                    # Conserver le dernier token comme contexte
                    start = end - 1

        if total_tokens == 0:
            raise ValueError("Aucun token n'a pu être évalué.")

        # Calcul des métriques
        cross_entropy = total_loss / total_tokens
        perplexity = math.exp(cross_entropy)

        return {
            "cross_entropy": cross_entropy,
            "perplexity": perplexity,
            "evaluated_tokens": total_tokens,
        }

    def get_info(self):
        """Retourner les informations du modèle."""
        return {
            "model_type": "Pretrained Causal LM",
            "model_name": self.model_name,
            "is_loaded": self.is_loaded,
        }
