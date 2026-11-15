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

        # Tokenisation du prompt en tenseurs PyTorch
        inputs = self.tokenizer(prompt, return_tensors="pt")

        # Génération de texte avec désactivation du calcul du gradient
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Décodage des tokens générés en texte lisible
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text

    def get_info(self):
        """Retourner les informations du modèle."""
        return {
            "model_type": "Pretrained Causal LM",
            "model_name": self.model_name,
            "is_loaded": self.is_loaded,
        }
