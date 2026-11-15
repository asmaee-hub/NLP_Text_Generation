import time

# Importations
from ngram_module import NGramModel, load_and_preprocess
from gpt2_module import PretrainedModelGenerator  # Utilise le bon nom de classe

# Chargement du corpus pour le modèle N-gram
print("Chargement du corpus pour le modèle N-gram...")
data = load_and_preprocess()
train_data = data["train"]

# Entraînement du Trigram
trigram_model = NGramModel(n=3)
trigram_model.train(train_data)

# Initialisation de GPT-2 via ton module
print("Chargement du modèle GPT-2...")
gpt2_generator = PretrainedModelGenerator(model_name="distilgpt2")

prompt = "the history of"
print(f"\nPrompt initial : '{prompt}'\n")

# --- Test de GPT-2 ---
print("--- Génération avec GPT-2 ---")
start = time.perf_counter()
gpt2_text = gpt2_generator.generate(
    prompt=prompt, max_new_tokens=30, temperature=0.7, top_k=40, top_p=0.92
)
gpt2_time = time.perf_counter() - start

print(f"GPT-2 (Temps : {round(gpt2_time, 4)}s) :")
print(gpt2_text)

# --- Test du Trigram pour comparaison ---
print("\n--- Génération avec le Modèle Trigram (N-gram) ---")
start = time.perf_counter()
ngram_text = trigram_model.generate(prompt=prompt, max_tokens=30, temperature=0.7)
ngram_time = time.perf_counter() - start

print(f"Trigram (Temps : {round(ngram_time, 6)}s) :")
print(ngram_text)
