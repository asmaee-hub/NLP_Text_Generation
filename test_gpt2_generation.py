from gpt2_module import PretrainedModelGenerator

print("Chargement de DistilGPT-2...")

generator = PretrainedModelGenerator(model_name="distilgpt2")

generator.load_model()

# TEST 1 : Prompt normal
print("\n===== TEST 1 : Prompt normal =====")

result = generator.generate("Artificial intelligence is", max_new_tokens=20)

print("Texte généré :", result)
assert isinstance(result, str) and len(result) > 0
print("TEST 1 RÉUSSI")


# TEST 2 : Prompt vide
print("\n===== TEST 2 : Prompt vide =====")

try:
    generator.generate("")
    raise AssertionError("Le prompt vide aurait dû être refusé.")
except ValueError as e:
    print("Erreur attendue :", e)
    print("TEST 2 RÉUSSI")


# TEST 3 : Prompt composé d'espaces
print("\n===== TEST 3 : Prompt avec espaces =====")

try:
    generator.generate("   ")
    raise AssertionError("Le prompt avec espaces aurait dû être refusé.")
except ValueError as e:
    print("Erreur attendue :", e)
    print("TEST 3 RÉUSSI")


# TEST 4 : Prompt très long
print("\n===== TEST 4 : Prompt très long =====")

long_prompt = "Artificial intelligence and machine learning " * 500

result = generator.generate(long_prompt, max_new_tokens=20)

print("Génération terminée.")
assert isinstance(result, str) and len(result) > 0
print("TEST 4 RÉUSSI")


print("\n===== TOUS LES TESTS SONT RÉUSSIS =====")
