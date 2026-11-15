import time
from gpt2_module import PretrainedModelGenerator


def run_gpt2_tests():
    print("=== INITIALISATION DU TESTER GPT-2 ===")
    # Initialisation de ton générateur (distilgpt2 pour la vitesse)
    generator = PretrainedModelGenerator(model_name="distilgpt2")

    # Définition de quelques prompts de test variés
    prompts = [
        "Artificial intelligence in medicine will",
        "Once upon a time in a distant galaxy,",
        "The Moroccan economy relies heavily on",
    ]

    for i, prompt in enumerate(prompts, 1):
        print(f"\n--------------------------------------------------")
        print(f"TEST PROMPT #{i} : '{prompt}'")
        print(f"--------------------------------------------------")

        # --- Test 1 : Température basse (Factuel / Prévisible) ---
        print("\n [1] Température basse (0.2) - Style rigide/répétitif :")
        start = time.perf_counter()
        res_cold = generator.generate(
            prompt, max_new_tokens=30, temperature=0.2, top_k=50, top_p=0.9
        )
        print(f"-> {res_cold} (en {round(time.perf_counter() - start, 2)}s)")

        # --- Test 2 : Température équilibrée (Naturel / Cohérent) ---
        print("\n [2] Température équilibrée (0.7) - Style naturel (Recommandé) :")
        start = time.perf_counter()
        res_balanced = generator.generate(
            prompt, max_new_tokens=30, temperature=0.7, top_k=50, top_p=0.9
        )
        print(f"-> {res_balanced} (en {round(time.perf_counter() - start, 2)}s)")

        # --- Test 3 : Température élevée (Créatif / Risqué) ---
        print("\n [3] Température élevée (1.2) - Style créatif / imprévisible :")
        start = time.perf_counter()
        res_creative = generator.generate(
            prompt, max_new_tokens=30, temperature=1.2, top_k=50, top_p=0.95
        )
        print(f"-> {res_creative} (en {round(time.perf_counter() - start, 2)}s)")

    # --- Test 4 : Test de robustesse (Prompt vide) ---
    print("\n--------------------------------------------------")
    print("TEST DE ROBUSTESSE (Prompt vide ou espaces)")
    print("--------------------------------------------------")
    empty_res = generator.generate("   ", max_new_tokens=20)
    print(f"Résultat pour prompt vide : '{empty_res}'")


if __name__ == "__main__":
    run_gpt2_tests()
