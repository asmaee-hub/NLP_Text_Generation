
import re
from datasets import load_dataset


def clean_text(line):
    """Nettoyer et normaliser une ligne de texte."""
    line = line.lower()
    line = line.replace("@-@", "-")
    line = re.sub(r"[^a-z0-9\s.,!?;:'-]", " ", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def tokenize(text):
    """Transformer un texte en liste de tokens."""
    return re.findall(
        r"[a-z]+(?:'[a-z]+)?|[0-9]+|[.,!?;:]",
        text
    )


def preprocess_lines(lines):
    """Nettoyer et tokeniser plusieurs lignes."""
    tokenized_lines = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Ignorer les titres WikiText
        if line.startswith("=") and line.endswith("="):
            continue

        cleaned = clean_text(line)

        if cleaned:
            tokens = tokenize(cleaned)

            if tokens:
                tokenized_lines.append(tokens)

    return tokenized_lines


def load_and_preprocess():
    """Charger et prétraiter les trois divisions de WikiText-2."""

    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1"
    )

    processed_data = {}

    for split in ["train", "validation", "test"]:
        processed_data[split] = preprocess_lines(
            dataset[split]["text"]
        )

    return processed_data


def display_statistics(tokenized_lines):
    """Afficher les statistiques du corpus."""

    total_tokens = sum(
        len(line) for line in tokenized_lines
    )

    vocabulary = {
        token
        for line in tokenized_lines
        for token in line
    }

    print("Nombre de lignes :", len(tokenized_lines))
    print("Nombre de tokens :", total_tokens)
    print("Taille du vocabulaire :", len(vocabulary))


if __name__ == "__main__":

    data = load_and_preprocess()

    print("\n--- Statistiques du corpus ---")

    for split, lines in data.items():
        print(f"\n{split.upper()}")
        display_statistics(lines)
