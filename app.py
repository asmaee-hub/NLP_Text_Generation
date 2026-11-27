import sys
import asyncio
import time
import streamlit as st
from gpt2_module import PretrainedModelGenerator
from ngram_module import NGramModel, load_and_preprocess

# Correctif Windows / Python 3.13 pour éviter les erreurs de socket
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

st.set_page_config(
    page_title="Comparateur NLP : N-gram vs GPT-2",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def load_models():
    data = load_and_preprocess()
    train_data = data["train"]

    ngram = NGramModel(n=3)
    ngram.train(train_data)

    gpt2 = PretrainedModelGenerator(model_name="distilgpt2")
    return ngram, gpt2

with st.spinner("Chargement des modèles N-gram et GPT-2 en cours... ⏳"):
    ngram_model, gpt2_generator = load_models()

st.title("🤖 Comparateur de Génération de Texte : N-gram vs GPT-2")
st.markdown("Comparaison en temps réel entre un modèle statistique (**Trigramme**) et un modèle Transformer (**DistilGPT-2**).")

# Barre latérale de configuration
st.sidebar.header("⚙️ Paramètres")
prompt_input = st.sidebar.text_area(
    "Prompt de départ",
    value="The future of artificial intelligence is",
    height=100
)

temperature = st.sidebar.slider(
    "Température (Créativité)",
    min_value=0.1, max_value=1.5, value=0.7, step=0.1
)

max_tokens = st.sidebar.slider(
    "Nombre maximum de tokens",
    min_value=10, max_value=100, value=30, step=5
)

if st.sidebar.button("Lancer la Comparaison 🚀", type="primary"):
    if not prompt_input.strip():
        st.warning("Veuillez entrer un prompt valide.")
    else:
        col1, col2 = st.columns(2)

        # Génération 1 : Modèle N-gramme
        with col1:
            st.subheader("📊 Modèle Baseline (N-gramme)")
            start_ngram = time.perf_counter()
            try:
                ngram_output = ngram_model.generate(
                    prompt=prompt_input,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature)
                )
                ngram_time = time.perf_counter() - start_ngram
                st.caption(f"⏱️ Temps de génération : {ngram_time:.4f} s")
                st.info(ngram_output)
            except Exception as e:
                st.error(f"Erreur N-gramme : {e}")

        # Génération 2 : Modèle GPT-2
        with col2:
            st.subheader("🧠 Modèle Avancé (GPT-2)")
            start_gpt2 = time.perf_counter()
            try:
                gpt2_output = gpt2_generator.generate(
                    prompt=prompt_input,
                    max_new_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_k=50,
                    top_p=0.9
                )
                gpt2_time = time.perf_counter() - start_gpt2
                st.caption(f"⏱️ Temps de génération : {gpt2_time:.2f} s")
                st.success(gpt2_output)
            except Exception as e:
                st.error(f"Erreur GPT-2 : {e}")
else:
    st.info("👈 Configure ton prompt et tes paramètres à gauche, puis clique sur **Lancer la Comparaison**.")
    