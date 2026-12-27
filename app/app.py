import re

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = "MikeMike1212/bertimbau-sentimento-ptbr"
MAX_LEN = 64
EMOJI = {"positivo": "😊", "neutro": "😐", "negativo": "😠"}
EXEMPLOS = {
    "positivo": "Que final lindo, amei a emoção do #MasterChefBR!",
    "neutro": "Hoje tem final do #MasterChefBR às 22h",
    "negativo": "Que programa chato, não aguento mais esse apresentador",
}


def limpar_texto(texto: str) -> str:
    """Mesma limpeza usada no treino (src/data.py)."""
    texto = re.sub(r"https?://\S+", "http", texto)
    texto = re.sub(r"@\w+", "@usuario", texto)
    return re.sub(r"\s+", " ", texto).strip()


@st.cache_resource(show_spinner="Carregando o modelo (na primeira vez pode levar alguns minutos)...")
def carregar():
    tokenizador = AutoTokenizer.from_pretrained(REPO)
    modelo = AutoModelForSequenceClassification.from_pretrained(REPO)
    modelo.eval()
    return tokenizador, modelo


def prever(texto: str) -> dict:
    tokenizador, modelo = carregar()
    entrada = tokenizador(limpar_texto(texto), return_tensors="pt",
                          truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        logits = modelo(**entrada).logits
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    return {modelo.config.id2label[i]: p for i, p in enumerate(probs)}


st.set_page_config(page_title="Sentimento em português", page_icon="💬")
st.title("Análise de sentimento em português")
st.caption("BERTimbau com fine-tuning em tweets sobre programas de TV. "
           "Classifica o texto como positivo, neutro ou negativo.")

st.session_state.setdefault("texto", "")
colunas = st.columns(len(EXEMPLOS))
for coluna, (nome, exemplo) in zip(colunas, EXEMPLOS.items()):
    if coluna.button(f"Exemplo {nome}"):
        st.session_state["texto"] = exemplo

texto = st.text_area("Escreva um texto em português", key="texto",
                     height=110, max_chars=500)

if st.button("Analisar sentimento", type="primary"):
    if not texto.strip():
        st.warning("Escreva um texto para analisar.")
    else:
        probs = prever(texto)
        melhor = max(probs, key=probs.get)
        st.subheader(f"{EMOJI.get(melhor, '')} {melhor.capitalize()}")
        st.bar_chart(pd.Series(probs, name="pontuação"))
        st.caption(" · ".join(f"{k}: {v:.0%}" for k, v in probs.items())
                   + ". São as saídas do modelo, não probabilidades calibradas.")
        if probs[melhor] < 0.5:
            st.info("O modelo está em dúvida: nenhuma classe passou de 50%. "
                    "Isso é comum em textos neutros ou ambíguos.")

with st.expander("Sobre o modelo e suas limitações"):
    st.markdown(
        "- **Modelo:** [BERTimbau](https://huggingface.co/neuralmind/bert-base-portuguese-cased) "
        "com fine-tuning em 1.839 tweets sobre programas de TV.\n"
        "- **Resultado no teste:** F1 macro de 0,716 ± 0,004 (5 sementes), "
        "contra 0,583 do baseline TF-IDF + regressão logística.\n"
        "- **Limitações:** foi treinado só com tweets de TV, então o desempenho em outros "
        "tipos de texto não foi medido. A classe neutra é a mais difícil (F1 de cerca de 0,61).\n"
        "- **Links:** [modelo no Hugging Face](https://huggingface.co/MikeMike1212/bertimbau-sentimento-ptbr) · "
        "[código no GitHub](https://github.com/MaykonWendel/analise-sentimento-ptbr)"
    )