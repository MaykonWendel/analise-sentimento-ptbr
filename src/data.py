from pathlib import Path
import re

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PASTA_RAW = RAIZ / "data" / "raw"

# Versão fixa do dataset no Hugging Face (garante reprodutibilidade)
REVISAO = "30c9cc0214c3d4d6506c782221260955c474b1b8"
BASE_URL = ("https://huggingface.co/datasets/tyqiangz/multilingual-sentiments/"
            f"resolve/{REVISAO}/portuguese/multilingual-sentiments-")
SPLITS = ["train", "validation", "test"]

# Confirmar lendo exemplos no notebook de EDA
ROTULOS = {0: "positivo", 1: "neutro", 2: "negativo"}


def carregar_dados() -> dict[str, pd.DataFrame]:
    """Baixa (uma vez) e devolve os três splits."""
    PASTA_RAW.mkdir(parents=True, exist_ok=True)
    dados = {}
    for s in SPLITS:
        caminho = PASTA_RAW / f"{s}.parquet"
        if not caminho.exists():
            pd.read_parquet(f"{BASE_URL}{s}.parquet").to_parquet(caminho)
        dados[s] = pd.read_parquet(caminho)
    return dados


def limpar_texto(texto: str) -> str:
    """Normaliza o que é ruído em tweets: links e menções."""
    texto = re.sub(r"https?://\S+", "http", texto)
    texto = re.sub(r"@\w+", "@usuario", texto)
    return re.sub(r"\s+", " ", texto).strip()