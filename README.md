# Análise de sentimento em português: TF-IDF vs BERTimbau

Projeto de classificação de sentimento (positivo, neutro e negativo) em tweets em
português. Compara um baseline clássico (TF-IDF + regressão logística) com o
fine-tuning do BERTimbau, um modelo de linguagem pré-treinado em português.

🔗 **[Testar a demo](LINK_DO_APP)** · 🤗 **[Modelo no Hugging Face](https://huggingface.co/MikeMike1212/bertimbau-sentimento-ptbr)**

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MaykonWendel/analise-sentimento-ptbr/blob/main/notebooks/03_finetuning_bertimbau.ipynb)

## Resultados

F1 macro no conjunto de teste (870 tweets, classes balanceadas):

| Modelo | F1 macro | Acurácia |
|---|---|---|
| Chute (sempre a classe mais frequente) | 0,167 | 0,333 |
| TF-IDF + Regressão Logística | 0,583 (IC 95%: 0,551 a 0,616) | 0,584 |
| **BERTimbau (média de 5 sementes)** | **0,716 ± 0,004** | **0,715 ± 0,004** |

O ganho é de cerca de 13 pontos de F1 macro e é maior que a incerteza da amostra
de teste e a variação entre sementes.

F1 por classe (execução com semente 42):

| Classe | Baseline | BERTimbau |
|---|---|---|
| Positivo | 0,629 | 0,778 |
| Neutro | 0,510 | 0,610 |
| Negativo | 0,610 | 0,746 |

![Comparação](reports/figures/comparacao_modelos.png)
![Matriz de confusão do BERTimbau](reports/figures/bertimbau_confusao.png)

A classe **neutra** é a mais difícil nos dois modelos. No baseline, cerca de 76%
dos erros envolvem essa classe.

### Robustez: sem hashtags
Todos os tweets têm hashtag, e os programas de TV aparecem entre os termos mais
fortes do baseline. Removendo as hashtags, o F1 macro do baseline foi de 0,583
para 0,575 e o do BERTimbau (3 sementes) de 0,716 para 0,712. O desempenho não
depende delas.

## Dados
- Parte em português do dataset `tyqiangz/multilingual-sentiments` (Hugging Face,
  Apache 2.0), numa revisão fixa do repositório. Fonte indicada: `sentiBR_2017`.
- Tweets sobre programas de TV, 1.839 para treino, 324 para validação e 870 para
  teste. Classes perfeitamente balanceadas, sem duplicatas e sem sobreposição
  entre as divisões.
- Limpeza: links e menções viram marcadores genéricos. Hashtags são mantidas.

## Metodologia
1. **EDA** (`notebooks/01_eda.ipynb`): balanceamento, vazamento entre divisões,
   tamanho dos textos e leitura de exemplos para confirmar os rótulos.
2. **Baseline** (`notebooks/02_baseline.ipynb`): TF-IDF com regressão logística,
   hiperparâmetros escolhidos só na validação.
3. **Fine-tuning** (`notebooks/03_finetuning_bertimbau.ipynb`):
   `neuralmind/bert-base-portuguese-cased` (110 milhões de parâmetros), textos de
   até 64 tokens, taxa de aprendizado de 2e-5, batch de 16 e até 4 épocas,
   com o melhor ponto escolhido pelo F1 macro na validação. GPU T4 no Google Colab.
4. **Robustez**: 5 sementes e teste sem hashtags.
5. **Comparação** (`notebooks/04_comparacao.ipynb`).

O teste foi usado apenas para medir. Épocas, hiperparâmetros e sementes foram
definidos antes de olhá-lo.

## Limitações
- **Um único domínio:** tweets sobre programas de TV. O resultado não vale
  automaticamente para outros tipos de texto.
- **Poucos dados** (1.839 textos de treino). O intervalo de confiança do F1 no
  teste é de cerca de ±3 pontos.
- **Rótulos ambíguos**, principalmente na classe neutra, o que limita o
  desempenho de qualquer modelo.
- **Hiperparâmetros do BERTimbau não foram otimizados:** usei valores comuns da
  documentação do Hugging Face. O baseline teve uma busca simples na validação.
- A análise sem hashtags não remove nomes de participantes escritos no texto.

## Como reproduzir
```bash
git clone https://github.com/MaykonWendel/analise-sentimento-ptbr.git
cd analise-sentimento-ptbr
python -m venv .venv
.venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook              # notebooks 01, 02 e 04
```
O notebook 03 (fine-tuning) roda no Google Colab com GPU (botão acima).
Versões usadas no Colab: transformers [5.24.1], torch [2.14.1+cu130], datasets [5.0.1].

## Próximos passos
- Publicar o modelo no Hugging Face e uma demo interativa.
- Testar em outro domínio (por exemplo, avaliações de produtos).
- Otimizar os hiperparâmetros do BERTimbau.

## Autor
Maykon Wendel · [GitHub](https://github.com/MaykonWendel)