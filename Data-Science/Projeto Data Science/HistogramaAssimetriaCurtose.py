import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

dados = pd.read_excel("Análise De Dados.xlsx", nrows=10)
dados.columns = dados.columns.str.strip()

avaliacoes = pd.to_numeric(dados["AVALIAÇÃO (X)"], errors="coerce").dropna()
avaliacoes = avaliacoes[(avaliacoes >= 0) & (avaliacoes <= 5)]
qtdReviews = pd.to_numeric(dados["QUANTIDADE DE REVIEWS (Y)"], errors="coerce").dropna()

skew_x = skew(avaliacoes)
skew_y = skew(qtdReviews)
kurt_x = kurtosis(avaliacoes)
kurt_y = kurtosis(qtdReviews)

# avaliações (x)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(avaliacoes, bins=[2.5, 3.5, 4.5], alpha=0.6, color="blue", edgecolor="black")
plt.title(f"Histograma de Avaliações (X)\nAssimetria: {skew_x:.2f} \nCurtose: {kurt_x:.2f}")
plt.xlabel("Avaliação")
plt.ylabel("Frequência")
plt.xticks([1, 2, 3, 4, 5])
plt.ylim(0, 10)

# qtd reviews (y)
plt.subplot(1, 2, 2)
plt.hist(qtdReviews, bins=5, alpha=0.6, color="green", edgecolor="black")
plt.title(f"Histograma de Quantidade de Reviews (Y)\nAssimetria: {skew_y:.2f} \nCurtose: {kurt_y:.2f}")
plt.xlabel("Quantidade de Reviews")
plt.ylabel("Frequência")
plt.ylim(0, 10)

plt.tight_layout()
plt.show()