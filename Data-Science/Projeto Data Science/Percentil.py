import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

dados = pd.read_excel("Análise De Dados.xlsx", nrows=10)
dados.columns = dados.columns.str.strip()

avaliacoes = pd.to_numeric(dados["AVALIAÇÃO (X)"], errors="coerce").dropna()
qtdReviews = pd.to_numeric(dados["QUANTIDADE DE REVIEWS (Y)"], errors="coerce").dropna()

percentis = np.arange(0, 101, 10)  # com intervalo de 10%
valores_y = np.percentile(qtdReviews, percentis)

plt.figure(figsize=(10, 6))
plt.plot(percentis, valores_y, marker='o', linestyle='-', color='blue', label='Quantidade de Reviews (Y)')
plt.title("Gráfico de Percentis - Quantidade de Reviews")
plt.xlabel("Percentil (%)")
plt.ylabel("Quantidade de Reviews")
plt.grid(True, which="both", ls="--", alpha=0.7)
plt.legend()
plt.ylim(0, max(valores_y) * 1.1)  # limite y com 10% de margem

# colocando numero nos pontinhos
for i, txt in enumerate(valores_y):
    plt.text(percentis[i], valores_y[i], f'{int(txt)}', ha='right' if percentis[i] > 50 else 'left')

plt.show()