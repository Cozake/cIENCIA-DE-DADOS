import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

dados = pd.read_excel("Análise De Dados.xlsx", nrows=10)
dados.columns = dados.columns.str.strip()

avaliacoes = pd.to_numeric(dados["AVALIAÇÃO (X)"], errors="coerce").dropna()
qtdReviews = pd.to_numeric(dados["QUANTIDADE DE REVIEWS (Y)"], errors="coerce").dropna()

slope, intercept, r_value, p_value, std_err = linregress(avaliacoes, qtdReviews)

x_range = np.linspace(1, 5, 100)
y_pred = slope * x_range + intercept

plt.figure(figsize=(10, 6))
plt.scatter(avaliacoes, qtdReviews, color='red', label='Datapoints')
plt.plot(x_range, y_pred, color='blue', label='Regression')
plt.title("Relação entre Avaliações e Quantidade de Reviews")
plt.xlabel("Avaliação (X)")
plt.ylabel("Quantidade de Reviews (Y)")
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.7)
plt.yscale("log")
plt.xticks(np.arange(1, 6))  # range do 1 ao 5

plt.show()