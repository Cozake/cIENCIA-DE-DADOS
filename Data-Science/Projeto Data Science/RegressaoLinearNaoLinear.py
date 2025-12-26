import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis, norm
from sklearn.linear_model import LinearRegression
from scipy.optimize import curve_fit

dados = pd.read_excel("Análise De Dados.xlsx", nrows=10)
dados.columns = dados.columns.str.strip()

avaliacoes = pd.to_numeric(dados["AVALIAÇÃO (X)"], errors="coerce").dropna()
avaliacoes = avaliacoes[(avaliacoes >= 0) & (avaliacoes <= 5)]
qtdReviews = pd.to_numeric(dados["QUANTIDADE DE REVIEWS (Y)"], errors="coerce").dropna()

skew_x = skew(avaliacoes)
skew_y = skew(qtdReviews)
kurt_x = kurtosis(avaliacoes)
kurt_y = kurtosis(qtdReviews)

X = avaliacoes.values.reshape(-1, 1)
Y = qtdReviews.values
linear_model = LinearRegression()
linear_model.fit(X, Y)
y_linear_pred = linear_model.predict(X)


def func(x, a, b, c):
    return a * np.exp(b * x) + c

params, _ = curve_fit(func, avaliacoes, qtdReviews, p0=[1, 0.1, 1])
y_non_linear_pred = func(avaliacoes, *params)

def curva_gauss_y(data_y, num_points=100):
    mu = np.mean(data_y)
    sigma = np.std(data_y)
    x = np.linspace(mu - 3*sigma, mu + 3*sigma, num_points)
    y = norm.pdf(x, mu, sigma)
    y_scaled = y * max(data_y) / max(y)
    return x, y_scaled

x_gauss_reviews, y_gauss_reviews = curva_gauss_y(qtdReviews)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(avaliacoes, qtdReviews, color="black", label="Dados Originais")
plt.plot(avaliacoes, y_linear_pred, color="blue", label="Regressão Linear")
plt.plot(np.linspace(min(avaliacoes), max(avaliacoes), 100), y_gauss_reviews,
         color="green", linestyle="dotted", label="Curva de Gauss (Reviews)")
plt.title("Regressão Linear\nAvaliações (X) vs Reviews (Y)")
plt.xlabel("Avaliação (X)")
plt.ylabel("Quantidade de Reviews (Y)")
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(avaliacoes, qtdReviews, color="black", label="Dados Originais")
plt.plot(avaliacoes, y_non_linear_pred, color="red", linestyle="dashed", label="Regressão Não Linear (Exponencial)")
plt.plot(np.linspace(min(avaliacoes), max(avaliacoes), 100), y_gauss_reviews,
         color="green", linestyle="dotted", label="Curva de Gauss (Reviews)")
plt.title("Regressão Não Linear\nAvaliações (X) vs Reviews (Y)")
plt.xlabel("Avaliação (X)")
plt.ylabel("Quantidade de Reviews (Y)")
plt.legend()

plt.tight_layout()
plt.show()
