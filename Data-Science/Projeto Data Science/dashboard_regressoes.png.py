import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from scipy.optimize import curve_fit

# ---------------------------
# 1) Carregamento e limpeza
# ---------------------------
file_name = "Análise de Dados.xlsx"   # verifique nome do arquivo na pasta do script
dados = pd.read_excel(file_name)

# Padroniza nomes
dados.columns = dados.columns.str.strip().str.upper()

# Detecta colunas (ajuste caso os nomes sejam diferentes)
possiveis_avaliacoes = [c for c in dados.columns if "AVALIA" in c]
possiveis_reviews = [c for c in dados.columns if "REVIEW" in c or "QUANTIDADE" in c]

if not possiveis_avaliacoes or not possiveis_reviews:
    raise ValueError("Não foram encontradas colunas com 'AVALIA' e 'REVIEW/QUANTIDADE'. Verifique os cabeçalhos do Excel.")

col_av = possiveis_avaliacoes[0]
col_rev = possiveis_reviews[0]

# Converter para numérico e remover linhas com NaN nas duas colunas (juntas)
dados[col_av] = pd.to_numeric(dados[col_av], errors="coerce")
dados[col_rev] = pd.to_numeric(dados[col_rev], errors="coerce")
dados = dados.dropna(subset=[col_av, col_rev])

# Extração
avaliacoes = dados[col_av].copy()
qtdReviews = dados[col_rev].copy()

# ---------------------------
# 2) Detecta inversão (se houver)
# ---------------------------
# Se a "avaliação" tem valores muito grandes (>10) assumimos inversão e corrigimos
if avaliacoes.max() > 10:
    print("⚠️ Detectada possível inversão de colunas — invertendo internamente...")
    avaliacoes, qtdReviews = qtdReviews.copy(), avaliacoes.copy()
    col_av, col_rev = col_rev, col_av

# Garante que avaliações fiquem entre 0 e 5 (filtra e realinha índices)
mask_valid = (avaliacoes >= 0) & (avaliacoes <= 5)
avaliacoes = avaliacoes.loc[mask_valid]
qtdReviews = qtdReviews.loc[mask_valid]

# Se ficou vazio, avisa
if len(avaliacoes) == 0:
    raise ValueError("Não há valores válidos de AVALIAÇÃO no intervalo 0-5 após limpeza.")

# ---------------------------
# 3) Regressões
# ---------------------------
# Linear
X = avaliacoes.values.reshape(-1, 1)
Y = qtdReviews.values
lin = LinearRegression().fit(X, Y)
Y_lin = lin.predict(X)

# Ordena para linhas suaves
order = np.argsort(avaliacoes.values)
x_sorted = avaliacoes.values[order]
y_lin_sorted = Y_lin[order]

# Exponencial (não-linear)
def expo(x, a, b, c):
    return a * np.exp(b * x) + c

try:
    params, _ = curve_fit(expo, avaliacoes.values, qtdReviews.values, p0=[1, 0.1, 1], maxfev=20000)
    y_exp = expo(avaliacoes.values, *params)
    y_exp_sorted = y_exp[order]
    exp_ok = True
except Exception:
    params = None
    y_exp = np.full_like(Y, np.nan)
    y_exp_sorted = np.full_like(x_sorted, np.nan)
    exp_ok = False

# Métricas
r2_lin = r2_score(Y, Y_lin)
rmse_lin = np.sqrt(mean_squared_error(Y, Y_lin))
r2_exp = r2_score(Y, y_exp) if exp_ok else np.nan
rmse_exp = np.sqrt(mean_squared_error(Y, y_exp)) if exp_ok else np.nan

print(f"Linear: R2={r2_lin:.4f} RMSE={rmse_lin:.4f}")
if exp_ok:
    print(f"Exponencial: R2={r2_exp:.4f} RMSE={rmse_exp:.4f}")
else:
    print("Ajuste exponencial falhou ou não convergiu.")

# ---------------------------
# 4) Curva de Gauss (para histogram)
# ---------------------------
mu = np.mean(qtdReviews)
sigma = np.std(qtdReviews)
xg = np.linspace(qtdReviews.min(), qtdReviews.max(), 200)
yg = norm.pdf(xg, mu, sigma)  # densidade (usamos density=True no hist)

# ---------------------------
# 5) Plot: Scatter + Histogram com Gauss
# ---------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={'width_ratios':[2,1]})

ax1 = axes[0]
# Scatter com ajustes (linear e exponencial)
ax1.scatter(avaliacoes, qtdReviews, color='black', label='Dados Originais', zorder=3)
ax1.plot(x_sorted, y_lin_sorted, color='blue', label=f'Linear (R²={r2_lin:.3f})', linewidth=2)
if exp_ok:
    ax1.plot(x_sorted, y_exp_sorted, color='red', linestyle='--', label=f'Exponencial (R²={r2_exp:.3f})', linewidth=2)
ax1.set_xlabel("Avaliação (X)")
ax1.set_ylabel("Quantidade de Reviews (Y)")
ax1.set_title("Regressões: Avaliação vs Reviews")
ax1.legend()
ax1.grid(alpha=0.3)

# Histograma dos Reviews com Curva de Gauss (densidade)
ax2 = axes[1]
counts, bins, patches = ax2.hist(qtdReviews, bins=15, density=True, alpha=0.6, edgecolor='k')
ax2.plot(xg, yg, color='green', linestyle=':', linewidth=2, label='Gauss (densidade)')
ax2.set_xlabel("Quantidade de Reviews (Y)")
ax2.set_title("Distribuição de Reviews")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
out_file = "dashboard_regressoes_corrigido.png"
plt.savefig(out_file, dpi=300)
plt.show()

print(f"\n✅ Salvo: {out_file}")
