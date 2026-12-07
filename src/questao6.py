import numpy as np


# Dataset D: amostras imobiliárias (N=6, d=2)
X_data = np.array([
    [5.0, 30.0],
    [7.0, 38.0],
    [9.0, 40.0],
    [3.5, 19.0],
    [8.0, 15.0],
    [2.0, 35.0]
], dtype=np.float64)
y_prices = np.array([2.5, 3.8, 4.2, 1.9, 4.5, 1.2], dtype=np.float64)


####################################################################
# PARTE E.1: SGD com mini-batches e passos de Robbins–Monro

def treinar_sgd(X, y, tamanho_lote, epocas, repeticoes, alpha_0, gamma, rng):
    n_amostras, n_parametros = X.shape
    lotes_por_epoca = n_amostras // tamanho_lote
    pesos = np.zeros((repeticoes, n_parametros))
    trajetorias = np.zeros((repeticoes, epocas + 1, n_parametros))

    t = 0
    for epoca in range(1, epocas + 1):
        for _ in range(lotes_por_epoca):
            indices = rng.integers(n_amostras, size=(repeticoes, tamanho_lote))
            X_lote = X[indices]
            residuos = np.einsum("rbi,ri->rb", X_lote, pesos) - y[indices]
            gradientes = np.mean(X_lote * residuos[:, :, None], axis=1)
            pesos -= (alpha_0 / (1 + gamma * t)) * gradientes
            t += 1
        trajetorias[:, epoca] = pesos

    return trajetorias


n_amostras = len(X_data)
X_pad = (X_data - np.mean(X_data, axis=0)) / np.std(X_data, axis=0, ddof=1)
X_sgd = np.column_stack([np.ones(n_amostras), X_pad])
w_ols = np.linalg.solve(X_sgd.T @ X_sgd, X_sgd.T @ y_prices)
perda_ols = 0.5 * np.mean((X_sgd @ w_ols - y_prices)**2)

epocas = 200
repeticoes = 20
trajetorias_sgd = {}
perdas_sgd = {}

print("Questão 6 (Parte E.1)")
print(f"Equações normais: w = {w_ols}, perda = {perda_ols:.6f}")
print(f"SGD: {epocas} épocas, {repeticoes} repetições, alpha_0=0.1, gamma=0.05")
print("Lote | Perda final média | Desvio padrão da perda | Distância média a w_OLS")
for tamanho_lote in (1, 2, 6):
    # Uma época sorteia seis índices com reposição.
    trajetorias = treinar_sgd(
        X_sgd, y_prices, tamanho_lote, epocas, repeticoes, 0.1, 0.05,
        np.random.default_rng(42),
    )
    perdas = 0.5 * np.mean((trajetorias @ X_sgd.T - y_prices)**2, axis=2)
    trajetorias_sgd[tamanho_lote] = trajetorias
    perdas_sgd[tamanho_lote] = perdas
    distancias = np.linalg.norm(trajetorias[:, -1] - w_ols, axis=1)
    perdas_finais = perdas[:, -1]
    print(
        f"{tamanho_lote:4d} | {perdas_finais.mean():17.6f} | "
        f"{perdas_finais.std(ddof=1):22.6f} | {distancias.mean():22.6f}"
    )
