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


####################################################################
# PARTE E.2: métodos na quadrática mal condicionada

def registrar_trajetoria(w_inicial, atualizar, tolerancia, limite=10_000):
    w = w_inicial.copy()
    pontos = [w]
    for t in range(1, limite + 1):
        w = atualizar(w, t)
        pontos.append(w)
        if np.linalg.norm(w) < tolerancia:
            return np.array(pontos)
    raise RuntimeError(f"Não atingiu a tolerância em {limite} iterações.")


def passo_momento(H, alpha, beta, antecipar):
    v = np.zeros(H.shape[0])

    def atualizar(w, _):
        nonlocal v
        ponto = w - beta * v if antecipar else w
        v = beta * v + alpha * (H @ ponto)
        return w - v

    return atualizar


def passo_adam(H, alpha, beta_1, beta_2, epsilon):
    m = np.zeros(H.shape[0])
    v = np.zeros(H.shape[0])

    def atualizar(w, t):
        nonlocal m, v
        g = H @ w
        m = beta_1 * m + (1 - beta_1) * g
        v = beta_2 * v + (1 - beta_2) * g**2
        m_corrigido = m / (1 - beta_1**t)
        v_corrigido = v / (1 - beta_2**t)
        return w - alpha * m_corrigido / (np.sqrt(v_corrigido) + epsilon)

    return atualizar


H_quadratica = np.diag([100.0, 1.0])
w_inicial = np.array([10.0, 10.0])
tolerancia = 1e-6
autovalores = np.linalg.eigvalsh(H_quadratica)
alpha_gd = 2 / (autovalores[-1] + autovalores[0])


def passo_gd(w, _):
    return w - alpha_gd * (H_quadratica @ w)


metodos = {
    "GD": passo_gd,
    "Polyak": passo_momento(H_quadratica, 0.01, 0.9, antecipar=False),
    "Nesterov": passo_momento(H_quadratica, 0.01, 0.9, antecipar=True),
    "Adam": passo_adam(H_quadratica, 0.1, 0.9, 0.999, 1e-8),
}
trajetorias_quadratica = {}

print("\nQuestão 6 (Parte E.2)")
print(f"Tolerância: ||w||_2 < {tolerancia:g}")
print("Método   | Iterações | Norma final | Trocas de sinal (w1, w2)")
for nome, metodo in metodos.items():
    pontos = registrar_trajetoria(w_inicial, metodo, tolerancia)
    trajetorias_quadratica[nome] = pontos
    trocas = []
    for coordenada in pontos.T:
        sinais = np.sign(coordenada[coordenada != 0])
        trocas.append(np.count_nonzero(sinais[1:] != sinais[:-1]))
    print(
        f"{nome:8s} | {len(pontos) - 1:9d} | "
        f"{np.linalg.norm(pontos[-1]):11.3e} | {tuple(map(int, trocas))}"
    )


####################################################################
# PARTE E.3: Newton exato

def passo_newton(w, _):
    return w - np.linalg.solve(H_quadratica, H_quadratica @ w)


trajetoria_newton = registrar_trajetoria(w_inicial, passo_newton, tolerancia)
trajetorias_quadratica["Newton"] = trajetoria_newton

print("\nQuestão 6 (Parte E.3)")
for nome in ("Adam", "Newton"):
    pontos = trajetorias_quadratica[nome]
    print(f"{nome:6s}: {len(pontos) - 1} iterações, w final = {pontos[-1]}")
