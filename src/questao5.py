import matplotlib.pyplot as plt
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
c_labels = np.array([0, 0, 1, 0, 1, 0], dtype=np.int64)


####################################################################
# PARTES A e B: Lema da Descida, dinâmica espectral e taxa de Chebyshev (OLS)

n_amostras = len(X_data)
X_bruta = np.column_stack([np.ones(n_amostras), X_data])
H_bruta = 2.0 * (X_bruta.T @ X_bruta)
autovalores_bruta, Q_bruta = np.linalg.eigh(H_bruta)
kappa_bruta = float(autovalores_bruta[-1] / autovalores_bruta[0])
alpha_ols_bruta = 2.0 / (autovalores_bruta[0] + autovalores_bruta[-1])
rho_bruta = (kappa_bruta - 1.0) / (kappa_bruta + 1.0)

media = np.mean(X_data, axis=0)
desvio_ddof1 = np.std(X_data, axis=0, ddof=1)
desvio_ddof0 = np.std(X_data, axis=0, ddof=0)
X_pad_1 = np.column_stack([np.ones(n_amostras), (X_data - media) / desvio_ddof1])
X_pad_0 = np.column_stack([np.ones(n_amostras), (X_data - media) / desvio_ddof0])

H_pad_1 = 2.0 * (X_pad_1.T @ X_pad_1)
H_pad_0 = 2.0 * (X_pad_0.T @ X_pad_0)
autovalores_pad_1, Q_pad_1 = np.linalg.eigh(H_pad_1)
autovalores_pad_0 = np.linalg.eigvalsh(H_pad_0)
kappa_pad_1 = float(autovalores_pad_1[-1] / autovalores_pad_1[0])
kappa_pad_0 = float(autovalores_pad_0[-1] / autovalores_pad_0[0])
alpha_ols_pad = 2.0 / (autovalores_pad_1[0] + autovalores_pad_1[-1])
rho_pad_1 = (kappa_pad_1 - 1.0) / (kappa_pad_1 + 1.0)


def executar_gd_ols(X, y, alpha, n_iteracoes):
    """Executa descida do gradiente para a soma dos resíduos quadráticos."""
    w = np.zeros(X.shape[1])
    perdas = [float(np.sum((X @ w - y) ** 2))]
    trajetoria = [w.copy()]
    for _ in range(n_iteracoes):
        gradiente = 2.0 * (X.T @ (X @ w - y))
        w = w - alpha * gradiente
        perdas.append(float(np.sum((X @ w - y) ** 2)))
        trajetoria.append(w.copy())
    return w, np.array(perdas), np.array(trajetoria)


# Verificação do Lema da Descida com passo 1/L (Parte A.4)
L_ols_pad = float(autovalores_pad_1[-1])
w0_ols = np.zeros(X_pad_1.shape[1])
g0_ols = 2.0 * (X_pad_1.T @ (X_pad_1 @ w0_ols - y_prices))
f0_ols = float(np.sum((X_pad_1 @ w0_ols - y_prices) ** 2))
w1_lema = w0_ols - (1.0 / L_ols_pad) * g0_ols
f1_lema = float(np.sum((X_pad_1 @ w1_lema - y_prices) ** 2))
assert f1_lema <= f0_ols - (0.5 / L_ols_pad) * float(np.dot(g0_ols, g0_ols)) + 1e-12

# Comparação OLS: 2000 iterações com passo ótimo de Chebyshev (Partes B e C)
w_ols_bruta_exato = np.linalg.lstsq(X_bruta, y_prices, rcond=None)[0]
w_ols_pad_exato = np.linalg.lstsq(X_pad_1, y_prices, rcond=None)[0]
perda_ols_otima = float(np.sum((X_bruta @ w_ols_bruta_exato - y_prices) ** 2))

n_iteracoes_q5 = 2000
w_ols_bruta, perdas_ols_bruta, traj_ols_bruta = executar_gd_ols(
    X_bruta, y_prices, alpha_ols_bruta, n_iteracoes_q5
)
w_ols_pad, perdas_ols_pad, traj_ols_pad = executar_gd_ols(
    X_pad_1, y_prices, alpha_ols_pad, n_iteracoes_q5
)

# Verificação do desacoplamento modal (Parte B.2) e da cota de Chebyshev (Parte B.4)
k_teste = 10
e0_pad = w0_ols - w_ols_pad_exato
ek_modal_pad = Q_pad_1 @ (((1.0 - alpha_ols_pad * autovalores_pad_1) ** k_teste) * (Q_pad_1.T @ e0_pad))
np.testing.assert_allclose(traj_ols_pad[k_teste] - w_ols_pad_exato, ek_modal_pad, atol=1e-12, rtol=0)

passos_k = np.arange(n_iteracoes_q5 + 1)
cota_chebyshev_bruta = (rho_bruta ** (2 * passos_k)) * (perdas_ols_bruta[0] - perda_ols_otima)
cota_chebyshev_pad = (rho_pad_1 ** (2 * passos_k)) * (perdas_ols_pad[0] - perda_ols_otima)
assert np.all(perdas_ols_bruta - perda_ols_otima <= cota_chebyshev_bruta + 1e-10)
assert np.all(perdas_ols_pad - perda_ols_otima <= cota_chebyshev_pad + 1e-12)

print("Questão 5 (Partes A e B — Dinâmica espectral e Chebyshev no OLS)")
print(f"Autovalores de 2 X^T X (bruto)           : {np.round(autovalores_bruta, 4)}")
print(f"Passo ótimo alpha* (bruto vs ddof=1)     : {alpha_ols_bruta:.6e} vs {alpha_ols_pad:.6f}")
print(f"Taxa de contração rho* (bruto vs ddof=1) : {rho_bruta:.6f} vs {rho_pad_1:.6f}")
print(f"Perda OLS ótima f*                       : {perda_ols_otima:.6f}")
print(f"Perda OLS GD bruta ({n_iteracoes_q5} it.)          : {perdas_ols_bruta[-1]:.6f}")
print(f"Perda OLS GD Z-score ({n_iteracoes_q5} it.)        : {perdas_ols_pad[-1]:.6f}")


####################################################################
# PARTE C: correlação de Pearson, condicionamento e equivalência com PGD (Jacobi)

X_c = X_data - media
y_c = y_prices - np.mean(y_prices)
H_media = (X_c.T @ X_c) / n_amostras
D_jacobi = np.diag(desvio_ddof0 ** 2)
D_inv_sqrt = np.diag(1.0 / desvio_ddof0)
D_inv = np.diag(1.0 / (desvio_ddof0 ** 2))
H_tilde = D_inv_sqrt @ H_media @ D_inv_sqrt
R_pearson = np.corrcoef(X_data, rowvar=False)
r_pearson = float(R_pearson[0, 1])

np.testing.assert_allclose(H_tilde, R_pearson, atol=1e-14, rtol=0)
np.testing.assert_allclose(np.diag(H_tilde), np.ones(X_data.shape[1]), atol=1e-14, rtol=0)
np.testing.assert_allclose(kappa_pad_0, (1.0 + abs(r_pearson)) / (1.0 - abs(r_pearson)), atol=1e-12, rtol=0)
np.testing.assert_allclose(kappa_pad_1, n_amostras / ((n_amostras - 1) * (1.0 - abs(r_pearson))), atol=1e-12, rtol=0)

# Verificação numérica da equivalência algébrica GD em X_tilde <-> PGD com M = D
X_c_pad = X_c @ D_inv_sqrt
alpha_pgd = 0.5
w_tilde_gd = np.zeros(X_data.shape[1])
w_pgd = np.zeros(X_data.shape[1])
for _ in range(50):
    grad_tilde = (X_c_pad.T @ (X_c_pad @ w_tilde_gd - y_c)) / n_amostras
    w_tilde_gd = w_tilde_gd - alpha_pgd * grad_tilde
    grad_orig = (X_c.T @ (X_c @ w_pgd - y_c)) / n_amostras
    w_pgd = w_pgd - alpha_pgd * (D_inv @ grad_orig)
    np.testing.assert_allclose(w_pgd, D_inv_sqrt @ w_tilde_gd, atol=1e-13, rtol=0)

print("\nQuestão 5 (Parte C — Pré-condicionamento Z-score e PGD de Jacobi)")
print(f"Correlação de Pearson r(x1, x2)          : {r_pearson:.6f}")
print(f"Número de condição bruto kappa(2 X^T X)  : {kappa_bruta:.4f}")
print(f"Número de condição Z-score (ddof=0)      : {kappa_pad_0:.4f}")
print(f"Número de condição Z-score (ddof=1)      : {kappa_pad_1:.4f}")
print(f"||w_PGD - D^(-1/2) w_tilde_GD||_2        : {np.linalg.norm(w_pgd - D_inv_sqrt @ w_tilde_gd):.2e}")


####################################################################
# PARTE D: regressão logística regularizada (GD em NumPy puro e estrita convexidade)

def sigmoide(z):
    """Função sigmoide numericamente estável."""
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clip >= 0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


def perda_logistica(w, X, c, lambda_reg=0.1):
    """Entropia cruzada binária com regularização L2 (lambda * ||w||_2^2)."""
    p = np.clip(sigmoide(X @ w), 1e-15, 1.0 - 1e-15)
    ce = -np.mean(c * np.log(p) + (1.0 - c) * np.log(1.0 - p))
    return float(ce + lambda_reg * np.dot(w, w))


def gradiente_logistico(w, X, c, lambda_reg=0.1):
    """Gradiente (1/N) X^T (y_hat - c) + 2 * lambda * w."""
    p = sigmoide(X @ w)
    return (X.T @ (p - c)) / len(c) + 2.0 * lambda_reg * w


def hessiana_logistica(w, X, lambda_reg=0.1):
    """Hessiana (1/N) X^T S X + 2 * lambda * I."""
    p = sigmoide(X @ w)
    s = p * (1.0 - p)
    return ((X.T * s) @ X) / len(X) + 2.0 * lambda_reg * np.eye(X.shape[1])


def executar_gd_logistica(X, c, lambda_reg, n_iteracoes):
    """Executa GD com passo 1/L_lip na regressão logística regularizada."""
    L_lip = 0.25 * float(np.max(np.linalg.eigvalsh((X.T @ X) / len(X)))) + 2.0 * lambda_reg
    alpha = 1.0 / L_lip
    w = np.zeros(X.shape[1])
    perdas = [perda_logistica(w, X, c, lambda_reg)]
    for _ in range(n_iteracoes):
        w = w - alpha * gradiente_logistico(w, X, c, lambda_reg)
        perdas.append(perda_logistica(w, X, c, lambda_reg))
    return w, np.array(perdas), L_lip


lambda_log = 0.1
w_log_bruta, perdas_log_bruta, L_log_bruta = executar_gd_logistica(
    X_bruta, c_labels, lambda_log, n_iteracoes_q5
)
w_log_pad, perdas_log_pad, L_log_pad = executar_gd_logistica(
    X_pad_1, c_labels, lambda_log, n_iteracoes_q5
)

probabilidades = sigmoide(X_pad_1 @ w_log_pad)
predicoes = (probabilidades >= 0.5).astype(int)
acuracia = float(np.mean(predicoes == c_labels))
assert acuracia == 1.0, f"Acurácia inesperada na regressão logística: {acuracia}"

# Verificação da cota espectral da Hessiana (Parte D.3) e validação cruzada via Newton
s_otimo = probabilidades * (1.0 - probabilidades)
autovalores_hess_log = np.linalg.eigvalsh(hessiana_logistica(w_log_pad, X_pad_1, lambda_log))
assert np.all(s_otimo > 0.0)
assert autovalores_hess_log[0] >= 2.0 * lambda_log - 1e-12

w_newton = np.zeros(X_pad_1.shape[1])
iteracoes_newton = 0
for iteracao in range(15):
    g_newton = gradiente_logistico(w_newton, X_pad_1, c_labels, lambda_log)
    if np.linalg.norm(g_newton) < 1e-12:
        iteracoes_newton = iteracao
        break
    H_newton = hessiana_logistica(w_newton, X_pad_1, lambda_log)
    w_newton = w_newton - np.linalg.solve(H_newton, g_newton)
    iteracoes_newton = iteracao + 1

np.testing.assert_allclose(w_log_pad, w_newton, atol=1e-10, rtol=0)
np.testing.assert_allclose(
    gradiente_logistico(w_newton, X_pad_1, c_labels, lambda_log),
    0.0,
    atol=1e-12,
    rtol=0,
)

print("\nQuestão 5 (Parte D — Regressão logística regularizada)")
print(f"Perda logística bruta ({n_iteracoes_q5} it.)   : {perdas_log_bruta[-1]:.6f} (L={L_log_bruta:.4f})")
print(f"Perda logística Z-score ({n_iteracoes_q5} it.) : {perdas_log_pad[-1]:.6f} (L={L_log_pad:.4f})")
print(f"Autovalores da Hessiana em w_hat   : {np.round(autovalores_hess_log, 4)} (cota 2*lambda={2*lambda_log:.2f})")
print(f"w_hat GD (Z-score ddof=1)          : {w_log_pad}")
print(f"w_hat Newton ({iteracoes_newton} iterações)        : {w_newton}")
print(f"||w_GD - w_Newton||_2              : {np.linalg.norm(w_log_pad - w_newton):.2e}")
print(f"Probabilidades estimadas           : {np.round(probabilidades, 4)}")
print(f"Classes previstas                  : {predicoes} (acurácia = {acuracia * 100:.1f}%)")

# Comparação de convergência (2000 iterações): OLS (com cota de Chebyshev) e Regressão Logística
fig, (ax_ols, ax_log) = plt.subplots(1, 2, figsize=(11, 4))
ax_ols.semilogy(
    np.maximum(perdas_ols_bruta - perda_ols_otima, 1e-16),
    label=f"Dados brutos (kappa={kappa_bruta:.0f})",
)
ax_ols.semilogy(
    np.maximum(cota_chebyshev_bruta, 1e-16),
    linestyle="--",
    alpha=0.7,
    label="Cota Chebyshev (bruto)",
)
ax_ols.semilogy(
    np.maximum(perdas_ols_pad - perda_ols_otima, 1e-16),
    label=f"Z-score ddof=1 (kappa={kappa_pad_1:.2f})",
)
ax_ols.set(xlim=(0, n_iteracoes_q5), xlabel="Iteração", ylabel="Subotimalidade f(w_k) - f*")
ax_ols.legend()

ax_log.plot(perdas_log_bruta, label="Dados brutos")
ax_log.plot(perdas_log_pad, label="Z-score ddof=1")
ax_log.set(xlim=(0, n_iteracoes_q5), xlabel="Iteração", ylabel="Perda logística regularizada")
ax_log.legend()
fig.tight_layout()
plt.show()
