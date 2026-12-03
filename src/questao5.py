import numpy as np
import matplotlib.pyplot as plt

# 1. Dataset D: Amostras imobiliá¡rias (N=6, d=2)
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

def zscore_standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0, ddof=1) # desvio-padrão amostral
    return (X - mu) / sigma, mu, sigma

# Função Sigmoide estável
def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

# Perda Logística (Cross-Entropy)
def loss_logistic(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.1) -> float:
    p = sigmoid(X @ w)
    eps = 1e-15
    p = np.clip(p, eps, 1.0 - eps)
    bce = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(bce + lam * np.sum(w ** 2))

# Gradiente da Perda Logítica: grad = (1/N) * X^T (p - y)
def grad_logistic(w: np.ndarray, X: np.ndarray, c: np.ndarray, lam: float = 0.1) -> np.ndarray:
    N = len(c)
    y_hat = sigmoid(X @ w)
    return (1.0 / N) * (X.T @ (y_hat - c)) + 2.0 * lam * w

# Hessiana da Perda LogÃ­stica: H = (1/N) * X^T S X, onde S = diag(p * (1 - p))
def hess_logistic(w: np.ndarray, X: np.ndarray, lam: float = 0.1) -> np.ndarray:
    p = sigmoid(X @ w)
    s = p * (1.0 - p)
    return (X.T * s) @ X / len(X) + 2.0 * lam * np.eye(X.shape[1])


def plot_history(
    history_1: list[float],
    history_2: list[float],
    label_1: str,
    label_2: str,
    title: str,
    save_path: str | None = None,
) -> None:
    _, ax = plt.subplots(figsize=(7, 4))

    ax.plot(history_1, label=label_1, linewidth=2)
    ax.plot(history_2, label=label_2, linewidth=2)

    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (log scale)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()



# Padronizando X para regressÃ£o logÃ­stica
X_design = np.column_stack([np.ones(len(X_data)), X_data])
X_norm, _, _ = zscore_standardize(X_data)
X_design_norm = np.column_stack([np.ones(len(X_norm)), X_norm])


####################################################################
# PARTE C

# $\mathbf{H} = 2\mathbf{X}^T\mathbf{X}$
H = 2 * (X_design.T @ X_design)
H_norm = 2 * (X_design_norm.T @ X_design_norm)

kappa = np.linalg.cond(H)
kappa_norm = np.linalg.cond(H_norm)

eigenval = np.linalg.eigvalsh(H)
eigenval_norm = np.linalg.eigvalsh(H_norm)

# chebyshev 𝛼∗= 2 / (𝜆max+𝜆min)
lr = 2 / (eigenval[-1] + eigenval[0])
lr_norm = 2 / (eigenval_norm[-1] + eigenval_norm[0])

# sem padronização
w = np.zeros(X_design.shape[1], dtype=np.float64)
history = []
for step in range(2000):
    res = X_design @ w - y_prices
    history.append(float(np.sum(res ** 2)))
    grad = 2.0 * (X_design.T @ res)
    w -= lr * grad

# com padronização
w_norm = np.zeros(X_design_norm.shape[1], dtype=np.float64)
history_norm = []
for step in range(2000):
    res_norm = X_design_norm @ w_norm - y_prices
    history_norm.append(float(np.sum(res_norm ** 2)))
    grad_norm = 2 * (X_design_norm.T @ res_norm)
    w_norm -= lr_norm * grad_norm

print("\nQuestão 5 (Parte C)")
print(f"kappa (sem zscore)       : {kappa:.4f}")
print(f"kappa (com z-score)      : {kappa_norm:.4f}")
print(f"loss final (sem zscore)  : {history[-1]:.6f}")
print(f"loss final (com z-score) : {history_norm[-1]:.6f}")

plot_history(
    history_1=history,
    history_2=history_norm,
    label_1="Sem z-score",
    label_2="Com z-score",
    title="Comparação com e sem normalização",
    save_path="questao5_partec.png"
)

####################################################################
# PARTE D

λ = 0.1

# Lipschitz NÃO TO ACHANDO COMO CALCULAR ISSO
L = 1

# 𝛼∗ = 1 / 𝐿
lr_log = 1.0 / L

w_log = np.zeros(X_design_norm.shape[1], dtype=np.float64)
history_log = []

for step in range(2000):
    history_log.append(loss_logistic(w_log, X_design_norm, c_labels, λ))
    grad_log = grad_logistic(w_log, X_design_norm, c_labels, λ)
    w_log -= lr_log * grad_log

print("\nQuestão 5 (Parte D)")
