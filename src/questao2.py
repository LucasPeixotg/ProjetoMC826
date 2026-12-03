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
x_novo = np.array([6.0, 20.0], dtype=np.float64)


####################################################################
# PARTE A: matriz de design, compatibilidade e multicolinearidade

X_design = np.column_stack([np.ones(len(X_data)), X_data])
X_aumentada = np.column_stack([X_design, y_prices])
posto = np.linalg.matrix_rank(X_design)
posto_aumentado = np.linalg.matrix_rank(X_aumentada)

print("Questão 2 (Parte A)")
print("Matriz de design X:", X_design, sep="\n")
print(f"Vetor de preços y: {y_prices}")
print(f"Postos de X e [X | y]: {posto} e {posto_aumentado}")
print(f"Sistema Xw = y compatível: {posto == posto_aumentado}")
assert (posto, posto_aumentado) == (3, 4)

# A quarta coluna é proporcional à coluna de área.
X_colinear = np.column_stack([X_design, 2.5 * X_data[:, 0]])
posto_colinear = np.linalg.matrix_rank(X_colinear)
posto_gram_colinear = np.linalg.matrix_rank(X_colinear.T @ X_colinear)
vetor_nucleo = np.array([0.0, -2.5, 0.0, 1.0])

print(f"Postos de Z e Z^T Z, com a coluna adicional: {posto_colinear} e {posto_gram_colinear}")
print(f"Vetor não nulo no núcleo de Z: {vetor_nucleo}")
assert (posto_colinear, posto_gram_colinear) == (3, 3)
np.testing.assert_allclose(X_colinear @ vetor_nucleo, 0.0, atol=1e-12, rtol=0)


####################################################################
# PARTE B: mínimos quadrados e ortogonalidade

Gram = X_design.T @ X_design
Xty = X_design.T @ y_prices

# Equações normais e ajuste direto por mínimos quadrados.
w_solve = np.linalg.solve(Gram, Xty)
w_lstsq = np.linalg.lstsq(X_design, y_prices, rcond=None)[0]
np.testing.assert_allclose(w_solve, w_lstsq, atol=1e-12, rtol=0)

y_hat = X_design @ w_solve
e_hat = y_prices - y_hat
Xte = X_design.T @ e_hat
erro_ortogonalidade = np.linalg.norm(Xte, ord=np.inf)
assert erro_ortogonalidade < 1e-10

print("\nQuestão 2 (Parte B)")
print("Matriz de Gram X^T X:", Gram, sep="\n")
print(f"Vetor X^T y       : {Xty}")
print(f"w_hat (via solve) : {w_solve}")
print(f"w_hat (via lstsq) : {w_lstsq}")
print(f"Projeção y_hat    : {y_hat}")
print(f"Resíduo e_hat     : {e_hat}")
print(f"X^T e_hat         : {Xte}")
print(f"||X^T e_hat||_inf : {erro_ortogonalidade:.3e}")

# Previsão linear e regressão k-NN com as distâncias L2 da questão 1.
x_novo_design = np.r_[1.0, x_novo]
preco_ols = x_novo_design @ w_solve

distancias_l2 = np.linalg.norm(X_data - x_novo, axis=1)
vizinhos_k3 = np.argsort(distancias_l2)[:3]
preco_knn = np.mean(y_prices[vizinhos_k3])

print(f"\nImóvel consultado: {x_novo}")
print(f"Vizinhos (k=3)   : {vizinhos_k3 + 1}")
print("Previsões em centenas de milhares de reais")
print(f"OLS              : {preco_ols:.6f}")
print(f"k-NN (k=3)       : {preco_knn:.6f}")
