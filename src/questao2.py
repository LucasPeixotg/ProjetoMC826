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
