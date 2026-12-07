import numpy as np


B_mat = np.array([
    [2.0, 1.0, 3.0],
    [0.0, 2.0, 2.0],
    [1.0, 0.0, 1.0]
], dtype=np.float64)
y_B = np.array([5.0, 2.0, 1.0], dtype=np.float64)
beta_0 = np.array([1.0, 1.0, 1.0], dtype=np.float64)


####################################################################
# PARTE A: perda, gradiente e direção de maior descida

def perda(beta):
    residuos = B_mat @ beta - y_B
    return residuos @ residuos


def gradiente(beta):
    return 2 * B_mat.T @ (B_mat @ beta - y_B)


perda_0 = perda(beta_0)
gradiente_0 = gradiente(beta_0)
norma_gradiente = np.linalg.norm(gradiente_0)
direcao_descida = -gradiente_0 / norma_gradiente
derivada_direcional = gradiente_0 @ direcao_descida

print("Questão 4 (Parte A)")
print(f"beta_0              : {beta_0}")
print(f"L(beta_0)           : {perda_0:.2f}")
print(f"Gradiente em beta_0 : {gradiente_0}")
print(f"Maior descida       : {direcao_descida}")
print(f"Derivada direcional : {derivada_direcional:.6f}")
