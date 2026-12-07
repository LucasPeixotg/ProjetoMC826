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


####################################################################
# PARTE B: Jacobiano e Hessiana

jacobiano = B_mat.T  # Convenção denominator layout.
gram = B_mat.T @ B_mat
hessiana = 2 * gram
autovalores = np.linalg.eigvalsh(hessiana)

print("\nQuestão 4 (Parte B)")
print("Jacobiano dos resíduos:", jacobiano, sep="\n")
print("Hessiana da perda:", hessiana, sep="\n")
print(f"Autovalores: {autovalores}")
np.testing.assert_allclose(autovalores, [0, 6, 42], atol=1e-12, rtol=0)


####################################################################
# PARTE C: núcleo e vale plano

n = np.array([1.0, 1.0, -1.0])
beta_ols = np.linalg.lstsq(B_mat, y_B, rcond=None)[0]

print("\nQuestão 4 (Parte C)")
print(f"Vetor do núcleo : {n}")
print(f"B @ n           : {B_mat @ n}")
print(f"beta_ols        : {beta_ols}")
print(f"L(beta_ols)     : {perda(beta_ols):.6f}")
np.testing.assert_allclose(B_mat @ n, 0, atol=1e-12, rtol=0)
np.testing.assert_allclose(gradiente(beta_ols), 0, atol=1e-12, rtol=0)
