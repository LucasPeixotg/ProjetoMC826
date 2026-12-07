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


####################################################################
# PARTE D: regularização Ridge

lambda_reg = 1.0
gram_ridge = gram + lambda_reg * np.eye(B_mat.shape[1])
hessiana_ridge = 2 * gram_ridge
autovalores_ridge = np.linalg.eigvalsh(hessiana_ridge)
beta_ridge = np.linalg.solve(gram_ridge, B_mat.T @ y_B)

print("\nQuestão 4 (Parte D)")
print(f"Autovalores com Ridge (lambda={lambda_reg:g}): {autovalores_ridge}")
print(f"beta_ridge: {beta_ridge}")
np.testing.assert_allclose(autovalores_ridge, autovalores + 2 * lambda_reg, atol=1e-12, rtol=0)
np.testing.assert_allclose(
    gradiente(beta_ridge) + 2 * lambda_reg * beta_ridge, 0, atol=1e-12, rtol=0
)


####################################################################
# PARTE E: diferenças finitas e perdas ao longo do núcleo

h = 1e-5
passos = h * np.eye(B_mat.shape[1])
gradiente_numerico = np.array([
    (perda(beta_0 + passo) - perda(beta_0 - passo)) / (2 * h)
    for passo in passos
])
erro_gradiente = np.max(np.abs(gradiente_numerico - gradiente_0))
np.testing.assert_allclose(gradiente_numerico, gradiente_0, atol=1e-8, rtol=0)


def perda_ridge(beta):
    return perda(beta) + lambda_reg * (beta @ beta)


valores_t = np.linspace(-2, 2, 9)
perdas_ols = np.array([perda(beta_ols + t * n) for t in valores_t])
perdas_ridge = np.array([perda_ridge(beta_ridge + t * n) for t in valores_t])
curvatura = 2 * lambda_reg * (n @ n)
passo_t = valores_t[1] - valores_t[0]
curvaturas_ridge = np.diff(perdas_ridge, n=2) / passo_t**2
np.testing.assert_allclose(perdas_ols, perda(beta_ols), atol=1e-12, rtol=0)
np.testing.assert_allclose(curvaturas_ridge, curvatura, atol=1e-12, rtol=0)

print("\nQuestão 4 (Parte E)")
print(f"Gradiente por diferenças finitas: {gradiente_numerico}")
print(f"Diferença absoluta máxima       : {erro_gradiente:.3e}")
print(f"Curvatura Ridge ao longo de n   : {curvatura:g}")
print("\n    t |    Perda OLS |  Perda Ridge")
for t, valor_ols, valor_ridge in zip(valores_t, perdas_ols, perdas_ridge):
    print(f"{t:5.1f} | {valor_ols:12.6f} | {valor_ridge:12.6f}")
