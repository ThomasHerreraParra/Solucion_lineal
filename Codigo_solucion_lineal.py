import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================================
# DOMINIO
# ==========================================================

nx = 81
ny = 9

tol = 1e-6
max_iter = 10000

U0 = 1.0
omega = 0.85

# ==========================================================
# VELOCIDAD
# ==========================================================

u = np.ones((nx, ny)) * U0

fijo = np.zeros((nx, ny), dtype=bool)
obstaculo = np.zeros((nx, ny), dtype=bool)

# ==========================================================
# ENTRADA
# ==========================================================

u[0, :] = U0
fijo[0, :] = True

# ==========================================================
# OBSTACULOS
# ==========================================================

for i in range(nx):
    for j in range(ny):

        # superior izquierdo
        if i <= 9 and j >= 6:
            obstaculo[i, j] = True
            fijo[i, j] = True

        # inferior central
        if 35 <= i <= 44 and j <= 1:
            obstaculo[i, j] = True
            fijo[i, j] = True

u[obstaculo] = 0.0

# ==========================================================
# GAUSS-SEIDEL
# ==========================================================

print("Resolviendo...")

for it in range(max_iter):

    # --------------------------------------
    # paredes impermeables
    # --------------------------------------

    u[:, 0] = u[:, 1]
    u[:, -1] = u[:, -2]

    # --------------------------------------
    # salida gradiente nulo
    # --------------------------------------

    u[-1, :] = u[-2, :]
    u[-2, :] = u[-3, :]
    u[-3, :] = u[-4, :]

    error = 0.0

    g= 0.3

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):

            if fijo[i, j]:
                continue
    
            laplace = (
                u[i + 1, j] +
                u[i - 1, j] +
                u[i, j + 1] +
                u[i, j - 1]
            ) / 4.0

            laplace += g * (u[i - 1, j] - u[i, j])

            nuevo = omega * laplace + (1 - omega) * u[i, j]

            error = max(error, abs(nuevo - u[i, j]))

            u[i, j] = nuevo

    if it % 500 == 0:
        print(f"Iteración {it}   Error = {error:.3e}")

    if error < tol:
        print(f"\nConvergió en {it} iteraciones")
        break

# ==========================================================
# MAPA DE CALOR
# ==========================================================

vel = u.copy()

vel[obstaculo] = 0

print("\nResultados")
print("Velocidad mínima :", np.nanmin(vel))
print("Velocidad máxima :", np.nanmax(vel))
print("Velocidad media  :", np.nanmean(vel))

# ==========================================================
# GRAFICA
# ==========================================================

plt.figure(figsize=(18,4))

plt.imshow(
    vel.T,
    origin="lower",
    extent=[0,80,0,8],
    cmap="turbo",
    aspect="auto",
    interpolation="nearest",
    vmin=0,
    vmax=U0
)

plt.colorbar(label="Velocidad u")

# ==========================================================
# OBSTACULOS
# ==========================================================

ax = plt.gca()

ax.add_patch(
    patches.Rectangle(
        (0,6),
        10,
        2,
        facecolor="black"
    )
)

ax.add_patch(
    patches.Rectangle(
        (35,0),
        10,
        2,
        facecolor="black"
    )
)

plt.title("Distribución de velocidad - Método de Gauss-Seidel")
plt.xlabel("x (celdas)")
plt.ylabel("y (celdas)")

plt.xlim(0,80)
plt.ylim(0,8)

plt.tight_layout()
plt.show()