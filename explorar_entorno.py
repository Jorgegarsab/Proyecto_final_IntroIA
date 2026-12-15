"""Paso 1: conocer Deep Sea Treasure y medir el baseline aleatorio."""
import matplotlib.pyplot as plt
import mo_gymnasium as mo_gym
import numpy as np

SEMILLA = 0
N_EPISODIOS = 1000
NOMBRES_ACCIONES = ["arriba", "abajo", "izquierda", "derecha"]


def jugar_episodio(env, elegir_accion):
    """Juega un episodio y devuelve (tesoro conseguido, pasos usados)."""
    estado, _ = env.reset()
    tesoro, pasos = 0.0, 0
    terminado = truncado = False
    while not (terminado or truncado):
        accion = elegir_accion(estado)
        # La recompensa es un VECTOR: [tesoro, -1 por paso]
        estado, recompensa, terminado, truncado, _ = env.step(accion)
        tesoro += float(recompensa[0])
        pasos += 1
    return tesoro, pasos


def main():
    env = mo_gym.make("deep-sea-treasure-v0", render_mode="rgb_array")
    estado, _ = env.reset(seed=SEMILLA)
    print("Estado inicial (fila, columna):", estado)
    print("Acciones:", dict(enumerate(NOMBRES_ACCIONES)))
    print("Limite de pasos por episodio:", env.spec.max_episode_steps)
    print("Mapa (0 = agua, -10 = roca, resto = tesoro):")
    print(env.unwrapped.sea_map)

    plt.imsave("mapa.png", env.render())

    # Baseline: un agente que elige cada accion al azar
    rng = np.random.default_rng(SEMILLA)
    resultados = np.array(
        [jugar_episodio(env, lambda estado: int(rng.integers(4))) for _ in range(N_EPISODIOS)]
    )
    tesoro, pasos = resultados[:, 0], resultados[:, 1]
    print(f"\nAgente aleatorio ({N_EPISODIOS} episodios)")
    print(f"  Tesoro: {tesoro.mean():.2f} +/- {tesoro.std():.2f}")
    print(f"  Pasos:  {pasos.mean():.2f} +/- {pasos.std():.2f}")
    print(f"  Episodios con el tesoro de 0.7: {100 * np.mean(np.isclose(tesoro, 0.7)):.1f} %")
    print(f"  Episodios con el tesoro de 23.7: {100 * np.mean(np.isclose(tesoro, 23.7)):.1f} %")
    env.close()


if __name__ == "__main__":
    main()
