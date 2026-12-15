"""Abre una ventana y muestra al submarino moviendose al azar (aun no aprende)."""
import time

import mo_gymnasium as mo_gym
import numpy as np

N_EPISODIOS = 5
SEMILLA = 0

# render_mode="human" abre la ventana y va a 4 movimientos por segundo
env = mo_gym.make("deep-sea-treasure-v0", render_mode="human")
rng = np.random.default_rng(SEMILLA)

for episodio in range(1, N_EPISODIOS + 1):
    env.reset(seed=SEMILLA)
    tesoro, pasos = 0.0, 0
    terminado = truncado = False
    while not (terminado or truncado):
        accion = int(rng.integers(4))  # accion al azar
        _, recompensa, terminado, truncado, _ = env.step(accion)
        tesoro += float(recompensa[0])
        pasos += 1
    print(f"Episodio {episodio}: tesoro = {tesoro:.1f}, pasos = {pasos}")
    time.sleep(1)  # pausa para ver donde ha acabado

env.close()
