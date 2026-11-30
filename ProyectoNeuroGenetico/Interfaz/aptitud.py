from abc import ABC, abstractmethod
from typing import Dict

import numpy as np
from sklearn.metrics import f1_score, r2_score

from RedNeuronal import crear_red, entrenar, predecir


class Aptitud(ABC):
    @abstractmethod
    def evaluar_poblacion(self, poblacion: list, var: Dict):
        pass


def metrica(tarea, y, yh):
    # F1 para clasificación, R^2 para regresión
    if tarea == "clasificacion":
        return f1_score(y, yh)
    return r2_score(y, yh)


#%% Modelo  2: el AG busca directamente los pesos de un modelo lineal

RANGO_PESOS = 1.0  # cada gen de 8 bits se traduce a un peso en [-1, 1]

def decodificar_pesos(cromosoma):
    max_valor = (1 << cromosoma.gen_width) - 1
    genes = np.array(cromosoma.obtener_asignacion(), dtype=float)
    return -RANGO_PESOS + genes * (2 * RANGO_PESOS / max_valor)


def salida_lineal(w, X, tarea):
    z = np.dot(X, w[:-1]) + w[-1]  # X . w + b
    if tarea == "clasificacion":
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    return z


class AptitudLineal(Aptitud):
    def __init__(self, tarea):
        self.tarea = tarea

    def evaluar_poblacion(self, poblacion: list, var: Dict):
        X, y = var["X_train"], var["y_train"]
        for cromosoma in poblacion:
            w = decodificar_pesos(cromosoma)
            yh = salida_lineal(w, X, self.tarea)
            # Pérdida: error cuadrático medio 
            loss = np.mean((y - yh) ** 2)
            # Aptitud f(x)
            cromosoma.score = 1.0 / (1.0 + loss)


#%% Modelo 3: el AG busca la arquitectura de la red neuronal

TABLA_NEURONAS = [4, 8, 12, 16, 24, 32, 48, 64]
TABLA_ACT = {0: 'ReLU', 1: 'Sigmoide', 2: 'Tanh', 3: 'Lineal'}
TABLA_ALPHA = [0.001, 0.003, 0.005, 0.01, 0.03, 0.05, 0.1, 0.2]
TABLA_EPOCAS = [25, 50, 75, 100, 150, 200, 250, 300]

def decodificar_red(genes):
    capas = genes[0] % 3 + 1
    return {
        "ocultas": [TABLA_NEURONAS[genes[1 + i]] for i in range(capas)],
        "activaciones": [TABLA_ACT[genes[4 + i] % 4] for i in range(capas)],
        "alpha": TABLA_ALPHA[genes[7]],
        "epocas": TABLA_EPOCAS[genes[8]],
    }


class AptitudRedNeuronal(Aptitud):
    def __init__(self, tarea, semilla):
        self.tarea = tarea
        self.semilla = semilla
        self.memoria = {}  # configuraciones ya evaluadas

    def evaluar_config(self, config, var):
        # Validación cruzada de k pliegues dentro del conjunto de entrenamiento
        X, y, y_real = var["X_train"], var["y_train"], var["y_real"]
        valores = []
        for idx_tr, idx_va in var["pliegues"]:
            np.random.seed(self.semilla)
            capas = crear_red(X.shape[1], config["ocultas"], config["activaciones"], self.tarea)
            entrenar(capas, X[idx_tr], y[idx_tr], config["alpha"], config["epocas"])
            yh = predecir(capas, X[idx_va], self.tarea)
            if not np.all(np.isfinite(yh)):
                return -1.0  # la red divergió
            if self.tarea == "regresion":
                yh = var["desescalar"](yh)
            valores.append(max(metrica(self.tarea, y_real[idx_va], yh), -1.0))
        return float(np.mean(valores))

    def evaluar_poblacion(self, poblacion: list, var: Dict):
        for cromosoma in poblacion:
            config = decodificar_red(cromosoma.obtener_asignacion())
            clave = str(config)
            if clave not in self.memoria:
                self.memoria[clave] = self.evaluar_config(config, var)

            # Pérdida = 1 - métrica de validación
            loss = 1.0 - self.memoria[clave]

            # Aptitud f(x)
            cromosoma.score = 1.0 / (1.0 + loss)
