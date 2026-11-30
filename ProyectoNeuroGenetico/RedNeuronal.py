#%% Motor de la Red Neuronal

import numpy as np

# Funciones de activación y sus derivadas

def sigmoid(x):
    x = np.clip(x, -500, 500) # Para el desbordamiento
    return 1 / (1 + np.exp(-x))

def d_sigmoid(x):
    s = sigmoid(x)
    return s * (1 - s)

def relu(x):
    return np.maximum(0, x)

def d_relu(x):
    return np.where(x > 0, 1.0, 0.0)

def tanh(x):
    return np.tanh(x)

def d_tanh(x):
    return 1.0 - np.tanh(x) ** 2

def lineal(x):
    return x

def d_lineal(x):
    return np.ones_like(x)

# Mapeo de activaciones
ACTIVACIONES = {
    'ReLU': (relu, d_relu),
    'Sigmoide': (sigmoid, d_sigmoid),
    'Tanh': (tanh, d_tanh),
    'Lineal': (lineal, d_lineal),
}

# Clase Capa --> Una sola capa individual
class Capa:

    def __init__(self, entradas, neuronas, activacion, d_activacion, bias):

        self.neuronas = neuronas
        self.activacion = activacion
        self.d_activacion = d_activacion
        self.bias = bias

        # Inicialización de pesos
        if bias:
            self.pesos = np.random.uniform(-0.5, 0.5, (entradas + 1, neuronas))
        else:
            self.pesos = np.random.uniform(-0.5, 0.5, (entradas, neuronas))

        self.entrada = None
        self.a = None

    def FeedForward(self, entrada):
        # Matriz aumentada para el Bias
        if self.bias:
            col_ones = np.ones((entrada.shape[0], 1))
            self.entrada = np.hstack([entrada, col_ones])
        else:
            self.entrada = entrada

        self.a = np.dot(self.entrada, self.pesos) # Entrada * Pesos (X*W)
        resultado = self.activacion(self.a) # Aplicación de la función de activación
        return resultado


# Función FeedForward para recorrer el arreglo de capas
def FeedForward(capas, X):
    a = X
    for capa in capas:
        a = capa.FeedForward(a)  # a . W^c y F(a)
    return a


# Función Backpropagation para recorrer las capas hacia atras
def Backpropagation(capas, T, YH, alpha):
    deltas = [None] * len(capas)

    for i in reversed(range(len(capas))):

        # Si la capa es la última entonces:
        if i == len(capas) - 1:
            de_dyh = -(T - YH)
            deltas[i] = de_dyh * capas[i].d_activacion(capas[i].a)  # delta = (de/dy) * F'(capa)

        # de lo contrario:
        else:
            pesos_sig = capas[i + 1].pesos
            if capas[i + 1].bias:
                pesos_sig = pesos_sig[:-1, :]  # Quitamos pesos de bias para propagar el error hacia atrás

            deltas[i] = np.dot(deltas[i + 1], pesos_sig.T) * capas[i].d_activacion(capas[i].a)  # delta = delta^(capa+1) . (W^(capa+1))^T * F'(a)

    # Se actualizan los pesos después de calcular todas las deltas
    for i in range(len(capas)):
        gradiente_W = np.dot(capas[i].entrada.T, deltas[i]) / T.shape[0] # gradiente promedio del lote

        capas[i].pesos = capas[i].pesos - alpha * gradiente_W # W_nueva = W - alpha * gradiente


# Construye el arreglo de capas: ocultas + capa de salida
def crear_red(entradas, ocultas, activaciones, tarea):
    capas = []
    for neuronas, nombre in zip(ocultas, activaciones):
        f, df = ACTIVACIONES[nombre]
        capas.append(Capa(entradas, neuronas, f, df, bias=True))
        entradas = neuronas
    if tarea == "clasificacion":
        capas.append(Capa(entradas, 1, sigmoid, d_sigmoid, bias=True))
    else:
        capas.append(Capa(entradas, 1, lineal, d_lineal, bias=True))
    return capas


# Entrenamiento por épocas con SGD en mini-lotes
def entrenar(capas, X, y, alpha, epocas, lote=64):
    T = y.reshape(-1, 1)
    n = X.shape[0]
    for epoca in range(epocas):
        idx = np.random.permutation(n)
        for ini in range(0, n, lote):
            b = idx[ini:ini + lote]
            YH = FeedForward(capas, X[b])  # Pasada hacia adelante
            Backpropagation(capas, T[b], YH, alpha)  # Pasada hacia atrás
    return capas


def predecir(capas, X, tarea):
    YH = FeedForward(capas, X).ravel()
    if tarea == "clasificacion":
        return (YH > 0.5).astype(int)  # Predicción > 0.5 --> clase 1
    return YH
