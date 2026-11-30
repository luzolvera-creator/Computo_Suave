import random
import warnings
warnings.filterwarnings("ignore")
import copy
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, r2_score

# Importaciones del proyecto
from CromosomaDecimal import CromosomaDecimal
from RedNeuronal import crear_red, entrenar, predecir
from Interfaz import (Aptitud, Seleccion, Reproduccion, Mutacion, AptitudLineal, AptitudRedNeuronal, SeleccionTorneo, ReproduccionUnCruce, MutacionFlip, MutacionDecimal, decodificar_pesos, salida_lineal, decodificar_red)


class GA(object):
    def __init__(self, num_inv: int, num_genes: int, gen_width: int, hyperparams: Dict):
        # Instanciación de la población con CromosomaDecimal
        self.poblacion: List[CromosomaDecimal] = [
            CromosomaDecimal(num_genes, gen_width) for i in range(num_inv)
        ]
        self.num_inv: int = num_inv
        self.hyperparams: Dict = hyperparams
        self.evaluar: Aptitud = hyperparams["Aptitud"]
        self.seleccion: Seleccion = hyperparams["Seleccion"]
        self.reproducion: Reproduccion = hyperparams["Reproduccion"]
        self.mutacion: Mutacion = hyperparams["Mutacion"]
        self.num_remplazo = int(hyperparams["por_remplazo"] * num_inv)

        # Inicializar genes de la población aleatoriamente
        for i in range(num_inv):
            self.poblacion[i].llenar_random_data()

    def buscar_solucion(self, var: Dict, max_generaciones: int, paciencia: int, imprimir_cada: int = 0):
        campeon_historico = None  # mejor individuo de todas las generaciones
        sin_mejora: int = 0       # generaciones seguidas sin mejorar
        generacion: int = 1

        while generacion <= max_generaciones:
            # Fase de Evaluación
            self.evaluar.evaluar_poblacion(self.poblacion, var)
            sum_scores = sum(c.score for c in self.poblacion) / self.num_inv

            # Ordenar Población
            self.poblacion = sorted(self.poblacion, key=lambda c: c.score, reverse=True)
            mejor = self.poblacion[0]

            # Guardar el mejor absoluto histórico
            if campeon_historico is None or mejor.score > campeon_historico.score + 1e-9:
                campeon_historico = copy.deepcopy(mejor)
                sin_mejora = 0
            else:
                sin_mejora += 1

            if imprimir_cada and (generacion == 1 or generacion % imprimir_cada == 0):
                print(f"   [Gen {generacion:03d}] FitnessProm: {sum_scores:.5f} | Mejor Fitness: {campeon_historico.score:.5f}")

            # Control de estancamiento
            if sin_mejora >= paciencia:
                break

            # Fase de Selección
            mating_pool = self.seleccion.seleccion_poblacion(self.poblacion)

            # Conservación por Elitismo
            generacion_nueva = copy.deepcopy(self.poblacion[: self.num_remplazo])

            # Fase de Reproducción
            self.reproducion.reproduccion_poblacion(generacion_nueva, mating_pool, self.num_inv)

            # Fase de Mutación (la élite no se muta)
            self.mutacion.mutacion_poblacion(generacion_nueva)

            generacion += 1
            self.poblacion = generacion_nueva

        return campeon_historico, generacion


#%% Datasets

COLS_DROGAS = ["ID", "Age", "Gender", "Education", "Country", "Ethnicity", "Nscore", "Escore",
               "Oscore", "Ascore", "Cscore", "Impulsive", "SS", "Alcohol", "Amphet", "Amyl",
               "Benzos", "Caff", "Cannabis", "Choc", "Coke", "Crack", "Ecstasy", "Heroin",
               "Ketamine", "Legalh", "LSD", "Meth", "Mushrooms", "Nicotine", "Semer", "VSA"]

def cargar_drogas():
    # Dataset 1: Drug Consumption - Consumo de nicotina en el último año (CL3-CL6)
    df = pd.read_csv("drug_consumption.data", header=None, names=COLS_DROGAS)
    X = df.drop(columns=["ID"])[COLS_DROGAS[1:13]].values.astype(float) # Quitamos la columna ID
    y = df["Nicotine"].isin(["CL3", "CL4", "CL5", "CL6"]).astype(int).values
    return X, y

def cargar_salud_mental():
    # Dataset 2: Mental Health and Lifestyle Habits 2019-2024 - Happiness Score (1-10)
    df = pd.read_csv("Mental_Health_Lifestyle_Dataset.csv")
    df["Mental Health Condition"] = df["Mental Health Condition"].fillna("None")
    ordinal = {"Low": 0, "Moderate": 1, "High": 2}
    df["Exercise Level"] = df["Exercise Level"].map(ordinal)
    df["Stress Level"] = df["Stress Level"].map(ordinal)
    y = df["Happiness Score"].values.astype(float)
    X = pd.get_dummies(df.drop(columns=["Happiness Score"]), drop_first=True).values.astype(float)
    return X, y

def cargar_estudiantes():
    # Dataset 3: Student Performance - Calificación final G3 sin usar G1 ni G2
    df = pd.read_csv("student-por.csv", sep=";")
    y = df["G3"].values.astype(float)
    X = pd.get_dummies(df.drop(columns=["G1", "G2", "G3"]), drop_first=True).values.astype(float)
    return X, y

DATASETS = {
    "D1 Drug Consumption (nicotina)": (cargar_drogas, "clasificacion"),
    "D2 Mental Health & Lifestyle (felicidad)": (cargar_salud_mental, "regresion"),
    "D3 Student Performance (G3)": (cargar_estudiantes, "regresion"),
}


#%% Métricas

def metricas(tarea, y, yh):
    if tarea == "clasificacion":
        return {"F1": f1_score(y, yh), "Exactitud": accuracy_score(y, yh),
                "Precision": precision_score(y, yh, zero_division=0), "Recall": recall_score(y, yh)}
    r = np.corrcoef(y, yh)[0, 1] if np.std(yh) > 1e-12 else 0.0
    return {"R": r, "R2": r2_score(y, yh)}


#%% Los Tres Modelos

# Modelo 1: Red neuronal con arquitectura fija 
CONFIG_RN = {"ocultas": [16], "activaciones": ["ReLU"], "alpha": 0.05, "epocas": 200}

def modelo_red_neuronal(X_tr, y_tr, X_te, tarea, semilla):
    np.random.seed(semilla)
    capas = crear_red(X_tr.shape[1], CONFIG_RN["ocultas"], CONFIG_RN["activaciones"], tarea)
    entrenar(capas, X_tr, y_tr, CONFIG_RN["alpha"], CONFIG_RN["epocas"])
    return predecir(capas, X_te, tarea)


# Modelo 2: Algoritmo genético que busca los pesos de un modelo lineal
def modelo_genetico(X_tr, y_tr, X_te, tarea, semilla, imprimir):
    random.seed(semilla)
    num_genes = X_tr.shape[1] + 1  # un peso por entrada + bias
    gen_width = 8                  # 8 bits por peso
    cant_ind = 100
    gaparams = {
        "Aptitud": AptitudLineal(tarea),
        "Seleccion": SeleccionTorneo(3),
        "Reproduccion": ReproduccionUnCruce(num_genes, gen_width),
        "Mutacion": MutacionFlip(0.02, num_elite=10),
        "por_remplazo": 0.1,
    }
    algoritmoGA = GA(cant_ind, num_genes, gen_width, gaparams)
    campeon, gens = algoritmoGA.buscar_solucion({"X_train": X_tr, "y_train": y_tr},
                                                max_generaciones=600, paciencia=100,
                                                imprimir_cada=50 if imprimir else 0)
    w = decodificar_pesos(campeon)
    yh = salida_lineal(w, X_te, tarea)
    return ((yh > 0.5).astype(int) if tarea == "clasificacion" else yh), gens, campeon.score


# Modelo 3: Híbrido Neuro-Genético
def modelo_hibrido(X_tr, y_tr, y_real, X_te, tarea, semilla, desescalar, imprimir):
    random.seed(semilla)
    if tarea == "clasificacion":
        pliegues = list(StratifiedKFold(3, shuffle=True, random_state=semilla).split(X_tr, y_tr))
    else:
        pliegues = list(KFold(3, shuffle=True, random_state=semilla).split(X_tr))
    variables = {"X_train": X_tr, "y_train": y_tr, "y_real": y_real,
                 "pliegues": pliegues, "desescalar": desescalar}

    num_genes = 9  # 9 genes = arquitectura completa de la red
    gen_width = 3  # 3 bits por gen (valores 0 a 7)
    cant_ind = 16
    gaparams = {
        "Aptitud": AptitudRedNeuronal(tarea, semilla),
        "Seleccion": SeleccionTorneo(3),
        "Reproduccion": ReproduccionUnCruce(num_genes, gen_width),
        "Mutacion": MutacionDecimal(0.15, num_elite=2),
        "por_remplazo": 0.125,
    }
    algoritmoGA = GA(cant_ind, num_genes, gen_width, gaparams)
    campeon, gens = algoritmoGA.buscar_solucion(variables, max_generaciones=15, paciencia=6,
                                                imprimir_cada=1 if imprimir else 0)

    # La mejor arquitectura se entrena con todo el entrenamiento y se prueba una sola vez
    config = decodificar_red(campeon.obtener_asignacion())
    np.random.seed(semilla)
    capas = crear_red(X_tr.shape[1], config["ocultas"], config["activaciones"], tarea)
    entrenar(capas, X_tr, y_tr, config["alpha"], config["epocas"])
    validacion = (1.0 / campeon.score) - 1.0
    return predecir(capas, X_te, tarea), config, 1.0 - validacion


#%% 

if __name__ == "__main__":

    #   python GANeuronal.py           #   -> los 3 modelos en los 3 datasets
    #   python GANeuronal.py RN        #   -> solo la Red Neuronal
    #   python GANeuronal.py AG        #   -> solo el Algoritmo Genético
    #   python GANeuronal.py HIB       #   -> solo el Híbrido Neuro-Genético
    #   python GANeuronal.py Modelo Dx #   -> para un dataset especifico 
    
    import sys
    nombres = {"RN": "Red Neuronal", "AG": "Algoritmo Genético", "HIB": "Híbrido Neuro-Genético"}
    args = [a.upper() for a in sys.argv[1:]]
    modelos = [m for m in nombres if m in args] or list(nombres)
    datasets = [d for d in DATASETS if d[:2] in args] or list(DATASETS)
    semillas = [0, 1, 2, 3, 4]

    for nombre in datasets:
        cargar, tarea = DATASETS[nombre]
        print("=" * 70)
        print(f"--- {nombre} | {tarea} ---")
        X, y = cargar()
        resultados = {m: [] for m in modelos}
        principal = "F1" if tarea == "clasificacion" else "R2"

        for semilla in semillas:
            imprimir = semilla == 0
            # Separación 80% Entrenamiento 20% Prueba
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=semilla,
                stratify=y if tarea == "clasificacion" else None)

            # Normalización
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

            # En regresión también se normaliza la salida y luego se regresa a su escala
            if tarea == "regresion":
                media, desv = y_tr.mean(), y_tr.std()
                y_tr_n = (y_tr - media) / desv
                desescalar = lambda v, m=media, d=desv: v * d + m
            else:
                y_tr_n = y_tr.astype(float)
                desescalar = lambda v: v

            print(f"\n[Semilla {semilla}]")

            if "RN" in modelos:
                yh = desescalar(modelo_red_neuronal(X_tr, y_tr_n, X_te, tarea, semilla))
                resultados["RN"].append(metricas(tarea, y_te, yh))
                print(f" Red Neuronal: {resultados['RN'][-1][principal]:.3f}  ({principal} en prueba)")
                print(f"   Arquitectura fija: {CONFIG_RN}")

            if "AG" in modelos:
                if imprimir:
                    print("\nAlgoritmo Genético:")
                yh, gens, fitness = modelo_genetico(X_tr, y_tr_n, X_te, tarea, semilla, imprimir)
                resultados["AG"].append(metricas(tarea, y_te, desescalar(yh)))
                print(f" Algoritmo Genético: {resultados['AG'][-1][principal]:.3f}  ({principal} en prueba)")
                print(f"   Generaciones: {gens} | Mejor fitness: {fitness:.5f}")

            if "HIB" in modelos:
                if imprimir:
                    print("\nHíbrido Neuro-Genético (arquitectura de la red):")
                yh, config, val = modelo_hibrido(X_tr, y_tr_n, y_tr, X_te, tarea, semilla, desescalar, imprimir)
                resultados["HIB"].append(metricas(tarea, y_te, desescalar(yh)))
                print(f" Híbrido Neuro-Genético: {resultados['HIB'][-1][principal]:.3f}  ({principal} en prueba)")
                print(f"   Arquitectura encontrada: {config} | {principal} validación cruzada: {val:.3f}")


        # Resultados finales: promedio de las 5 repeticiones
        print(f"\n--- RESULTADOS FINALES: {nombre} ---")
        claves = list(resultados[modelos[0]][0].keys())
        print(f"{'Modelo':<24}" + "".join(f"{k:>11}" for k in claves))
        for m in modelos:
            fila = "".join(f"{np.mean([r[k] for r in resultados[m]]):>11.3f}" for k in claves)
            print(f"{nombres[m]:<24}{fila}")
