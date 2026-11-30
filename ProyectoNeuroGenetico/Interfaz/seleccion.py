import random
from abc import ABC, abstractmethod


class Seleccion(ABC):
    @abstractmethod
    def seleccion_poblacion(self, poblacion: list) -> list:
        pass


# Selección por Torneo
class SeleccionTorneo(Seleccion):
    def __init__(self, participantes=3):
        super().__init__()
        self.participantes = participantes

    def seleccion_poblacion(self, poblacion: list) -> list:
        ganadores = []
        for i in range(len(poblacion)):
            competidores = random.sample(poblacion, self.participantes)
            ganador = max(competidores, key=lambda cromosoma: cromosoma.score)
            ganadores.append(ganador)
        return ganadores
