import random
from abc import ABC, abstractmethod


class Mutacion(ABC):
    @abstractmethod
    def mutacion_poblacion(self, poblacion: list):
        pass


# Mutación Flip: invierte un bit al azar dentro del gen
# Para el AG que busca los pesos
class MutacionFlip(Mutacion):
    def __init__(self, probabilidad: float, num_elite: int = 0):
        self.prob = probabilidad
        self.num_elite = num_elite  # los primeros individuos no se mutan

    def mutacion_poblacion(self, poblacion: list):
        for crom in poblacion[self.num_elite:]:
            for i in range(1, crom.n_genes + 1):
                if random.random() < self.prob:
                    valor = crom.get_bits(i)
                    bit = 1 << random.randint(0, crom.gen_width - 1)
                    valor = valor ^ bit
                    crom.set_bits(valor, i)


# Mutación Decimal: reemplaza el gen por otro valor válido
# Para el híbrido donde cada gen es una opción de arquitectura
class MutacionDecimal(Mutacion):
    def __init__(self, probabilidad: float, num_elite: int = 0):
        self.prob = probabilidad
        self.num_elite = num_elite

    def mutacion_poblacion(self, poblacion: list):
        for crom in poblacion[self.num_elite:]:
            max_valor = (1 << crom.gen_width) - 1
            for i in range(1, crom.n_genes + 1):
                if random.random() < self.prob:
                    crom.set_bits(random.randint(0, max_valor), i)
