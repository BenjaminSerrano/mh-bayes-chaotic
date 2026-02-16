import numpy as np
from abc import ABC, abstractmethod


class OptimizationModel(ABC):
    """
    Clase abstracta para modelos de optimización.
    Define la interfaz común para todos los problemas de optimización.
    """
    
    def __init__(self):
        self.instanceName = ""
        self.dim = 0
        self.lb = np.array([])
        self.ub = np.array([])
        self.type_of_objetive = ""
        self.variable_type = ""
        self.objetive_function = None
    
    @abstractmethod
    def check_constraints(self, x):
        """
        Verifica si una solución cumple con las restricciones del problema.
        
        :param x: Solución a verificar
        :return: True si cumple las restricciones, False en caso contrario
        """
        pass
    
    @abstractmethod
    def isFirstBetterThanSecond(self, firstFitness, secondFitness):
        """
        Compara dos valores de fitness según el tipo de objetivo.
        
        :param firstFitness: Primer valor de fitness
        :param secondFitness: Segundo valor de fitness
        :return: True si el primer fitness es mejor que el segundo
        """
        pass
    
    @abstractmethod
    def initSolution(self):
        """
        Genera una solución inicial aleatoria.
        
        :return: Tupla (solución, copia de la solución)
        """
        pass
    
    @abstractmethod
    def fitness(self, solution):
        """
        Calcula el valor de fitness de una solución.
        
        :param solution: Solución a evaluar
        :return: Valor de fitness
        """
        pass
    
    @abstractmethod
    def initialize_population(self, pop_size):
        """
        Inicializa una población de soluciones.
        
        :param pop_size: Tamaño de la población
        :return: Array con la población inicial
        """
        pass
    
    @abstractmethod
    def set_array_in_bounds(self, x, x_real):
        """
        Ajusta una solución para que esté dentro de los límites permitidos.
        
        :param x: Solución a ajustar
        :param x_real: Copia de la solución
        :return: Tupla (solución ajustada, copia ajustada)
        """
        pass
    
    @abstractmethod
    def set_value_in_bounds(self, value_in_dim, lb_dim, ub_dim):
        """
        Ajusta un valor individual para que esté dentro de los límites.
        
        :param value_in_dim: Valor a ajustar
        :param lb_dim: Límite inferior
        :param ub_dim: Límite superior
        :return: Valor ajustado
        """
        pass