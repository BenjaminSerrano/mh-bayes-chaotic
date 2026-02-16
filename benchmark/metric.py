from scipy.spatial import distance
import math
import numpy as np

class Metric:
    def __init__(self):
        self.div_max = -1
        self.percent_exploration = 0
        self.percent_exploitation = 0

    def calculate_hamming_diversity(self, solution, population):
        """ diversity = 0
        distances = []
        for i in range(len(population) - 1):
            for k in range(len(population)):
                if i < k:
                    distances.append(distance.hamming(population[i], population[k]))
        diversity = sum(distances) / len(distances) if distances else 0
        return diversity """
        """
        Calcula la diversidad de Hamming de una solución con respecto a una población.
        :param solution: La solución a evaluar.
        :param population: La población de soluciones.
        :return: Promedio de las distancias de Hamming entre la solución y la población.
        """
        distances = [distance.hamming(solution, individual) for individual in population]
        return sum(distances) / len(distances) if distances else 0


    def calculate_dimensionwise_diversity(self, population):
        """ array_means = np.mean(population, axis=0)
        div = sum(abs(mean - i) for mean in array_means for i in range(num_agents)) / num_vars
        return div """
        """
        Calcula la diversidad dimensión por dimensión en el contexto del Last Mile Problem.
        :param population: La población de soluciones.
        :return: Diversidad promedio por dimensión.
        """
        population = np.array(population)
        # Calcular diversidad ignorando los delimitadores de vehículos (-1)
        is_location = population >= 0
        diversity = 0

        for dim in range(population.shape[1]):
            unique_values = np.unique(population[is_location[:, dim], dim])
            diversity += len(unique_values)

        return diversity / population.shape[1]

    def update_metrics(self, diversity):
        if self.div_max < diversity or self.div_max == -1:
            self.div_max = diversity
        self.percent_exploration = (diversity / self.div_max) * 100
        self.percent_exploitation = (abs(diversity - self.div_max) / self.div_max) * 100
        print(f'Porcentaje exploración: {self.percent_exploration}')
        print(f'Porcentaje explotación: {self.percent_exploitation}')
