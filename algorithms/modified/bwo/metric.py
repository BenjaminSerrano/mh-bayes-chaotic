from scipy.spatial import distance
import math
import numpy as np

class Metric:
    def __init__(self):
        self.div_max = -1
        self.percent_exploration = 0
        self.percent_exploitation = 0
        # Medidas de diversidad adicionales
        self.diversidad_dice = -1
        self.diversidad_kulsinski = -1
        self.diversidad_rogerstanimoto = -1
        self.diversidad_russellrao = -1
        self.diversidad_sokalmichener = -1
        self.diversidad_yule = -1
        self.diversidad_sokalsneath = -1
        self.diversidad_dimensionwise = -1

    def calculate_hamming_diversity(self, population):
        """
        Calcula la diversidad de Hamming poblacional mediante comparaciones por pares optimizada.
        :param population: La población de soluciones.
        :return: Promedio de las distancias de Hamming entre todos los pares de la población.
        """
        n = len(population)
        if n < 2:
            return 0
        
        total_distance = 0
        n_pairs = 0
        
        # Optimización: bucle más eficiente eliminando condición if
        for i in range(n - 1):
            for k in range(i + 1, n):
                total_distance += distance.hamming(population[i], population[k])
                n_pairs += 1
        
        return total_distance / n_pairs if n_pairs > 0 else 0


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

    def obtenerDiversidadJaccard(self, Poblacion):
        """
        Calcula la diversidad de Jaccard poblacional mediante comparaciones por pares.
        :param Poblacion: La población de soluciones.
        :return: Suma de las distancias de Jaccard entre todos los pares de la población.
        """
        Distancias = []
        Diversidad = 0

        for j in range(len(Poblacion) - 1):
            for k in range(len(Poblacion)):
                if k <= j:
                    continue
                else:
                    X = Poblacion[j]
                    Y = Poblacion[k]

                Distancias.append(distance.jaccard(X, Y))

        for i in range(len(Distancias)):
            Diversidad = Diversidad + Distancias[i]

        return Diversidad

    def calculate_dice_diversity(self, population):
        """
        Calcula la diversidad de Dice poblacional mediante comparaciones por pares.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.dice(X, Y))

        for i in range(len(distances)):
            diversity = diversity + distances[i]

        self.diversidad_dice = diversity
        return diversity

    def calculate_kulsinski_diversity(self, population):
        """
        Calcula la diversidad de Kulsinski poblacional mediante comparaciones por pares.
        Maneja valores NaN e infinitos que pueden aparecer en la distancia de Kulsinski.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.kulczynski1(X, Y))

        # Filtrar valores NaN e infinitos
        for i in range(len(distances)):
            if np.isfinite(distances[i]):
                diversity = diversity + distances[i]

        self.diversidad_kulsinski = diversity
        return diversity

    def calculate_rogerstanimoto_diversity(self, population):
        """
        Calcula la diversidad de Rogerstanimoto poblacional mediante comparaciones por pares.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.rogerstanimoto(X, Y))

        for i in range(len(distances)):
            diversity = diversity + distances[i]

        self.diversidad_rogerstanimoto = diversity
        return diversity

    def calculate_russellrao_diversity(self, population):
        """
        Calcula la diversidad de Russellrao poblacional mediante comparaciones por pares.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.russellrao(X, Y))

        for i in range(len(distances)):
            diversity = diversity + distances[i]

        self.diversidad_russellrao = diversity
        return diversity

    def calculate_sokalmichener_diversity(self, population):
        """
        Calcula la diversidad de Sokalmichener poblacional mediante comparaciones por pares.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.sokalmichener(X, Y))

        for i in range(len(distances)):
            diversity = diversity + distances[i]

        self.diversidad_sokalmichener = diversity
        return diversity

    def calculate_yule_diversity(self, population):
        """
        Calcula la diversidad de Yule poblacional mediante comparaciones por pares.
        Maneja valores NaN que pueden aparecer en la distancia de Yule.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.yule(X, Y))

        # Filtrar valores NaN
        nan_mask = np.isnan(distances)
        for i in range(len(distances)):
            if not nan_mask[i]:
                diversity = diversity + distances[i]

        self.diversidad_yule = diversity
        return diversity

    def calculate_sokalsneath_diversity(self, population):
        """
        Calcula la diversidad de Sokalsneath poblacional mediante comparaciones por pares.
        """
        distances = []
        diversity = 0

        for j in range(len(population) - 1):
            for k in range(len(population)):
                if k <= j:
                    continue
                else:
                    X = population[j]
                    Y = population[k]

                distances.append(distance.sokalsneath(X, Y))

        for i in range(len(distances)):
            diversity = diversity + distances[i]

        self.diversidad_sokalsneath = diversity
        return diversity

    def calculate_dimensionwise_diversity_enhanced(self, population, n_num_agents, m_num_var):
        """
        Calcula la diversidad dimension-wise mejorada basada en la media poblacional.
        """
        array_each_x_sub_j = np.mean(population, axis=0)
        div = 0
        
        sumatoria_div = 0
        for x_sub_j in array_each_x_sub_j:
            div_j = 0
            sumatoria_div_j = 0
            for i in range(0, n_num_agents):
                sumatoria_div_j += abs(x_sub_j - i)

            div_j = sumatoria_div_j / n_num_agents
            sumatoria_div += div_j

        div = sumatoria_div / m_num_var

        self.diversidad_dimensionwise = div
        return div

    def calculate_all_diversity_metrics(self, population, safe_mode=True):
        """
        Calcula todas las métricas de diversidad disponibles.
        
        :param population: La población de soluciones
        :param safe_mode: Si True, evita métricas que pueden causar divisiones por 0
        :return: Diccionario con todas las métricas calculadas
        """
        metrics = {}
        
        # Métricas básicas (siempre seguras)
        metrics['hamming'] = self.calculate_hamming_diversity(population)
        metrics['jaccard'] = self.obtenerDiversidadJaccard(population)
        metrics['kulsinski'] = self.calculate_kulsinski_diversity(population)
        metrics['russellrao'] = self.calculate_russellrao_diversity(population)
        metrics['yule'] = self.calculate_yule_diversity(population)
        
        # Métricas que pueden tener problemas de división por 0 en algunos casos
        if not safe_mode:
            try:
                metrics['dice'] = self.calculate_dice_diversity(population)
            except:
                metrics['dice'] = -1
                
            try:
                metrics['rogerstanimoto'] = self.calculate_rogerstanimoto_diversity(population)
            except:
                metrics['rogerstanimoto'] = -1
                
            try:
                metrics['sokalmichener'] = self.calculate_sokalmichener_diversity(population)
            except:
                metrics['sokalmichener'] = -1
                
            try:
                metrics['sokalsneath'] = self.calculate_sokalsneath_diversity(population)
            except:
                metrics['sokalsneath'] = -1
        
        return metrics

    def update_metrics(self, diversity):
        # Manejar casos donde diversity puede ser 0 o inf
        if not np.isfinite(diversity):
            diversity = 0.0

        if self.div_max < diversity or self.div_max == -1:
            self.div_max = diversity

        # Evitar división por cero
        if self.div_max > 0:
            self.percent_exploration = (diversity / self.div_max) * 100
            self.percent_exploitation = (abs(diversity - self.div_max) / self.div_max) * 100
        else:
            self.percent_exploration = 0.0
            self.percent_exploitation = 0.0
        #print(f'Porcentaje exploración: {self.percent_exploration}')
        #print(f'Porcentaje explotación: {self.percent_exploitation}')
