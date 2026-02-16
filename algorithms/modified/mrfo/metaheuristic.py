import numpy as np
import random
from chaotic_Maps import ChaoticMaps
from metric import Metric
from problem import Problem

class Metaheuristic:
    def __init__(self, problem, metric=None, bayes_threshold=0.5, chaotic_map="logistic", diversity_metric="dimensionwise_enhanced"):
        """
        Inicializa la metaheurística Manta Ray Foraging Optimization con framework bayesiano
        y mapas caóticos aplicados selectivamente.

        Args:
            problem: Problema de optimización
            metric: Objeto Metric (se crea uno nuevo si es None)
            bayes_threshold: Umbral para framework bayesiano (default: 0.5)
            chaotic_map: Nombre del mapa caótico a usar
            diversity_metric: Métrica de diversidad a usar (default: "dimensionwise_enhanced")
                Opciones: "hamming", "jaccard", "dimensionwise", "dimensionwise_enhanced",
                         "dice", "kulsinski", "rogerstanimoto", "russellrao",
                         "sokalmichener", "yule", "sokalsneath"
        """
        self.problem = problem
        self.metric = metric if metric is not None else Metric()
        self.bayes_threshold = bayes_threshold
        self.previous_diversity = None
        self.chaotic_map = ChaoticMaps(chaotic_map)
        self.diversity_metric = diversity_metric

        # Memoria para aplicación selectiva de mapas caóticos
        self.last_chaotic_iteration = -1
        self.chaotic_cooldown = 5  # Mínimo de iteraciones entre aplicaciones
        self.diversity_before_chaotic = None
        self.min_diversity_change = 0.01  # Cambio mínimo requerido en diversidad

    def calculate_diversity(self, population):
        """
        Calcula la diversidad usando la métrica especificada en diversity_metric.

        Args:
            population: Array numpy con las posiciones de los individuos

        Returns:
            float: Valor de diversidad calculado
        """
        if self.diversity_metric == "hamming":
            return self.metric.calculate_hamming_diversity(population)

        elif self.diversity_metric == "jaccard":
            return self.metric.obtenerDiversidadJaccard(population)

        elif self.diversity_metric == "dimensionwise":
            return self.metric.calculate_dimensionwise_diversity(population)

        elif self.diversity_metric == "dimensionwise_enhanced":
            return self.metric.calculate_dimensionwise_diversity_enhanced(
                population, len(population), len(population[0]))

        elif self.diversity_metric == "dice":
            return self.metric.calculate_dice_diversity(population)

        elif self.diversity_metric == "kulsinski":
            return self.metric.calculate_kulsinski_diversity(population)

        elif self.diversity_metric == "rogerstanimoto":
            return self.metric.calculate_rogerstanimoto_diversity(population)

        elif self.diversity_metric == "russellrao":
            return self.metric.calculate_russellrao_diversity(population)

        elif self.diversity_metric == "sokalmichener":
            return self.metric.calculate_sokalmichener_diversity(population)

        elif self.diversity_metric == "yule":
            return self.metric.calculate_yule_diversity(population)

        elif self.diversity_metric == "sokalsneath":
            return self.metric.calculate_sokalsneath_diversity(population)

        else:
            raise ValueError(f"Métrica de diversidad no reconocida: {self.diversity_metric}")

    def bayesian_probability(self, current_diversity, previous_diversity):
        """
        Calcula una probabilidad bayesiana mejorada considerando el comportamiento de la diversidad.
        """
        # Prior mejorado: considera historial de diversidad
        if previous_diversity is None:
            prior = 0.5
        else:
            # Prior basado en la tendencia de diversidad normalizada
            if self.metric.div_max > 0:
                normalized_prev = previous_diversity / self.metric.div_max
                # Prior alto si la diversidad previa era baja (necesita exploración)
                prior = max(0.1, min(0.9, 1.0 - normalized_prev))
            else:
                prior = 0.5

        # Likelihood mejorado: considera cambio en diversidad
        if self.metric.div_max > 0:
            normalized_current = current_diversity / self.metric.div_max

            # Likelihood alto si hay cambio significativo en diversidad
            if previous_diversity is not None:
                diversity_change = abs(current_diversity - previous_diversity) / self.metric.div_max
                # Combina diversidad actual y cambio en diversidad
                likelihood = 0.7 * normalized_current + 0.3 * diversity_change
            else:
                likelihood = normalized_current
        else:
            likelihood = 0.5

        # Marginal mejorado: considera el contexto de exploración vs explotación
        exploration_ratio = self.metric.percent_exploration / 100.0 if hasattr(self.metric, 'percent_exploration') else 0.5
        marginal = max(0.1, exploration_ratio)

        # Calcular probabilidad bayesiana con límites seguros
        if marginal > 0:
            posterior = min(0.95, max(0.05, (likelihood * prior) / marginal))
        else:
            posterior = 0.5

        return posterior

    def apply_chaotic_map_with_bounds(self, solution):
        """
        Aplica el mapa caótico y garantiza que la solución esté dentro del dominio permitido.
        """
        modified_solution = self.chaotic_map.apply_map(solution)
        lb, ub = self.problem.lb, self.problem.ub

        # Ajustar según el tipo de variable
        if self.problem.variable_type == "B":
            modified_solution = np.round(modified_solution).astype(int)
            modified_solution = np.clip(modified_solution, 0, 1)
        elif self.problem.variable_type == "Z":
            modified_solution = np.round(modified_solution).astype(int)
            modified_solution = np.clip(modified_solution, lb, ub)
        elif self.problem.variable_type == "R":
            modified_solution = np.clip(modified_solution, lb, ub)
        else:
            modified_solution = np.clip(modified_solution, lb, ub)

        return modified_solution

    def should_apply_chaotic_map(self, bayesian_prob, current_iteration):
        """
        Decide si aplicar el mapa caótico basado en múltiples criterios selectivos.
        """
        # Criterio 1: La probabilidad bayesiana debe superar el threshold
        if bayesian_prob <= self.bayes_threshold:
            return False

        # Criterio 2: Debe haber pasado el período de cooldown
        if current_iteration - self.last_chaotic_iteration < self.chaotic_cooldown:
            return False

        # Criterio 3: Verificar si el último mapa caótico tuvo efecto suficiente
        if (self.diversity_before_chaotic is not None and
            self.previous_diversity is not None and
            self.last_chaotic_iteration > 0):

            # Calcular cambio en diversidad desde la última aplicación caótica
            diversity_change = abs(self.previous_diversity - self.diversity_before_chaotic)

            # Si el cambio fue muy pequeño, requerir mayor probabilidad bayesiana
            if diversity_change < self.min_diversity_change:
                # Requerir probabilidad más alta si el efecto anterior fue mínimo
                required_threshold = min(0.9, self.bayes_threshold + 0.2)
                if bayesian_prob < required_threshold:
                    return False

        # Criterio 4: Probabilidad aleatoria adicional para evitar sobreuso
        # Reducir la frecuencia si ya se aplicó recientemente
        recent_application = current_iteration - self.last_chaotic_iteration < 2 * self.chaotic_cooldown
        if recent_application and np.random.rand() > 0.7:
            return False

        return True

    def optimize(self, max_iters=1000, pop_size=100, track_convergence=False):
        """
        Proceso principal del Manta Ray Foraging Optimization con framework bayesiano
        y mapas caóticos aplicados selectivamente.

        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población
        - track_convergence: Si True, guarda el historial de convergencia

        Returns:
            Si track_convergence=False: (best_solution, best_fitness)
            Si track_convergence=True: (best_solution, best_fitness, convergence_history)
        """
        # Historial de convergencia
        convergence_history = [] if track_convergence else None

        # Inicializar población
        population = self.problem.initialize_population(pop_size)
        fitness_values = np.array([self.problem.fitness(ind) for ind in population])

        # Encontrar la mejor solución inicial
        best_idx = np.argmin(fitness_values)
        best_solution = population[best_idx].copy()
        best_fitness = fitness_values[best_idx]

        for iteration in range(max_iters):
            # Calcular diversidad usando la métrica especificada
            current_diversity = self.calculate_diversity(population)
            self.metric.update_metrics(current_diversity)

            # Calcular probabilidad bayesiana
            bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)

            # Parámetros del algoritmo MRFO
            beta = 2 * np.exp(random.random() * iteration / max_iters) * np.sin(2 * np.pi * random.random())

            for i in range(pop_size):
                # Seleccionar estrategia de forrajeo basada en la iteración
                if iteration % 3 == 0:
                    # Cyclone Foraging
                    for j in range(self.problem.dim):
                        if j == 0:
                            population[i][j] = random.random() * (best_solution[j] - population[i][j]) + best_solution[j]
                        else:
                            population[i][j] = random.random() * (population[i][j-1] - population[i][j]) + best_solution[j]

                        population[i][j] = best_solution[j] + beta * (best_solution[j] - population[i][j])

                elif iteration % 3 == 1:
                    # Chain Foraging
                    for j in range(self.problem.dim):
                        if i == 0:
                            if random.random() < 0.4:
                                population[i][j] = random.random() * (best_solution[j] - population[i][j]) + best_solution[j]
                            else:
                                population[i][j] = random.random() * (population[i][j] - best_solution[j]) + best_solution[j]
                        else:
                            if random.random() < 0.4:
                                population[i][j] = random.random() * (population[i-1][j] - population[i][j]) + population[i-1][j]
                            else:
                                population[i][j] = random.random() * (population[i][j] - population[i-1][j]) + population[i-1][j]

                else:
                    # Somersault Foraging
                    S = random.random()
                    for j in range(self.problem.dim):
                        population[i][j] = population[i][j] + S * (random.random() * best_solution[j] - random.random() * population[i][j])

                # Aplicar restricciones de límites
                population[i], _ = self.problem.set_array_in_bounds(population[i], population[i].copy())

                # Aplicar mapas caóticos selectivamente basado en múltiples criterios
                if self.should_apply_chaotic_map(bayesian_prob, iteration):
                    population[i] = self.apply_chaotic_map_with_bounds(population[i])
                    self.last_chaotic_iteration = iteration
                    self.diversity_before_chaotic = self.previous_diversity

                # Evaluar nueva fitness
                new_fitness = self.problem.fitness(population[i])

                # Actualizar si es mejor
                if new_fitness < fitness_values[i]:
                    fitness_values[i] = new_fitness

                    # Actualizar mejor solución global
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_solution = population[i].copy()

            # Actualizar diversidad previa
            self.previous_diversity = current_diversity

            # Guardar historial de convergencia si está habilitado
            if track_convergence:
                convergence_history.append(best_fitness)

        # Retornar resultados
        if track_convergence:
            return best_solution, best_fitness, convergence_history
        else:
            return best_solution, best_fitness
