import numpy as np
import random as rnd
import math
from chaotic_Maps import ChaoticMaps

class Earthworm:
    def __init__(self, problem):
        self.problem = problem
        self.nVariables = problem.dim
        self.x = np.random.uniform(problem.lb, problem.ub, size=self.nVariables)
        self.theta = rnd.uniform(-1, 1)
        self.D = np.zeros(self.nVariables)
        self.fitness_value = None

    def is_better_than(self, other):
        return self.get_fitness() < other.get_fitness()

    def get_fitness(self):
        if self.fitness_value is None:
            self.fitness_value = self.problem.fitness(self.x)
        return self.fitness_value

    def update_fitness(self):
        self.fitness_value = self.problem.fitness(self.x)

    def is_feasible(self):
        return self.problem.check_constraints(self.x)

    def move(self, best_earthworm):
        for j in range(self.nVariables):
            r = rnd.random()
            self.theta = rnd.uniform(-1, 1)
            if r < 0.5:
                self.D[j] = abs(best_earthworm.x[j] - self.x[j])
                self.x[j] = best_earthworm.x[j] - self.theta * self.D[j]
            else:
                self.x[j] = self.x[j] + self.theta * (self.x[j] - best_earthworm.x[j])
        
        self.x, _ = self.problem.set_array_in_bounds(self.x, self.x.copy())
        self.fitness_value = None

    def copy_from(self, other):
        if isinstance(other, Earthworm):
            self.x = other.x.copy()
            self.fitness_value = other.fitness_value
            self.theta = other.theta
            self.D = other.D.copy()

    def exploration_move(self, population):
        for j in range(self.nVariables):
            r = rnd.random()
            if r < 0.3:
                random_worm = rnd.choice(population)
                self.x[j] = random_worm.x[j] + rnd.uniform(-0.5, 0.5)
        
        self.x, _ = self.problem.set_array_in_bounds(self.x, self.x.copy())
        self.fitness_value = None

    def exploitation_move(self, best_earthworm):
        for j in range(self.nVariables):
            r = rnd.random()
            if r < 0.7:
                self.x[j] = best_earthworm.x[j] + rnd.uniform(-0.1, 0.1)
        
        self.x, _ = self.problem.set_array_in_bounds(self.x, self.x.copy())
        self.fitness_value = None


class Metaheuristic:
    def __init__(self, problem, metric=None, bayes_threshold=0.5, chaotic_map="logistic", diversity_metric="dimensionwise_enhanced"):
        """
        Inicializa la metaheurística Earthworm Algorithm Modificado.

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
        self.metric = metric
        self.bayes_threshold = bayes_threshold
        self.chaotic_map = ChaoticMaps(chaotic_map)
        self.diversity_metric = diversity_metric
        self.population = []
        self.best_earthworm = None
        self.best_fitness = float('inf')
        self.iteration = 0
        self.max_iterations = 1000
        self.population_size = 100
        self.fitness_history = []
        self.previous_diversity = None

        # Memoria para aplicación selectiva de mapas caóticos
        self.last_chaotic_iteration = -1
        self.chaotic_cooldown = 5  # Mínimo de iteraciones entre aplicaciones
        self.diversity_before_chaotic = None
        self.min_diversity_change = 0.01  # Cambio mínimo requerido en diversidad

    def calculate_diversity(self, population):
        """
        Calcula la diversidad usando la métrica especificada en diversity_metric.

        Args:
            population: Lista de posiciones de los individuos (earthworms)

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
            if self.metric and self.metric.div_max > 0:
                normalized_prev = previous_diversity / self.metric.div_max
                # Prior alto si la diversidad previa era baja (necesita exploración)
                prior = max(0.1, min(0.9, 1.0 - normalized_prev))
            else:
                prior = 0.5

        # Likelihood mejorado: considera cambio en diversidad
        if self.metric and self.metric.div_max > 0:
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
        exploration_ratio = self.metric.percent_exploration / 100.0 if self.metric and hasattr(self.metric, 'percent_exploration') else 0.5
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
        if self.problem.variable_type == "R":
            modified_solution = np.clip(modified_solution, lb, ub)  # Mantener valores reales dentro del dominio
        elif self.problem.variable_type == "Z":
            modified_solution = np.round(modified_solution).astype(int)  # Convertir a enteros
            modified_solution = np.clip(modified_solution, lb, ub)
        elif self.problem.variable_type == "B":
            modified_solution = np.round(modified_solution).astype(int)  # Convertir a binario (0 o 1)
            modified_solution = np.clip(modified_solution, 0, 1)
        else:
            # Default to real values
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

    def initialize_population(self):
        self.population = []
        for _ in range(self.population_size):
            earthworm = Earthworm(self.problem)
            self.population.append(earthworm)
            
            fitness = earthworm.get_fitness()
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_earthworm = Earthworm(self.problem)
                self.best_earthworm.copy_from(earthworm)
    
    def update_best_solution(self):
        for earthworm in self.population:
            fitness = earthworm.get_fitness()
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_earthworm.copy_from(earthworm)
    
    def adaptive_movement(self, earthworm):
        progress = self.iteration / self.max_iterations

        if self.metric and hasattr(self.metric, 'percent_exploration') and self.metric.percent_exploration > self.bayes_threshold * 100:
            earthworm.exploration_move(self.population)
        elif progress < 0.3:
            earthworm.exploration_move(self.population)
        elif progress < 0.7:
            earthworm.move(self.best_earthworm)
        else:
            earthworm.exploitation_move(self.best_earthworm)
    
    def levy_flight(self, earthworm, bayesian_prob=None):
        beta = 1.5
        sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) / 
                (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))) ** (1 / beta)
        
        u = np.random.normal(0, sigma, size=earthworm.nVariables)
        v = np.random.normal(0, 1, size=earthworm.nVariables)
        
        levy_step = u / (np.abs(v) ** (1 / beta))
        
        for j in range(earthworm.nVariables):
            if rnd.random() < 0.1:
                earthworm.x[j] = earthworm.x[j] + 0.01 * levy_step[j] * (earthworm.x[j] - self.best_earthworm.x[j])
        
        # Apply chaotic maps based on bayesian probability derived from diversity with selective logic
        if bayesian_prob is not None and self.should_apply_chaotic_map(bayesian_prob, self.iteration):
            earthworm.x = self.apply_chaotic_map_with_bounds(earthworm.x)
            self.last_chaotic_iteration = self.iteration
            self.diversity_before_chaotic = self.previous_diversity

        earthworm.x, _ = self.problem.set_array_in_bounds(earthworm.x, earthworm.x.copy())
        earthworm.fitness_value = None
    
    def local_search(self, earthworm):
        if rnd.random() < 0.1:
            for j in range(earthworm.nVariables):
                if rnd.random() < 0.3:
                    old_value = earthworm.x[j]
                    earthworm.x[j] = earthworm.x[j] + rnd.uniform(-0.05, 0.05)
                    earthworm.x[j] = self.problem.set_value_in_bounds(
                        earthworm.x[j], self.problem.lb[j], self.problem.ub[j])
                    
                    new_fitness = self.problem.fitness(earthworm.x)
                    if new_fitness >= earthworm.get_fitness():
                        earthworm.x[j] = old_value
                    else:
                        earthworm.fitness_value = new_fitness
    
    def diversity_enhancement(self):
        diversity = np.mean([np.linalg.norm(worm.x - self.best_earthworm.x) for worm in self.population])
        
        if diversity < 0.01:
            num_reinitialize = int(0.1 * self.population_size)
            worst_indices = np.argsort([worm.get_fitness() for worm in self.population])[-num_reinitialize:]
            
            for idx in worst_indices:
                self.population[idx] = Earthworm(self.problem)
    
    def optimize(self, max_iters=1000, pop_size=100, track_convergence=False):
        """
        Proceso principal del Earthworm Algorithm Modificado.

        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población
        - track_convergence: Si True, guarda el historial de convergencia

        Returns:
            Si track_convergence=False: (best_solution, best_fitness)
            Si track_convergence=True: (best_solution, best_fitness, convergence_history)
        """
        self.max_iterations = max_iters
        self.population_size = pop_size

        # Historial de convergencia
        convergence_history = [] if track_convergence else None

        self.initialize_population()

        for iteration in range(self.max_iterations):
            self.iteration = iteration

            # Calculate current diversity
            current_diversity = None
            bayesian_prob = None
            if self.metric:
                population_positions = [worm.x for worm in self.population]
                current_diversity = self.calculate_diversity(population_positions)
                self.metric.update_metrics(current_diversity)

                # Calculate bayesian probability based on current diversity
                bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)

            for earthworm in self.population:
                self.adaptive_movement(earthworm)
                earthworm.update_fitness()

                self.levy_flight(earthworm, bayesian_prob)
                earthworm.update_fitness()

                self.local_search(earthworm)

            self.update_best_solution()
            self.diversity_enhancement()
            self.fitness_history.append(self.best_fitness)

            # Update previous diversity for next iteration
            self.previous_diversity = current_diversity

            # Guardar historial de convergencia si está habilitado
            if track_convergence:
                convergence_history.append(self.best_fitness)

        # Retornar resultados
        if track_convergence:
            return self.best_earthworm.x, self.best_fitness, convergence_history
        else:
            return self.best_earthworm.x, self.best_fitness