import numpy as np
from chaotic_Maps import ChaoticMaps
from metric import Metric
from problem import Problem

class Metaheuristic:
    def __init__(self, problem, metric, bayes_threshold, chaotic_map="logistic", diversity_metric="dimensionwise_enhanced"):
        """
        Inicializa la metaheurística Slime Mould Algorithm Modificado.

        Args:
            problem: Problema de optimización
            metric: Objeto Metric
            bayes_threshold: Umbral para framework bayesiano
            chaotic_map: Nombre del mapa caótico a usar
            diversity_metric: Métrica de diversidad a usar (default: "dimensionwise_enhanced")
                Opciones: "hamming", "jaccard", "dimensionwise", "dimensionwise_enhanced",
                         "dice", "kulsinski", "rogerstanimoto", "russellrao",
                         "sokalmichener", "yule", "sokalsneath"
        """
        self.problem = problem
        self.metric = metric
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
        Adaptado para SMA que trabaja con variables reales.
        """
        modified_solution = self.chaotic_map.apply_map(solution)
        lb, ub = self.problem.lb, self.problem.ub
        
        # Ajustar según el tipo de variable (SMA típicamente usa variables reales)
        if self.problem.variable_type == "B":
            modified_solution = np.round(modified_solution).astype(int)
            modified_solution = np.clip(modified_solution, 0, 1)
        elif self.problem.variable_type == "Z":
            modified_solution = np.round(modified_solution).astype(int)
            modified_solution = np.clip(modified_solution, lb, ub)
        elif self.problem.variable_type == "R":
            modified_solution = np.clip(modified_solution, lb, ub)
        else:
            raise ValueError("Tipo de variable no reconocido")
        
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

    def optimize(self, max_iters=1000, pop_size=100, a=2, p=0.03, track_convergence=False):
        """
        Proceso principal del Slime Mould Algorithm Modificado con control Bayesiano y caos.

        Parámetros:
        - max_iters: Número máximo de iteraciones
        - pop_size: Tamaño de la población
        - a: Parámetro de oscilación (decae linealmente de 2 a 0)
        - p: Probabilidad de forrajeo aleatorio
        - track_convergence: Si True, guarda el historial de convergencia

        Returns:
            Si track_convergence=False: (best_solution, best_fitness)
            Si track_convergence=True: (best_solution, best_fitness, convergence_history)
        """
        # Historial de convergencia
        convergence_history = [] if track_convergence else None

        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')
        
        for iteration in range(max_iters):
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            # Calcular diversidad usando la métrica especificada
            current_diversity = self.calculate_diversity(population)
            self.metric.update_metrics(current_diversity)
            
            # Calcular probabilidad Bayesiana para control de caos
            bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)
            
            # Comportamiento adaptativo del moho del limo
            maturity_factor = iteration / max_iters
            a_current = a * (1 - maturity_factor)
            
            # Calcular condición para cada individuo
            condition_values = np.array([np.tanh(abs(fitness_scores[i] - best_fitness)) 
                                       for i in range(pop_size)])
            
            # Actualizar posiciones usando comportamiento del moho del limo
            for i in range(pop_size):
                r = np.random.rand()
                
                if r < p:
                    # Forrajeo aleatorio - exploración
                    population[i] = self.random_foraging(population[i], iteration, max_iters)
                    
                elif condition_values[i] < np.random.rand():
                    # Movimiento hacia fuente de alimento (mejor solución)
                    population[i] = self.move_towards_food(population[i], best_solution, 
                                                         a_current, iteration, max_iters)
                else:
                    # Oscilación del moho del limo - comunicación entre células
                    population[i] = self.slime_oscillation(population[i], population, i, 
                                                         iteration, max_iters)
                
                # Asegurar límites
                population[i], _ = self.problem.set_array_in_bounds(population[i], population[i].copy())

                # Aplicar mapas caóticos selectivamente basado en múltiples criterios
                if self.should_apply_chaotic_map(bayesian_prob, iteration):
                    population[i] = self.apply_chaotic_map_with_bounds(population[i])
                    self.last_chaotic_iteration = iteration
                    self.diversity_before_chaotic = self.previous_diversity

            # Actualizar diversidad previa para próxima iteración
            self.previous_diversity = current_diversity

            # Guardar historial de convergencia si está habilitado
            if track_convergence:
                convergence_history.append(best_fitness)

        # Retornar resultados
        if track_convergence:
            return best_solution, best_fitness, convergence_history
        else:
            return best_solution, best_fitness

    def random_foraging(self, position, iteration, max_iters):
        """Forrajeo aleatorio del moho del limo para exploración con mapas caóticos."""
        if self.problem.variable_type == "R":
            # Exploración adaptativa para variables reales
            exploration_factor = 1 - (iteration / max_iters)
            noise = np.random.normal(0, 0.1 * exploration_factor, len(position))
            return position + noise
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Exploración por permutación para variables discretas
            new_position = position.copy()
            num_changes = max(1, int(len(position) * 0.1 * (1 - iteration / max_iters)))
            for _ in range(num_changes):
                idx1, idx2 = np.random.choice(len(position), 2, replace=False)
                new_position[idx1], new_position[idx2] = new_position[idx2], new_position[idx1]
            return new_position
        
        return position

    def move_towards_food(self, position, best_position, a_param, iteration, max_iters):
        """Movimiento hacia la fuente de alimento (mejor solución) con mapas caóticos."""
        if self.problem.variable_type == "R":
            # Movimiento direccional adaptativo
            direction = best_position - position
            movement_strength = a_param * (1 - 0.3 * iteration / max_iters)
            
            if np.random.rand() < 0.5:
                return position + movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
            else:
                return position - movement_strength * direction + np.random.uniform(-a_param, a_param, len(position))
                
        elif self.problem.variable_type in ["Z", "B"]:
            # Movimiento por intercambio dirigido
            new_position = position.copy()
            if np.random.rand() < 0.7:
                # Intercambiar algunos elementos hacia la mejor posición
                for i in range(len(position)):
                    if np.random.rand() < 0.3:
                        new_position[i] = best_position[i]
            return new_position
        
        return position

    def slime_oscillation(self, position, population, current_idx, iteration, max_iters):
        """Oscilación del moho del limo - comunicación entre células con mapas caóticos."""
        pop_size = len(population)
        
        # Seleccionar dos posiciones aleatorias diferentes
        indices = np.random.choice(pop_size, 2, replace=False)
        while current_idx in indices:
            indices = np.random.choice(pop_size, 2, replace=False)
        
        pos1, pos2 = population[indices[0]], population[indices[1]]
        
        if self.problem.variable_type == "R":
            # Oscilación para variables reales
            oscillation_factor = 1 - (iteration / max_iters)
            
            if np.random.rand() < 0.5:
                # Convergencia hacia el promedio
                return (pos1 + pos2) / 2 + np.random.uniform(-oscillation_factor, oscillation_factor, len(position))
            else:
                # Divergencia exploratoria
                return np.random.uniform(-oscillation_factor, oscillation_factor, len(position)) * (pos1 - pos2) + pos1
                
        elif self.problem.variable_type in ["Z", "B"]:
            # Oscilación por combinación para variables discretas
            new_position = position.copy()
            for i in range(len(position)):
                if np.random.rand() < 0.5:
                    new_position[i] = pos1[i]
                else:
                    new_position[i] = pos2[i]
            return new_position
        
        return position