import numpy as np
from chaotic_Maps import ChaoticMaps
from metric import Metric

class Metaheuristic:
    def __init__(self, problem, metric=None, bayes_threshold=0.5, chaotic_map="logistic", diversity_metric="dimensionwise_enhanced"):
        """
        Inicializa el Algoritmo Genético con mejoras de diversidad y mapas caóticos.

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

    def optimize(self, max_iters=1000, pop_size=100, crossover_rate=0.8, mutation_rate=0.1,
                 elitism_rate=0.1, track_convergence=False):
        """
        Proceso principal del Algoritmo Genético con mejoras de diversidad,
        mapas caóticos aplicados cuando la diversidad es baja.

        Parámetros:
        - max_iters: Número máximo de generaciones
        - pop_size: Tamaño de la población
        - crossover_rate: Probabilidad de cruzamiento
        - mutation_rate: Probabilidad de mutación
        - elitism_rate: Porcentaje de élite que pasa a la siguiente generación
        - track_convergence: Si True, guarda el historial de convergencia

        Returns:
            Si track_convergence=False: (best_solution, best_fitness)
            Si track_convergence=True: (best_solution, best_fitness, convergence_history)
        """
        # Historial de convergencia
        convergence_history = [] if track_convergence else None

        # Inicializar población
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')

        for generation in range(max_iters):
            # Evaluar fitness de toda la población
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            
            # Actualizar mejor solución
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx].copy()

            # Calcular diversidad usando la métrica especificada
            current_diversity = self.calculate_diversity(population)
            self.metric.update_metrics(current_diversity)
            
            # Calcular probabilidad bayesiana
            bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)

            # Aplicar mapas caóticos selectivamente basado en múltiples criterios
            if self.should_apply_chaotic_map(bayesian_prob, generation):
                # Aplicar mapa caótico a la mejor solución para influir futura exploración
                modified_best = self.apply_chaotic_map_with_bounds(best_solution.copy())

                # Evaluar la solución modificada
                modified_fitness = self.problem.fitness(modified_best)

                # Si la solución modificada es mejor, actualizar la mejor
                if modified_fitness < best_fitness:
                    best_fitness = modified_fitness
                    best_solution = modified_best.copy()

                # Actualizar memoria de aplicación caótica
                self.last_chaotic_iteration = generation
                self.diversity_before_chaotic = self.previous_diversity

            # Elitismo: mantener los mejores individuos
            elite_size = max(1, int(elitism_rate * pop_size))
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elite = population[elite_indices].copy()

            # Crear nueva población
            new_population = []
            
            # Agregar élite (incluir la mejor solución modificada si es diferente)
            for individual in elite:
                new_population.append(individual.copy())
            
            # Si la mejor solución fue modificada por mapa caótico, reemplazar el peor de la élite
            if generation > 0 and best_solution is not None:
                # Verificar si best_solution no está ya en la élite
                best_in_elite = any(np.array_equal(best_solution, ind) for ind in elite)
                if not best_in_elite and len(new_population) > 0:
                    # Reemplazar el último (peor) de la élite con la mejor solución
                    new_population[-1] = best_solution.copy()

            # Generar el resto de la población mediante selección, cruzamiento y mutación
            while len(new_population) < pop_size:
                # Selección por torneo
                parent1 = self.tournament_selection(population, fitness_scores)
                parent2 = self.tournament_selection(population, fitness_scores)

                # Cruzamiento
                if np.random.rand() < crossover_rate:
                    child1, child2 = self.crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Mutación
                child1 = self.mutate(child1, mutation_rate)
                child2 = self.mutate(child2, mutation_rate)

                # Agregar hijos a la nueva población
                new_population.append(child1)
                if len(new_population) < pop_size:
                    new_population.append(child2)

            # Actualizar población
            population = np.array(new_population[:pop_size])

            # Actualizar diversidad anterior
            self.previous_diversity = current_diversity

            # Guardar historial de convergencia si está habilitado
            if track_convergence:
                convergence_history.append(best_fitness)

        # Retornar resultados
        if track_convergence:
            return best_solution, best_fitness, convergence_history
        else:
            return best_solution, best_fitness

    def tournament_selection(self, population, fitness_scores, tournament_size=3):
        """
        Selección por torneo: selecciona el mejor individuo de un subconjunto aleatorio.
        """
        # Seleccionar individuos aleatorios para el torneo
        tournament_indices = np.random.choice(len(population), tournament_size, replace=False)
        tournament_fitness = fitness_scores[tournament_indices]
        
        # Retornar el mejor del torneo
        winner_idx = tournament_indices[np.argmin(tournament_fitness)]
        return population[winner_idx].copy()

    def crossover(self, parent1, parent2):
        """
        Operador de cruzamiento según el tipo de variable del problema.
        """
        if self.problem.variable_type == "R":
            # Cruzamiento aritmético para variables reales
            alpha = np.random.rand()
            child1 = alpha * parent1 + (1 - alpha) * parent2
            child2 = alpha * parent2 + (1 - alpha) * parent1
            
            # Asegurar que estén dentro de los límites
            child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
            child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Cruzamiento de un punto para variables discretas/binarias
            size = len(parent1)
            crossover_point = np.random.randint(1, size)
            
            child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
            child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
            
            # Para variables enteras, asegurar que estén en el dominio
            if self.problem.variable_type == "Z":
                child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
                child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
        
        return child1, child2

    def mutate(self, individual, mutation_rate):
        """
        Operador de mutación según el tipo de variable del problema.
        """
        mutated = individual.copy()
        
        if self.problem.variable_type == "R":
            # Mutación gaussiana para variables reales
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    # Mutación gaussiana con 10% del rango como desviación estándar
                    range_val = self.problem.ub[i] - self.problem.lb[i]
                    noise = np.random.normal(0, 0.1 * range_val)
                    mutated[i] = mutated[i] + noise
            
            # Asegurar que esté dentro de los límites
            mutated, _ = self.problem.set_array_in_bounds(mutated, mutated.copy())
            
        elif self.problem.variable_type == "Z":
            # Mutación uniforme para variables enteras
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    mutated[i] = np.random.randint(self.problem.lb[i], self.problem.ub[i] + 1)
                    
        elif self.problem.variable_type == "B":
            # Mutación de bit flip para variables binarias
            for i in range(len(mutated)):
                if np.random.rand() < mutation_rate:
                    mutated[i] = 1 - mutated[i]  # Flip bit
        
        return mutated