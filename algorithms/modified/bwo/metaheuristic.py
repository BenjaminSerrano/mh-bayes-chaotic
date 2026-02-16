import numpy as np
from chaotic_Maps import ChaoticMaps
from metric import Metric
from problem import Problem

class Metaheuristic:
    def __init__(self, problem, metric=None, bayes_threshold=0.5, chaotic_map="logistic", diversity_metric="dimensionwise_enhanced"):
        """
        Inicializa la metaheurística Black Widow Optimization con framework bayesiano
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
            modified_solution = np.round(modified_solution).astype(int)  # Convertir a binario (0 o 1)
            modified_solution = np.clip(modified_solution, 0, 1)
        elif self.problem.variable_type == "Z":
            modified_solution = np.round(modified_solution).astype(int)  # Convertir a enteros
            modified_solution = np.clip(modified_solution, lb, ub)
        elif self.problem.variable_type == "R":
            modified_solution = np.clip(modified_solution, lb, ub)  # Mantener valores reales dentro del dominio
        else:
            raise ValueError("Tipo de variable no reconocido")
        
        return modified_solution

    def optimize(self, max_iters=1000, pop_size=100, procreate_rate=0.6, cannibalism_rate=0.4,
                 mutation_rate=0.1, track_convergence=False):
        """
        Proceso principal de la metaheurística con elitismo, reproducción, canibalismo y mutación.

        Args:
            max_iters: Número máximo de iteraciones
            pop_size: Tamaño de la población
            procreate_rate: Tasa de reproducción
            cannibalism_rate: Tasa de canibalismo
            mutation_rate: Tasa de mutación
            track_convergence: Si True, guarda el historial de convergencia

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
            # Optimización: calcular fitness una sola vez por iteración
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            # Calcular diversidad usando la métrica especificada
            current_diversity = self.calculate_diversity(population)
            self.metric.update_metrics(current_diversity)
        
            bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)
            
            # Comportamiento adaptativo basado en ciclo de vida de viuda negra
            maturity_factor = iteration / max_iters
            
            # Optimización: usar índices ordenados una sola vez
            sorted_indices = np.argsort(fitness_scores)
            
            # Elitismo adaptativo - viudas maduras son más selectivas
            elite_ratio = 0.1 + (maturity_factor * 0.1)
            elite_size = max(1, int(elite_ratio * pop_size))
            elite = population[sorted_indices[:elite_size]]

            # Reproducción adaptativa - menos activa en etapas tardías
            adaptive_procreate_rate = procreate_rate * (1 - 0.3 * maturity_factor)
            num_reproducing = max(2, int(adaptive_procreate_rate * pop_size))
            parents = population[sorted_indices[:num_reproducing]]
            offspring = []
            for _ in range(num_reproducing // 2):
                idx1, idx2 = np.random.choice(len(parents), 2, replace=False)
                parent1, parent2 = parents[idx1], parents[idx2]
                child1, child2 = self.procreate(parent1, parent2, iteration, max_iters)
                offspring.extend([child1, child2])

            # Canibalismo adaptativo - más intenso en etapas maduras
            adaptive_cannibalism_rate = cannibalism_rate * (1 + 0.5 * maturity_factor)
            num_survivors = max(2, int(adaptive_cannibalism_rate * len(offspring)))
            offspring_fitness = np.array([self.problem.fitness(ind) for ind in offspring])
            survivors_indices = np.argsort(offspring_fitness)[:num_survivors]
            survivors = np.array(offspring)[survivors_indices]

            # Mutación adaptativa - decrece con la madurez
            adaptive_mutation_rate = mutation_rate * (1 - 0.7 * maturity_factor)
            
            # Optimización: aplicar mutación vectorizada cuando sea posible
            for i in range(len(survivors)):
                survivors[i] = self.mutate(survivors[i], adaptive_mutation_rate, bayesian_prob, iteration, max_iters)

            self.previous_diversity = current_diversity

            # Actualizar la población
            population = np.vstack((elite, survivors))
            if len(population) < pop_size:
                additional_population = self.problem.initialize_population(pop_size - len(population))
                population = np.vstack((population, additional_population))

            # Guardar historial de convergencia si está habilitado
            if track_convergence:
                convergence_history.append(best_fitness)

        # Retornar resultados
        if track_convergence:
            return best_solution, best_fitness, convergence_history
        else:
            return best_solution, best_fitness

    def procreate(self, parent1, parent2, iteration, max_iters):
        """Cruza dos padres para generar dos hijos según el tipo de variable con comportamiento adaptativo."""
        maturity_factor = iteration / max_iters
        
        if self.problem.variable_type == "R":
            # Crossover aritmético para variables reales con factor de madurez
            # Arañas jóvenes son más exploratorias, maduras más conservadoras
            alpha_variation = 0.5 * (1 - maturity_factor)
            alpha = 0.5 + np.random.uniform(-alpha_variation, alpha_variation)
            
            child1 = alpha * parent1 + (1 - alpha) * parent2
            child2 = alpha * parent2 + (1 - alpha) * parent1
            
            # Asegurar que estén dentro de los límites
            child1, _ = self.problem.set_array_in_bounds(child1, child1.copy())
            child2, _ = self.problem.set_array_in_bounds(child2, child2.copy())
            
        elif self.problem.variable_type in ["Z", "B"]:
            # Crossover ordenado para variables discretas/binarias
            size = len(parent1)
            child1, child2 = np.empty(size, dtype=int), np.empty(size, dtype=int)
            child1.fill(-1)
            child2.fill(-1)

            # Segmento de crossover más pequeño en etapas maduras (más conservador)
            max_segment = max(2, int(size * (1 - 0.5 * maturity_factor)))
            start = np.random.randint(0, size - max_segment + 1)
            end = min(start + max_segment - 1, size - 1)
            
            child1[start:end + 1] = parent1[start:end + 1]
            child2[start:end + 1] = parent2[start:end + 1]

            self.fill_child(child1, parent2, start, end)
            self.fill_child(child2, parent1, start, end)

        return child1, child2

    def fill_child(self, child, parent, start, end):
        """
        Llena un hijo con genes del padre para completar los valores que faltan,
        evitando el segmento ya copiado [start:end+1].
        """
        size = len(parent)
        current_pos = (end + 1) % size
        
        # Crear lista de genes del padre en orden circular desde end+1
        parent_genes = []
        for i in range(size):
            pos = (end + 1 + i) % size
            parent_genes.append(parent[pos])
        
        # Llenar posiciones vacías evitando el segmento [start:end+1]
        for gene in parent_genes:
            if gene not in child:
                # Saltar el segmento ya copiado
                while start <= current_pos <= end:
                    current_pos = (current_pos + 1) % size
                
                child[current_pos] = gene
                current_pos = (current_pos + 1) % size

    def mutate(self, individual, mutation_rate, bayesian_prob=None, iteration=None, max_iters=None):
        """Realiza una mutación según el tipo de variable y aplica mapas caóticos basado en probabilidad bayesiana."""
        if np.random.rand() < mutation_rate:
            if self.problem.variable_type == "R":
                # Mutación gaussiana para variables reales con intensidad adaptativa
                if iteration is not None and max_iters is not None:
                    maturity_factor = iteration / max_iters
                    mutation_strength = 0.1 * (1 - 0.8 * maturity_factor)
                else:
                    mutation_strength = 0.1
                    
                noise = np.random.normal(0, mutation_strength, len(individual))
                individual = individual + noise
                # Asegurar que esté dentro de los límites
                individual, _ = self.problem.set_array_in_bounds(individual, individual.copy())
                
            elif self.problem.variable_type == "Z":
                # Mutación por intercambio para enteros con menos agresividad en madurez
                if iteration is not None and max_iters is not None:
                    maturity_factor = iteration / max_iters
                    if np.random.rand() < (1 - 0.5 * maturity_factor):
                        idx1, idx2 = np.random.choice(len(individual), 2, replace=False)
                        individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
                else:
                    idx1, idx2 = np.random.choice(len(individual), 2, replace=False)
                    individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
                
            elif self.problem.variable_type == "B":
                # Mutación de bit flip para binarios con probabilidad adaptativa
                if iteration is not None and max_iters is not None:
                    maturity_factor = iteration / max_iters
                    num_flips = max(1, int(len(individual) * 0.1 * (1 - maturity_factor)))
                    for _ in range(num_flips):
                        idx = np.random.randint(len(individual))
                        individual[idx] = 1 - individual[idx]
                else:
                    idx = np.random.randint(len(individual))
                    individual[idx] = 1 - individual[idx]
        
        # Aplicar mapas caóticos con lógica selectiva y memoria
        if bayesian_prob is not None and self.should_apply_chaotic_map(bayesian_prob, iteration):
            individual = self.apply_chaotic_map_with_bounds(individual)
            self.last_chaotic_iteration = iteration
            self.diversity_before_chaotic = self.previous_diversity
        
        return individual
    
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
