import numpy as np
from chaotic_Maps import ChaoticMaps
from metric import Metric
from problem import Problem

class Metaheuristic:
    def __init__(self, problem, metric, bayes_threshold=0.9, chaotic_map="logistic"):
        """
        Inicializa la metaheurística.
        """
        self.problem = problem
        self.metric = metric
        self.bayes_threshold = bayes_threshold
        self.previous_diversity = None
        self.chaotic_map = ChaoticMaps(chaotic_map)

    def bayesian_probability(self, current_diversity, previous_diversity):
        """
        Calcula una probabilidad basada en el teorema de Bayes.
        """
        if previous_diversity is None:
            prior = 0.7
        else:
            prior = previous_diversity * self.metric.div_max if self.metric.div_max > 0 else 0
        likelihood = current_diversity * self.metric.div_max if self.metric.div_max > 0 else 0
        marginal = 1.0
        posterior = (likelihood * prior) / marginal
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

    def optimize(self, max_iters=1000, pop_size=100, procreate_rate=0.6, cannibalism_rate=0.4, mutation_rate=0.1):
        """
        Proceso principal de la metaheurística con elitismo, reproducción, canibalismo y mutación.
        """
        population = self.problem.initialize_population(pop_size)
        best_solution = None
        best_fitness = float('inf')

        for iteration in range(max_iters):
            fitness_scores = np.array([self.problem.fitness(ind) for ind in population])
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_solution = population[best_idx]

            current_diversity = self.metric.calculate_hamming_diversity(population[best_idx], population)
            self.metric.update_metrics(current_diversity)
            print(f"Iteración {iteration + 1}: Diversidad de Hamming = {current_diversity:.4f}")

            bayesian_prob = self.bayesian_probability(current_diversity, self.previous_diversity)
            print(f"Iteración {iteration + 1}: Probabilidad Bayesiana = {bayesian_prob:.4f}")

            """ if bayesian_prob > self.bayes_threshold:
                population[best_idx] = self.apply_chaotic_map_with_bounds(population[best_idx])
                print(f"Iteración {iteration + 1}: Solución de la iteración modificada con el mapa caótico y ajustada al dominio") """

            # Elitismo
            elite_size = max(1, int(0.1 * pop_size))
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elite = population[elite_indices]

            # Reproducción
            num_reproducing = max(2, int(procreate_rate * pop_size))
            selected_indices = np.argsort(fitness_scores)[:num_reproducing]
            parents = population[selected_indices]
            offspring = []
            for _ in range(num_reproducing // 2):
                idx1, idx2 = np.random.choice(len(parents), 2, replace=False)
                parent1, parent2 = parents[idx1], parents[idx2]
                child1, child2 = self.procreate(parent1, parent2)
                offspring.extend([child1, child2])

            # Canibalismo
            num_survivors = max(2, int(cannibalism_rate * len(offspring)))
            offspring_fitness = np.array([self.problem.fitness(ind) for ind in offspring])
            survivors_indices = np.argsort(offspring_fitness)[:num_survivors]
            survivors = np.array(offspring)[survivors_indices]

            # Mutación
            for i in range(len(survivors)):
                survivors[i] = self.mutate(survivors[i], mutation_rate)

            self.previous_diversity = current_diversity

            # Actualizar la población
            population = np.vstack((elite, survivors))
            if len(population) < pop_size:
                additional_population = self.problem.initialize_population(pop_size - len(population))
                population = np.vstack((population, additional_population))

        return best_solution, best_fitness

    def procreate(self, parent1, parent2):
        """Cruza dos padres para generar dos hijos."""
        size = len(parent1)
        child1, child2 = np.empty(size, dtype=int), np.empty(size, dtype=int)
        child1.fill(-1)
        child2.fill(-1)

        start, end = sorted(np.random.choice(range(size), 2, replace=False))
        child1[start:end + 1] = parent1[start:end + 1]
        child2[start:end + 1] = parent2[start:end + 1]

        self.fill_child(child1, parent2, start, end)
        self.fill_child(child2, parent1, start, end)

        return child1, child2

    def fill_child(self, child, parent, start, end):
        """
        Llena un hijo con genes del padre para completar los valores que faltan.
        """
        size = len(parent)
        current_pos = (end + 1) % size
        for gene in parent:
            if gene not in child:
                child[current_pos] = gene
                current_pos = (current_pos + 1) % size

    def mutate(self, individual, mutation_rate):
        """Realiza una mutación simple en un individuo y luego aplica el mapa caótico."""
        if np.random.rand() < mutation_rate:
            idx1, idx2 = np.random.choice(len(individual), 2, replace=False)
            individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        
        # Aplicar el mapa caótico después de la mutación
        individual = self.apply_chaotic_map_with_bounds(individual)
        return individual
