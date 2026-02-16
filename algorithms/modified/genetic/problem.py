import numpy as np

class Problem:
    def __init__(self, cost_matrix):
        self.cost_matrix = cost_matrix
        self.num_cities = cost_matrix.shape[0]

    def fitness(self, solution):
        total_cost = 0
        for i in range(len(solution)):
            total_cost += self.cost_matrix[solution[i - 1], solution[i]]
        return total_cost

    def initialize_population(self, pop_size):
        population = []
        for _ in range(pop_size):
            individual = np.random.choice(self.num_cities, self.num_cities, replace=False)
            population.append(individual)
        return np.array(population)
