from CEC2017 import CEC2017
from metric import Metric
from metaheuristic import Metaheuristic

class Main:
    @staticmethod
    def run():
        problem = CEC2017("F1")
        metric = Metric()
        metaheuristic = Metaheuristic(problem, metric)
        best_solution, best_fitness = metaheuristic.optimize()

        print("Mejor solución encontrada:", best_solution)
        print("Costo de la mejor solución:", best_fitness)

if __name__ == '__main__':
    Main.run()