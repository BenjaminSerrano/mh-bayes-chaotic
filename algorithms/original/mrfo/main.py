from CEC2017 import CEC2017
from metaheuristic import Metaheuristic

class Main:
    @staticmethod
    def run():
        # Crear instancia del problema CEC2017 F1
        problem = CEC2017("F30")
        
        # Crear instancia de la metaheurística
        metaheuristic = Metaheuristic(problem)
        
        # Ejecutar optimización
        best_solution, best_fitness = metaheuristic.optimize()
        
        # Mostrar resultados
        print(f"Mejor solución encontrada: {best_solution}")
        print(f"Mejor fitness: {best_fitness}")

if __name__ == "__main__":
    Main.run()