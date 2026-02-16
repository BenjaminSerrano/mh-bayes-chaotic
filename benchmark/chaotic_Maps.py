import numpy as np

class ChaoticMaps:
    def __init__(self, map_name="logistic"):
        """
        Inicializa la clase de mapas caóticos.
        :param map_name: Nombre del mapa caótico a utilizar.
        """
        self.map_name = map_name
        self.value = np.random.rand()  # Valor inicial para el mapa caótico

    def apply_map(self, solution):
        """
        Aplica el mapa caótico seleccionado para modificar la solución en la iteración actual.
        """
        if self.map_name == "chebyshev":
            return np.cos(2 * np.arccos(solution))
        elif self.map_name == "circle":
            return (solution + 0.2 - (0.5 / (2 * np.pi)) * np.sin(2 * np.pi * solution)) % 1
        elif self.map_name == "gauss":
            return np.where(solution == 0, 0, 1 / solution - np.floor(1 / solution))
        elif self.map_name == "intermittency":
            return np.where(solution <= 0.5, 0.1 + solution + 0.2 * solution ** 2, solution - 0.5 / (1 - 0.5))
        elif self.map_name == "iterative":
            return np.sin(0.7 * np.pi / solution)
        elif self.map_name == "liebovitch":
            return np.where(solution <= 0.3, 0.5 * solution, np.where(solution <= 0.6, (0.6 - solution) / (0.6 - 0.3), 1 - 0.3 * (1 - solution)))
        elif self.map_name == "logistic":
            return 4 * solution * (1 - solution)
        elif self.map_name == "piecewise":
            return np.where(solution < 0.3, solution / 0.3, np.where(solution < 0.5, (solution - 0.3) / (0.5 - 0.3), (1 - 0.3 - solution) / (0.5 - 0.3)))
        elif self.map_name == "sawtooth":
            return (2 * solution) % 1
        elif self.map_name == "sine":
            return (4 / 4) * np.sin(np.pi * solution)
        elif self.map_name == "singer":
            return 1.07 * (7.86 * solution - 23.31 * solution ** 2 + 28.75 * solution ** 3 - 13.3 * solution ** 4)
        elif self.map_name == "sinusoidal":
            return 2.3 * solution ** 2 * np.sin(np.pi * solution)
        elif self.map_name == "tent":
            return np.where(solution < 0.7, solution / 0.7, (10 / 3) * (1 - solution))
        else:
            raise ValueError(f"Mapa caótico '{self.map_name}' no está definido.")