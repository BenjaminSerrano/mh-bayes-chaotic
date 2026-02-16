class OptimizationModel:
    def __init__(self):
        self.dim: int = None
        self.instanceName: str = None
        self.type_of_objetive: str = None
        self.variable_type: str = None

    def check_constraints(self, x) -> bool:
        return True  # if true means that constraints are met

    def isFirstBetterThanSecond(self, firstFitness, secondFitness):
        return

    def objetive_function(self, x):
        return

    def initSolution(self):
        return

    def set_array_in_bounds(self, x, x_real):
        return

    def repair_solution(self, x, x_real):
        return

    def set_value_in_bounds(self, value_in_dim, lb_dim, ub_dim):
        return

    def get_value_in_continuous_bounds(self, integer_value_dim, real_solution, lb_dim, ub_dim):
        return
