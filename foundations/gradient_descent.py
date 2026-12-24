class Solution:
    def get_minimizer(self, iterations: int, learning_rate: float, init: int) -> float:
        # Objective function: f(x) = x^2
        # Derivative:         f'(x) = 2x
        # Update rule:        x = x - learning_rate * f'(x)
        # Round final answer to 5 decimal places
        x = init
        for i in range(iterations):
            grad = 2*x
            if grad==0:
                return round(x,5)
            x = x - learning_rate*(grad)
        return round(x,5)
            
