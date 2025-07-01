import numpy as np
from typing import List, Tuple, Callable
from itertools import product

class AbstractRuleInference:
    def __init__(self):
        self.primitive_rules = {
            'identity': lambda x: x,
            'invert': lambda x: 1 - x,
            'double': lambda x: np.minimum(x * 2, 1),
            'half': lambda x: x // 2,
            'add_one': lambda x: np.minimum(x + 1, 1),
            'subtract_one': lambda x: np.maximum(x - 1, 0)
        }
        self.composite_rules = {}

    def generate_composite_rules(self, max_depth: int = 2):
        for depth in range(2, max_depth + 1):
            for combo in product(self.primitive_rules.keys(), repeat=depth):
                rule_name = '_'.join(combo)
                self.composite_rules[rule_name] = self.create_composite_rule(combo)

    def create_composite_rule(self, rule_sequence: Tuple[str]) -> Callable:
        def composite_rule(x):
            for rule_name in rule_sequence:
                x = self.primitive_rules[rule_name](x)
            return x
        return composite_rule

    def infer_rule(self, input_grid: np.ndarray, output_grid: np.ndarray) -> Tuple[str, float]:
        best_rule = None
        best_score = -1

        all_rules = {**self.primitive_rules, **self.composite_rules}

        for rule_name, rule_func in all_rules.items():
            transformed = np.vectorize(rule_func)(input_grid)
            score = np.sum(transformed == output_grid) / output_grid.size
            if score > best_score:
                best_score = score
                best_rule = rule_name

        return best_rule, best_score

    def apply_rule(self, rule: str, grid: np.ndarray) -> np.ndarray:
        if rule in self.primitive_rules:
            return np.vectorize(self.primitive_rules[rule])(grid)
        elif rule in self.composite_rules:
            return np.vectorize(self.composite_rules[rule])(grid)
        else:
            raise ValueError(f"Unknown rule: {rule}")

# Example usage
inference = AbstractRuleInference()
inference.generate_composite_rules(max_depth=3)

input_grid = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
output_grid = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]])

inferred_rule, score = inference.infer_rule(input_grid, output_grid)
print(f"Inferred rule: {inferred_rule}, Score: {score}")

transformed_grid = inference.apply_rule(inferred_rule, input_grid)
print("Transformed grid:")
print(transformed_grid)
