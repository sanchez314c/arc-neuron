import numpy as np
from typing import List, Dict, Tuple
from collections import deque

class PerceptionModule:
    def __init__(self):
        self.feature_detectors = {
            'color': self.detect_colors,
            'shape': self.detect_shapes,
            'pattern': self.detect_patterns
        }

    def detect_colors(self, grid: np.ndarray) -> Dict[int, int]:
        unique, counts = np.unique(grid, return_counts=True)
        return dict(zip(unique, counts))

    def detect_shapes(self, grid: np.ndarray) -> List[Dict]:
        from scipy.ndimage import label
        labeled, num_features = label(grid)
        shapes = []
        for i in range(1, num_features + 1):
            shape = np.where(labeled == i)
            shapes.append({
                'size': len(shape[0]),
                'centroid': (np.mean(shape[0]), np.mean(shape[1]))
            })
        return shapes

    def detect_patterns(self, grid: np.ndarray) -> List[str]:
        patterns = []
        if np.array_equal(grid, np.fliplr(grid)):
            patterns.append('horizontal_symmetry')
        if np.array_equal(grid, np.flipud(grid)):
            patterns.append('vertical_symmetry')
        if np.all(np.diag(grid) == grid[0, 0]):
            patterns.append('diagonal_pattern')
        return patterns

    def perceive(self, grid: np.ndarray) -> Dict:
        perception = {}
        for feature, detector in self.feature_detectors.items():
            perception[feature] = detector(grid)
        return perception

class ReasoningModule:
    def __init__(self):
        self.rules = [
            self.color_change_rule,
            self.shape_transform_rule,
            self.pattern_application_rule
        ]

    def color_change_rule(self, input_perception: Dict, output_perception: Dict) -> callable:
        input_colors = input_perception['color']
        output_colors = output_perception['color']
        if input_colors != output_colors:
            def transform(x):
                for old_color, new_color in zip(input_colors.keys(), output_colors.keys()):
                    x[x == old_color] = new_color
                return x
            return transform
        return None

    def shape_transform_rule(self, input_perception: Dict, output_perception: Dict) -> callable:
        input_shapes = input_perception['shape']
        output_shapes = output_perception['shape']
        if len(input_shapes) == len(output_shapes):
            scale_x = output_shapes[0]['size'] / input_shapes[0]['size']
            if all(os['size'] / is_['size'] == scale_x for os, is_ in zip(output_shapes, input_shapes)):
                def transform(grid):
                    return np.kron(grid, np.ones((int(scale_x), int(scale_x))))
                return transform
        return None

    def pattern_application_rule(self, input_perception: Dict, output_perception: Dict) -> callable:
        input_patterns = set(input_perception['pattern'])
        output_patterns = set(output_perception['pattern'])
        new_patterns = output_patterns - input_patterns
        if 'horizontal_symmetry' in new_patterns:
            return lambda x: np.hstack((x, np.fliplr(x)))
        elif 'vertical_symmetry' in new_patterns:
            return lambda x: np.vstack((x, np.flipud(x)))
        return None

    def infer_rule(self, input_grid: np.ndarray, output_grid: np.ndarray) -> callable:
        input_perception = perception_module.perceive(input_grid)
        output_perception = perception_module.perceive(output_grid)
        for rule in self.rules:
            transform = rule(input_perception, output_perception)
            if transform and np.array_equal(transform(input_grid), output_grid):
                return transform
        return lambda x: x  # Identity transform if no rule is found

class WorkingMemory:
    def __init__(self, capacity: int = 5):
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)

    def add(self, item: Dict):
        self.memory.append(item)

    def get_recent(self, n: int = None) -> List[Dict]:
        if n is None or n > len(self.memory):
            return list(self.memory)
        return list(self.memory)[-n:]

class AttentionMechanism:
    def __init__(self, working_memory: WorkingMemory):
        self.working_memory = working_memory

    def focus(self, grid: np.ndarray) -> Tuple[np.ndarray, Dict]:
        perception = perception_module.perceive(grid)
        self.working_memory.add({'grid': grid, 'perception': perception})
        
        # Simple attention mechanism: focus on the most recent perception
        return grid, perception

class CognitiveArchitecture:
    def __init__(self):
        self.perception = PerceptionModule()
        self.reasoning = ReasoningModule()
        self.working_memory = WorkingMemory()
        self.attention = AttentionMechanism(self.working_memory)

    def solve_arc_task(self, input_grid: np.ndarray, output_grid: np.ndarray) -> callable:
        focused_input, input_perception = self.attention.focus(input_grid)
        focused_output, output_perception = self.attention.focus(output_grid)
        
        transform = self.reasoning.infer_rule(focused_input, focused_output)
        return transform

    def apply_to_new_task(self, new_input: np.ndarray) -> np.ndarray:
        focused_input, _ = self.attention.focus(new_input)
        recent_memories = self.working_memory.get_recent(2)
        if len(recent_memories) >= 2:
            prev_input = recent_memories[-2]['grid']
            prev_output = recent_memories[-1]['grid']
            transform = self.reasoning.infer_rule(prev_input, prev_output)
            return transform(focused_input)
        return focused_input  # Return input if not enough memories

# Example usage
perception_module = PerceptionModule()
cognitive_arch = CognitiveArchitecture()

# Training example
train_input = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
])

train_output = np.array([
    [1, 0, 1, 1, 0, 1],
    [0, 1, 0, 0, 1, 0],
    [1, 0, 1, 1, 0, 1]
])

print("Training Input:")
print(train_input)
print("\nTraining Output:")
print(train_output)

transform = cognitive_arch.solve_arc_task(train_input, train_output)

# New task
new_input = np.array([
    [0, 1, 0],
    [1, 0, 1],
    [0, 1, 0]
])

print("\nNew Input:")
print(new_input)

solution = cognitive_arch.apply_to_new_task(new_input)

print("\nProposed Solution:")
print(solution)
