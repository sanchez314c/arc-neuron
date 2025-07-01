import numpy as np
from typing import List, Tuple, Dict
from scipy.spatial.distance import cosine
from collections import defaultdict

class AnalogicalReasoner:
    def __init__(self):
        self.case_base = []
        self.feature_extractors = [
            self.color_distribution,
            self.object_count,
            self.symmetry_score,
            self.connectivity_score
        ]

    def add_case(self, input_grid: np.ndarray, output_grid: np.ndarray):
        case = {
            'input': input_grid,
            'output': output_grid,
            'features': self.extract_features(input_grid, output_grid)
        }
        self.case_base.append(case)

    def extract_features(self, input_grid: np.ndarray, output_grid: np.ndarray) -> Dict[str, float]:
        features = {}
        for extractor in self.feature_extractors:
            feature_name = extractor.__name__
            features[f'input_{feature_name}'] = extractor(input_grid)
            features[f'output_{feature_name}'] = extractor(output_grid)
            features[f'diff_{feature_name}'] = features[f'output_{feature_name}'] - features[f'input_{feature_name}']
        return features

    def color_distribution(self, grid: np.ndarray) -> float:
        unique, counts = np.unique(grid, return_counts=True)
        return np.std(counts / np.sum(counts))

    def object_count(self, grid: np.ndarray) -> int:
        from scipy.ndimage import label
        labeled, num_features = label(grid)
        return num_features

    def symmetry_score(self, grid: np.ndarray) -> float:
        h_sym = np.all(grid == np.fliplr(grid))
        v_sym = np.all(grid == np.flipud(grid))
        return int(h_sym) + int(v_sym)

    def connectivity_score(self, grid: np.ndarray) -> float:
        from scipy.ndimage import generate_binary_structure, binary_erosion
        eroded = binary_erosion(grid, generate_binary_structure(2, 1)).astype(int)
        return np.sum(eroded) / np.sum(grid) if np.sum(grid) > 0 else 0

    def find_analogous_cases(self, input_grid: np.ndarray, output_grid: np.ndarray, k: int = 3) -> List[Dict]:
        query_features = self.extract_features(input_grid, output_grid)
        
        similarities = []
        for case in self.case_base:
            sim = self.compute_similarity(query_features, case['features'])
            similarities.append((case, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [case for case, _ in similarities[:k]]

    def compute_similarity(self, features1: Dict[str, float], features2: Dict[str, float]) -> float:
        vec1 = [features1[k] for k in sorted(features1.keys())]
        vec2 = [features2[k] for k in sorted(features2.keys())]
        return 1 - cosine(vec1, vec2)

    def apply_analogy(self, source_input: np.ndarray, source_output: np.ndarray, target_input: np.ndarray) -> np.ndarray:
        diff = source_output - source_input
        return np.clip(target_input + diff, 0, np.max(target_input))

    def solve_by_analogy(self, input_grid: np.ndarray) -> np.ndarray:
        analogous_cases = self.find_analogous_cases(input_grid, input_grid)  # Using input as placeholder for output
        if not analogous_cases:
            return input_grid  # Return input if no analogous cases found
        
        best_case = analogous_cases[0]
        return self.apply_analogy(best_case['input'], best_case['output'], input_grid)

# Example usage
reasoner = AnalogicalReasoner()

# Add some cases to the case base
reasoner.add_case(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, 1]]))
reasoner.add_case(np.array([[1, 1], [0, 0]]), np.array([[0, 0], [1, 1]]))
reasoner.add_case(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]))

# Create a new problem
new_input = np.array([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
])

print("New Input:")
print(new_input)

solution = reasoner.solve_by_analogy(new_input)
print("\nProposed Solution:")
print(solution)

# Find and display analogous cases
analogous_cases = reasoner.find_analogous_cases(new_input, solution)
print("\nAnalogous Cases:")
for i, case in enumerate(analogous_cases):
    print(f"\nCase {i + 1}:")
    print("Input:")
    print(case['input'])
    print("Output:")
    print(case['output'])
    print("Similarity Score:", reasoner.compute_similarity(
        reasoner.extract_features(new_input, solution),
        case['features']
    ))
