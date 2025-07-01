import numpy as np
from scipy import ndimage

class SpatialReasoner:
    def __init__(self):
        self.transformations = {
            'identity': self.identity,
            'rotate_90': self.rotate_90,
            'rotate_180': self.rotate_180,
            'rotate_270': self.rotate_270,
            'flip_horizontal': self.flip_horizontal,
            'flip_vertical': self.flip_vertical,
            'transpose': self.transpose
        }

    def identity(self, grid):
        return grid.copy()

    def rotate_90(self, grid):
        return np.rot90(grid, k=1)

    def rotate_180(self, grid):
        return np.rot90(grid, k=2)

    def rotate_270(self, grid):
        return np.rot90(grid, k=3)

    def flip_horizontal(self, grid):
        return np.fliplr(grid)

    def flip_vertical(self, grid):
        return np.flipud(grid)

    def transpose(self, grid):
        return np.transpose(grid)

    def detect_symmetry(self, grid):
        symmetries = []
        if np.array_equal(grid, self.flip_horizontal(grid)):
            symmetries.append('horizontal')
        if np.array_equal(grid, self.flip_vertical(grid)):
            symmetries.append('vertical')
        if np.array_equal(grid, self.transpose(grid)):
            symmetries.append('diagonal')
        if np.array_equal(grid, self.rotate_180(grid)):
            symmetries.append('180_rotation')
        return symmetries

    def find_objects(self, grid):
        labeled, num_features = ndimage.label(grid > 0)
        objects = []
        for i in range(1, num_features + 1):
            obj = (labeled == i).astype(int)
            objects.append(obj)
        return objects

    def analyze_spatial_relations(self, grid):
        objects = self.find_objects(grid)
        relations = []
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects[i+1:], start=i+1):
                centroid1 = ndimage.measurements.center_of_mass(obj1)
                centroid2 = ndimage.measurements.center_of_mass(obj2)
                distance = np.linalg.norm(np.array(centroid1) - np.array(centroid2))
                angle = np.arctan2(centroid2[0] - centroid1[0], centroid2[1] - centroid1[1])
                relations.append({
                    'objects': (i, j),
                    'distance': distance,
                    'angle': angle
                })
        return relations

    def solve_spatial_task(self, input_grid, output_grid):
        best_transformation = None
        best_score = -1
        for name, transform in self.transformations.items():
            transformed = transform(input_grid)
            score = np.sum(transformed == output_grid) / output_grid.size
            if score > best_score:
                best_score = score
                best_transformation = name
        return best_transformation, best_score

if __name__ == "__main__":
    reasoner = SpatialReasoner()
    input_grid = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    output_grid = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    
    transformation, score = reasoner.solve_spatial_task(input_grid, output_grid)
    print(f"Best transformation: {transformation}, Score: {score}")
    
    symmetries = reasoner.detect_symmetry(input_grid)
    print(f"Symmetries: {symmetries}")
    
    relations = reasoner.analyze_spatial_relations(input_grid)
    print(f"Spatial relations: {relations}")
