import numpy as np
from typing import List, Dict, Tuple
from scipy import ndimage

class Object:
    def __init__(self, id: int, pixels: List[Tuple[int, int]], color: int):
        self.id = id
        self.pixels = pixels
        self.color = color
        self.calculate_properties()

    def calculate_properties(self):
        y, x = zip(*self.pixels)
        self.min_y, self.max_y = min(y), max(y)
        self.min_x, self.max_x = min(x), max(x)
        self.height = self.max_y - self.min_y + 1
        self.width = self.max_x - self.min_x + 1
        self.area = len(self.pixels)

class ObjectCentricAnalyzer:
    def __init__(self):
        self.objects = []

    def identify_objects(self, grid: np.ndarray) -> List[Object]:
        self.objects = []
        labeled_array, num_features = ndimage.label(grid > 0)
        
        for id in range(1, num_features + 1):
            object_pixels = np.argwhere(labeled_array == id)
            color = grid[object_pixels[0][0], object_pixels[0][1]]
            obj = Object(id, [tuple(pixel) for pixel in object_pixels], color)
            self.objects.append(obj)
        
        return self.objects

    def get_object_relations(self) -> List[dict]:
        relations = []
        for i, obj1 in enumerate(self.objects):
            for j, obj2 in enumerate(self.objects[i+1:], start=i+1):
                relation = {
                    'objects': (obj1.id, obj2.id),
                    'color_same': obj1.color == obj2.color,
                    'size_ratio': obj1.area / obj2.area if obj2.area != 0 else float('inf'),
                    'distance': self.calculate_distance(obj1, obj2)
                }
                relations.append(relation)
        return relations

    @staticmethod
    def calculate_distance(obj1: Object, obj2: Object) -> float:
        center1 = ((obj1.min_x + obj1.max_x) / 2, (obj1.min_y + obj1.max_y) / 2)
        center2 = ((obj2.min_x + obj2.max_x) / 2, (obj2.min_y + obj2.max_y) / 2)
        return np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)

    def apply_transformation(self, transformation: callable) -> np.ndarray:
        new_grid = np.zeros((10, 10), dtype=int)  # Assuming 10x10 grid for simplicity
        for obj in self.objects:
            transformed_obj = transformation(obj)
            for pixel in transformed_obj.pixels:
                if 0 <= pixel[0] < 10 and 0 <= pixel[1] < 10:
                    new_grid[pixel[0], pixel[1]] = transformed_obj.color
        return new_grid

# Example transformations
def enlarge_objects(obj: Object) -> Object:
    new_pixels = []
    for y, x in obj.pixels:
        new_pixels.extend([(y+dy, x+dx) for dy in [-1,0,1] for dx in [-1,0,1]])
    return Object(obj.id, list(set(new_pixels)), obj.color)

def move_objects_right(obj: Object) -> Object:
    new_pixels = [(y, x+1) for y, x in obj.pixels]
    return Object(obj.id, new_pixels, obj.color)

# Usage example
if __name__ == "__main__":
    analyzer = ObjectCentricAnalyzer()
    grid = np.zeros((10, 10), dtype=int)
    grid[1:3, 1:3] = 1  # Object 1
    grid[5:8, 5:8] = 2  # Object 2
    objects = analyzer.identify_objects(grid)
    relations = analyzer.get_object_relations()
    enlarged_grid = analyzer.apply_transformation(enlarge_objects)
    moved_grid = analyzer.apply_transformation(move_objects_right)
