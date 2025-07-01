import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

class MetaLearner:
    def __init__(self):
        self.meta_model = MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000)
        self.scaler = StandardScaler()
        self.task_embeddings = []
        self.transformations = []

    def extract_task_features(self, input_grid, output_grid):
        features = [
            np.mean(input_grid),
            np.std(input_grid),
            np.mean(output_grid),
            np.std(output_grid),
            np.sum(input_grid != output_grid) / input_grid.size,
        ]
        return np.array(features)

    def learn_transformation(self, input_grid, output_grid):
        def learned_transform(grid):
            diff = output_grid - input_grid
            return np.clip(grid + diff, 0, max(np.max(input_grid), np.max(output_grid)))
        return learned_transform

    def add_task(self, input_grid, output_grid):
        task_embedding = self.extract_task_features(input_grid, output_grid)
        self.task_embeddings.append(task_embedding)
        self.transformations.append(self.learn_transformation(input_grid, output_grid))

    def train_meta_model(self):
        X = self.scaler.fit_transform(self.task_embeddings)
        y = np.arange(len(self.transformations))
        self.meta_model.fit(X, y)

    def adapt_to_new_task(self, input_grid, output_grid):
        task_embedding = self.extract_task_features(input_grid, output_grid)
        X = self.scaler.transform([task_embedding])
        predicted_transform_index = int(round(self.meta_model.predict(X)[0]))
        return self.transformations[predicted_transform_index]

# Example usage
meta_learner = MetaLearner()
# Add tasks, train the meta-model, and adapt to new tasks as needed
