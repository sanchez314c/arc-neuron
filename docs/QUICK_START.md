# Quick Start

## Run the CLI

```bash
cd neuron_v0.0.1
pip install -r requirements.txt
python neuron.py
```

Or use the shell launcher:

```bash
chmod +x neuron_v0.0.1/run-neuron.sh
./neuron_v0.0.1/run-neuron.sh
```

## What you'll see

```
Welcome to the N.E.U.R.O.N. ARC Challenge Solver!
Enter your ARC task in the following format:
Input grid, followed by a blank line, then the expected output grid.
Use numbers separated by spaces for each row, and new lines for each row.
Enter 'quit' to exit.

Enter the input grid:
```

## Enter a task

Type a grid row by row, space-separated. Hit Enter twice (blank line) to submit.

Example - a 3x3 binary grid:

```
Enter the input grid:
0 1 0
1 0 1
0 1 0
[blank line]

Enter the expected output grid:
1 0 1
0 1 0
1 0 1
[blank line]
```

The system runs the input through 5 NeuronEnsemble instances (1,000 neurons each, 10 processing steps per ensemble) and prints:

```
N.E.U.R.O.N. Solution:
[output grid]

Expected Output:
[your expected grid]
```

Type `quit` (then blank line) to exit.

## Using individual modules

Each module is a standalone script. Run any of them directly:

```bash
cd neuron_v0.0.1
python 1_system_2_reasoning.py
python 2_object_centric_approach.py
python 5_generative_test_framework.py
# etc.
```

Each file has a `__main__` block or inline example at the bottom that demonstrates its core class.

## Quick import example

```python
import numpy as np
from neuron_v0_0_1.5_generative_test_framework import GenerativeTestFramework, flip_horizontal, flip_vertical, rotate_90, invert_colors, grid_similarity

framework = GenerativeTestFramework()
framework.add_transformation(flip_horizontal)
framework.add_transformation(rotate_90)
framework.set_evaluation_function(grid_similarity)

input_grid = np.array([[1, 0], [0, 1]])
output_grid = np.array([[0, 1], [1, 0]])
solution = framework.solve(input_grid, output_grid)
print(solution)
```

Note: module filenames start with numbers, so direct import requires renaming or using `importlib`.
