# Linear Regression Health Costs Calculator

A neural-network regression project from the freeCodeCamp Machine Learning with Python curriculum. The original notebook prepares insurance data, trains a TensorFlow/Keras model, and evaluates predictions against a held-out test set.

## Problem and objective

Predict medical insurance expenses from tabular attributes and check whether the model's test mean absolute error is below the challenge threshold of 3,500.

## Data

The notebook downloads insurance.csv from the freeCodeCamp project-data URL. The dataset is not included in this repository.

## Model and implementation

The notebook one-hot encodes the sex, smoker, and region columns, splits the data 80/20 into train/test sets, normalizes numeric inputs with a Keras Normalization layer, and trains a dense neural network (128 → 64 → 32 → 1 units, ReLU, Adam optimizer, MSE loss) for 200 epochs.

## Results

Measured by actually executing the notebook end-to-end:

- Train/test split: 1,070 training rows, 268 test rows (11 features after one-hot encoding).
- **Test set Mean Absolute Error: $3,491.33** — under the challenge's 3,500 threshold.
- The notebook's own check prints **"You passed the challenge. Great job!"**

## Run

Install the packages below and open Health_Costs_Regression.ipynb in Jupyter or Google Colab. Run cells in order. The data-download cell uses wget.

## Dependencies

See requirements.txt. Package versions have not been pinned. The notebook also installs tensorflow/docs for plotting and model-history helpers.

## References

- freeCodeCamp Machine Learning with Python: https://www.freecodecamp.org/learn/machine-learning-with-python/
- Original project data: https://cdn.freecodecamp.org/project-data/health-costs/insurance.csv

## Future improvements

Track reproducible experiment settings, compare against a linear baseline, and report metrics across repeated splits.
