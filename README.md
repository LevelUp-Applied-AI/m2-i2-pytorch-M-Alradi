[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YUvA8hIt)
# Integration 2 — PyTorch: Housing Price Prediction

**Module 2 — Programming for AI & Data Science**

See the [Module 2 Integration Task Guide](https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-2/learner/integration-guide) for full instructions.

---

## What the model predicts 

- The model predicts house price in JOD (price_jod).
- It uses 5 input features:
  - area_sqm (size of the house)
  - bedrooms
  - floor
  - age_years
  - distance_to_center_km

## Training configuration 

- Epochs: 500–1000
- Learning rate: 0.001–0.01
- Optimizer: Adam
- Loss function: MSELoss (Mean Squared Error)
- Target: Test MAE < 10,000 JOD

## Training outcome 

- Best configuration:
  - Learning rate = 0.001
  - Hidden size = 256
  - Epochs = 1000
  - Train loss = 1.62e-11
  - Test loss = 0.206
  - Test MAE = 4,407 JOD
  - Test R² = 0.73
  - Training time ≈ 3.8 s
- Increasing hidden size and epochs consistently improved MAE and R².
- MAE is now well below the target of 10,000 JOD, showing the model is predicting apartment prices with
  useful accuracy.

## Observations

- Normalizing features and rescaling predictions were critical to achieving realistic price outputs.
- Larger hidden sizes (256 neurons) and more epochs (1000) helped the model converge effectively.
- Even with small learning rates (0.001), the model learns well with proper normalization.
- Further improvement could involve:
  - Adding more hidden layers or neurons
  - Experimenting with advanced optimizers
  - Feature engineering (log-transforming prices, creating interaction features)

## Key Learning

- Scaling matters: Without normalization and rescaling, predictions were previously orders of magnitude off.
- Systematic grid search works: Exploring learning rates, hidden sizes, and epochs reveals clear patterns.
- MAE < 10,000 achieved: Now the model is accurate enough to support apartment pricing decisions.