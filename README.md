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

- Epochs: 100
- Learning rate: 0.01
- Optimizer: Adam
- Loss function: MSELoss (Mean Squared Error)

## Training outcome 

The loss decreased.
It started around 1,950,656,128 and ended around 1,943,618,176.

## One behavioral observation 

- The loss decreased very slowly and stayed very high.
- Also, the predictions are extremely small (around 60–120) compared to actual prices (30,000–80,000+ JOD), which shows the model is not learning the correct scale of prices.
