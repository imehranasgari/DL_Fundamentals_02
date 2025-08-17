# Advanced Neural Network Regularization & Learning Rate Scheduling with Keras

This project demonstrates my ability to implement **advanced neural network training techniques** in Keras, focusing on **regularization**, **optimizer tuning**, and **learning rate scheduling** to improve generalization and stability in image classification tasks. The experiments are applied to the **Fashion MNIST** dataset and intentionally explore multiple strategies rather than optimizing for a single maximum-accuracy model.

---

## 1️⃣ Problem Statement and Goal of Project

**Task:** Multi-class classification of 28×28 grayscale fashion images into 10 categories.
**Challenges:**

* Preventing overfitting in deep dense networks.
* Selecting optimal learning rates and optimizers for stable training.
* Applying regularization and kernel constraints to improve model robustness.

**Goal:**

* Implements and compares multiple learning rate scheduling techniques.
* Explores various optimizer configurations.
* Demonstrates overfitting mitigation methods including **L1/L2**, **Dropout**, and **Max-Norm**.

---

## 2️⃣ Solution Approach

### Model Definition

* **Input Layer**: Flattened 28×28 grayscale images.
* **Hidden Layers**: Multiple Dense layers with ELU activations and He Normal initialization.
* **Output Layer**: Dense(10) with Softmax activation.

### Learning Rate Scheduling Experiments

1. **Power LR** – gradually decays learning rate according to a power function.
2. **Exponential LR** – applies an exponential decay formula.
3. **Piecewise LR** – sets different constant learning rates at specified epoch boundaries.
4. **1Cycle LR** – cyclic learning rate schedule that increases then decreases LR for faster convergence.

### Optimizer Experiments

* Tested multiple optimizers including SGD with momentum, Adam, and RMSProp,...
* Compared convergence speed, stability, and final validation accuracy.

### Regularization & Overfitting Control

* **L1 and L2 Regularization** – penalizes large weights to prevent over-complexity.
* **Dropout** – randomly drops connections to improve generalization.
* **Max-Norm Constraint** – limits the norm of weight vectors to avoid weight explosion.

---

## 3️⃣ Technologies & Libraries

* Python (Jupyter Notebook)
* TensorFlow 2.x / Keras
* NumPy
* Matplotlib

---

## 4️⃣ Dataset Description

**Fashion MNIST**

* 60,000 training images, 10,000 test images.
* 10 categories (e.g., 0: T-shirt/top, 9: Ankle boot).
* 28×28 grayscale pixel format.

---

## 5️⃣ Installation & Execution Guide

```bash
# Clone repository
git clone https://github.com/your-repo/advanced-nn-regularization-keras.git
cd advanced-nn-regularization-keras

# Install dependencies
pip install tensorflow matplotlib numpy

# Launch notebook
jupyter notebook Ch02.ipynb
```

Run cells in sequence to load data, build models, train, and evaluate.

---

## 6️⃣ Key Results / Performance

* Each learning rate schedule and optimizer configuration was trained and compared.
* Observations were made on stability, convergence, and generalization improvements.
* The notebook emphasizes **methodology over final accuracy**, as the purpose is to demonstrate applied deep learning skills.

---

## 7️⃣ Sample Outputs

```python
# Example learning rate schedule output
Epoch 1: lr=0.01
Epoch 10: lr=0.005
...
```

Visualizations of LR changes and training curves are included in the notebook.

---

## 8️⃣ Additional Learnings / Reflections

* Scheduling learning rates can drastically influence convergence speed and final accuracy.
* Regularization techniques like L2 and Max-Norm significantly reduce overfitting without major performance penalties.
* The **1Cycle LR** method often yields faster convergence compared to static LR schedules.
* This project reinforced my ability to experiment with training parameters and analyze their effects systematically.

---

## 👤 Author

**Mehran Asgari**
📧 **Email:** [imehranasgari@gmail.com](mailto:imehranasgari@gmail.com)
💻 **GitHub:** [https://github.com/imehranasgari](https://github.com/imehranasgari)

---

## 📄 License

This project is licensed under the Apache 2.0 License – see the `LICENSE` file for details.

---

💡 *Some interactive outputs (e.g., plots, widgets) may not display correctly on GitHub. If so, please view this notebook via [nbviewer.org](https://nbviewer.org) for full rendering.*

---

