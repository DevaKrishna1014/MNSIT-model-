# MNIST Digit Classifier (Deep MLP + Batch Norm)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DevaKrishna1014/MNSIT-model-/blob/main/MNIST_Deep_Learning_Project_1_.ipynb)

My first deep learning project: a fully connected network in PyTorch that reads handwritten digits.
The goal was to understand how a network trains, not to chase a record score.

**Test accuracy: 96.47% (5788 / 6000)**

---

## 1. Problem, Data and Model

**Problem**

- Task: classify 28x28 grayscale images into 10 digits (0 to 9).
- Input: the image flattened into 784 values between 0 and 1.
- Output: 10 scores (logits), and the largest one is the predicted digit.
- Loss: cross-entropy.

**Data**

MNIST training images (60,000), split randomly with a fixed seed:

| Split | Share | Images |
|---|---|---|
| Train | 70% | 42,000 |
| Validation | 20% | 12,000 |
| Test | 10% | 6,000 |

The test split is taken from these 60,000 images. The official 10,000-image test set is not used.

**Model**

```
Linear(784 -> 256)
4 x [ BatchNorm -> Tanh -> Linear(256 -> 256) ]
BatchNorm -> Tanh
Linear(256 -> 10)
```

- Weights: Kaiming normal initialization, biases set to 0.
- Batch norm sits before every tanh to keep the values at a healthy scale.

**Training**

| Setting | Value |
|---|---|
| Optimizer | SGD |
| Learning rate | 0.01 |
| Batch size | 30 |
| Epochs | 10 |
| Seed | 42 |

---

## 2. Evaluation

**Training progress**

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.4523 | 0.2653 | 92.37% |
| 5 | 0.1373 | 0.1514 | 95.49% |
| 10 | 0.0663 | 0.1226 | 96.28% |

Validation loss kept falling for all 10 epochs. At the end, train loss (0.066) is lower than validation loss (0.123), so the model is just starting to fit the training data better than new data.

**Final test result** (eval mode, no gradients)

- Accuracy: **96.47%** (5788 / 6000)
- Loss: **0.1230**

**Stability check**

I tested on 10 random subsets of 1,000 test images.

- Mean 96.65%, std 0.50, range 95.5% to 97.2%.
- A 1,000-image sample can move accuracy by about 1 point, so smaller differences are not meaningful.

---

## 3. Diagnosis

After training, I ran one validation batch forward and backward and looked at the 5 tanh layers.

### Activations: neatly distributed

![Activation distributions](images/activations.png)

By the end of training, all 5 layers are spread nicely across -1 to 1 and look alike.
Nothing is collapsed to zero or stuck at the edges.
This is what batch norm before tanh gives us.

### Gradients: close to zero

![Gradient distributions](images/gradients.png)

The gradients form a sharp spike at 0, with a few large values on the sides.
This is expected because the model has learned: most examples are already classified well, so there is little error left to correct.
The layers have similar scales, so there is no sign of vanishing or exploding gradients.

*Limits of this check: it is one batch at the end of training, in eval mode, and shows only gradients after the activations.*

---

## 4. Fine-tuning: Depth Experiment

I first trained a **50-layer** network for fun, to see what depth does.
It stopped improving at about 95% accuracy, even after roughly 19 epochs.
Then I switched to the **5-layer** network above, which trained faster and scored higher.

**Why the 50-layer network struggled (my reasoning):**

- **Depth:** the signal and gradient pass through 50 layers, and small errors add up at each step. Deep plain networks are hard to optimize, which is why skip connections (ResNets) exist.
- **SGD:** plain SGD with a small fixed learning rate and no momentum makes slow progress on a network this deep.

I did not run the diagnostics on the 50-layer model, so this is my explanation and not something I measured.

---

## 5. Next Steps

- Try a CNN, which uses the image structure and should reach around 99%.
- Try momentum or Adam, and a learning-rate schedule.
- Log activations and gradients every few epochs, not only at the end.

---

## 6. Run It

Open the notebook in Colab and run all cells from top to bottom. MNIST downloads automatically.
Needs: `torch`, `torchvision`, `numpy`, `matplotlib`.

*Note: I wrote the design and experiments myself and used ChatGPT to help write some PyTorch and Matplotlib code, and Claude to check my understanding of the concepts.*
