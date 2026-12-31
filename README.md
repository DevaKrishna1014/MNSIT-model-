# MNIST Digit Classifier: a Deep MLP with Batch Norm, Trained and Diagnosed from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DevaKrishna1014/MNSIT-model-/blob/main/MNIST_Deep_Learning_Project_1_.ipynb)

My first deep learning project. A fully connected network (MLP) in PyTorch that classifies handwritten digits from MNIST. The goal was less to get a record accuracy and more to **understand how a network trains**: initialization, normalization, activation statistics and gradient flow.

**Final test accuracy: 96.47% (5788 / 6000), test loss 0.1230.**

---

## 1. Problem

- **Task:** multi-class image classification, 10 classes (digits 0 to 9).
- **Input:** a 28x28 grayscale image, flattened to a vector of 784 values in [0, 1].
- **Output:** 10 logits, one per digit. The predicted digit is the `argmax`.
- **Loss:** cross-entropy (`nn.CrossEntropyLoss`, which takes raw logits).
- **Metric:** accuracy, plus loss to see how confident the model is.

## 2. Data and splits

MNIST train set (60,000 images), split randomly with a fixed seed:

| Split | Share | Images |
|---|---|---|
| Train | 70% | 42,000 |
| Validation | 20% | 12,000 |
| Test | 10% | 6,000 |

The validation set was used to monitor training. The test set was used only for final evaluation. The official 10,000-image MNIST test set was not used. The test split here is carved from the 60,000 training images.

Preprocessing: `ToTensor()` only (pixels scaled to [0, 1]).

## 3. Model

```
Input (784)
  -> Linear(784, 256)
  -> 4 x [ BatchNorm1d(256) -> Tanh -> Linear(256, 256) ]
  -> BatchNorm1d(256) -> Tanh
  -> Linear(256, 10)            # logits
```

- 6 `Linear` layers in total (5 hidden, 1 output).
- **Initialization:** Kaiming normal (`fan_in`, tanh gain) for every `Linear` weight, zero biases, BatchNorm weight = 1 and bias = 0.
- **Why BatchNorm before Tanh:** it keeps the pre-activations at a controlled scale, so tanh neither saturates nor stays in its linear region. Training does not depend on getting the initialization perfect.

## 4. Training setup

| Setting | Value |
|---|---|
| Optimizer | SGD (no momentum) |
| Learning rate | 0.01 |
| Batch size | 30 |
| Epochs | 10 |
| Seed | 42 (torch, numpy, random, CUDA, and the data split) |
| Device | GPU if available (Colab) |

## 5. Results

### Training curve

| Epoch | Train loss | Val loss | Val accuracy |
|---|---|---|---|
| 1 | 0.4523 | 0.2653 | 92.37% |
| 2 | 0.2536 | 0.2130 | 93.88% |
| 3 | 0.1987 | 0.1834 | 94.62% |
| 4 | 0.1631 | 0.1658 | 94.97% |
| 5 | 0.1373 | 0.1514 | 95.49% |
| 6 | 0.1167 | 0.1420 | 95.82% |
| 7 | 0.1013 | 0.1347 | 95.92% |
| 8 | 0.0863 | 0.1277 | 96.22% |
| 9 | 0.0760 | 0.1267 | 96.34% |
| 10 | 0.0663 | 0.1226 | 96.28% |

Validation loss kept falling through all 10 epochs. By the end the train loss (0.066) is clearly below the validation loss (0.123). The model is starting to fit the training set better than unseen data, so training much longer without regularization would likely start to overfit.

### Final test evaluation (model in `eval()` mode, no gradients)

- **Test accuracy: 96.4667%** (5788 / 6000)
- **Test loss: 0.1230**

### Stability check: 10 random test subsets

To see how much accuracy moves with the particular images chosen, I evaluated the trained model on 10 random subsets of 1,000 test images:

- Mean **96.65%**, std **0.50**, min **95.5%**, max **97.2%**

A single 1,000-image sample can shift accuracy by about +/-1 point, so differences smaller than that between runs are not meaningful.

## 6. Diagnosis: is the network training healthily?

After training, I took one validation batch, ran a forward and backward pass in eval mode, and recorded two things at each of the 5 Tanh layers: the **activations** and the **gradients flowing back through them** (post-activation gradients).

![Activation distributions](images/activations.png)
![Post-activation gradient distributions](images/gradients.png)

**What I saw**

- **Activations:** the values are spread across the range [-1, 1] with mass towards both ends (a U shape), and the layers look similar to each other. This is what BatchNorm followed by tanh produces: the inputs to tanh are normalized (roughly unit-scale), so a good share of values land in the flatter parts of tanh.
- **Gradients:** a sharp spike at 0 with heavy tails, with the layers overlapping in scale. There is no sign that the gradients shrink toward zero in earlier layers (vanishing) or grow (exploding).

**Why the gradient spike at 0 is expected**

- After training, most examples are classified correctly with small error, so most gradient entries are tiny.
- The loss is averaged over the batch, which divides each example's gradient by the batch size.
- A few hard or misclassified examples produce large gradients, which stretch the histogram and create the heavy tails.
- Passing through tanh multiplies the gradient by `tanh'(x) <= 1`, which shrinks it further where tanh is saturated.

**Caveats (what this diagnosis does not show)**

- It is a snapshot from **one batch at the end of training**, not a record of how activations and gradients evolved. I did not log histograms at intermediate epochs.
- The model was in eval mode, so BatchNorm used its running statistics, not the batch statistics used during training.
- Only post-activation gradients were plotted, not weight gradients.

## 7. Depth experiment

My first version was much deeper (50 hidden layers of width 784), and it plateaued at roughly 95% accuracy even after about 19 epochs. Reducing it to the current 5 hidden layers of width 256 trained faster and did better.

My understanding of why: in a very deep plain MLP, the signal and gradient must pass through many matrix multiplications and nonlinearities, so small per-layer distortions compound and the optimization problem becomes much harder (the degradation problem that skip connections / ResNets were designed to fix).

> **TODO (add exact numbers):** accuracy/loss of the 50-layer run after N epochs, from the saved notebook output.

## 8. Optimizer experiments

> **TODO:** add a small table of the optimizers/learning rates I tried (e.g. SGD vs momentum vs Adam) with their final validation accuracy. If I did not log them, rerun them.

| Optimizer | LR | Epochs | Val accuracy |
|---|---|---|---|
| SGD (final) | 0.01 | 10 | 96.28% |
| ... | ... | ... | ... |

## 9. Failure cases

> **TODO:** show 5 misclassified test images with predicted vs true label, and for each one a one-line explanation of why the model was confused (e.g. an ambiguous 4 / 9, a 1 written like a 7, a sloppy 5).

## 10. Limitations and what I would do next

- An MLP flattens the image and ignores its 2D structure. A **CNN** would likely reach about 99% on MNIST. Moving to one is the natural next step.
- Plain SGD with no learning-rate schedule. Momentum/Adam and a schedule would speed up convergence.
- No data augmentation or dropout, and no explicit regularization.
- Diagnostics were run once at the end. Next time I will log activation and gradient statistics every few epochs.
- The official MNIST test set (10,000 images) is not used, so the number here is not directly comparable to published results.

## 11. What I learned

- **Initialization matters:** the scale of weights controls the scale of activations layer by layer (Kaiming: about `1/sqrt(fan_in)`, times a gain for tanh).
- **BatchNorm** keeps activations controlled throughout training, not only at the start. In eval mode it uses running statistics, so `model.eval()` matters.
- **Reading histograms:** activation and gradient histograms say more about training health than the loss alone.
- **Deeper is not automatically better** for plain MLPs.

## 12. Reproduce

1. Open the notebook in Colab with the badge above (a GPU runtime is optional).
2. Run all cells from top to bottom. MNIST is downloaded automatically.
3. Everything is seeded (`seed = 42`), so results should be close to those above. GPU nondeterminism can cause small differences.

Requirements: `torch`, `torchvision`, `numpy`, `matplotlib`.

## 13. Notes on how this was made

I designed the architecture, training setup and diagnostics and decided what to measure. I used an AI assistant (ChatGPT) to help write PyTorch and Matplotlib code from my specifications, and Claude as a tutor to check my understanding of the concepts. I am working on being able to write the training and evaluation loop from scratch myself.
