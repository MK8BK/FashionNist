import matplotlib.pyplot as plt

train_losses = [
    2.297,
    2.292,
    2.278,
    2.269,
    2.242,
    2.231,
    2.229,
    2.204,
    2.189,
    2.149,
    2.170,
    2.128,
    2.132,
    2.114,
    2.077,
    2.020,
    2.004,
    1.988,
    1.919,
    1.917,
    1.899,
    1.782,
    1.811,
    1.789,
    1.825,
    1.736,
    1.737,
    1.644,
    1.619,
    1.471,
    1.497,
    1.535,
    1.440,
    1.417,
    1.350,
    1.314,
    1.296,
    1.312,
    1.350,
    1.273,
    1.246,
    1.333,
    1.149,
    1.258,
    1.204,
    1.192,
    1.251,
    1.243,
    1.065,
    1.009,
    1.096,
    1.008,
    1.138,
    1.026,
    1.057,
    0.933,
    0.957,
    1.051,
    0.941,
    1.024,
    0.898,
    1.125,
    0.865,
    0.905,
    0.959,
    0.800,
    1.022,
    0.859,
    0.700,
    0.809,
]

plt.plot(list(range(1, len(train_losses)+1)), train_losses, label="Loss")
plt.xlabel("Batch number")
plt.ylabel("Loss")
plt.title("Loss on the train set during training")
plt.legend()
plt.show()

epochs = 7
accuracies = [45.95, 61.89, 63.28, 64.27, 64.92, 64.89, 66.38]

test_losses = [2.162, 1.902, 1.528, 1.248, 1.078, 0.973, 0.901]

plt.plot(list(range(1, epochs+1)), accuracies, label="Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.ylim((0, 100.0))
plt.title("Accuracy on test set during training")
plt.legend()
plt.show()

plt.plot(list(range(1, epochs+1)), test_losses, label="Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Loss on test set during training")
plt.legend()
plt.show()