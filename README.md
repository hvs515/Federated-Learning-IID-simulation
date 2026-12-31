# Federated Learning on CIFAR-10 (IID simulation)

<a href="https://colab.research.google.com/github/hvs515/Federated-Learning-IID-simulation/blob/main/FedIID.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

A PyTorch simulation of Federated Averaging (FedAvg). 100 simulated clients train one shared ResNet-18 on CIFAR-10, and only model weights are exchanged, never images. After 24 communication rounds the shared model reaches **64.4% test accuracy**.

Everything is in one notebook: [FedIID.ipynb](FedIID.ipynb).

## How a round works

1. The server picks 10 of the 100 clients at random.
2. Each picked client copies the global model and trains it on its own 500 images for 5 epochs.
3. The server averages the 10 returned models, weighted by how many samples each client trained on.
4. The averaged model is tested on the 10,000 CIFAR-10 test images.

The split is IID: the 50,000 training images are shuffled once and cut into 100 equal parts, so every client has roughly the same mix of classes. This is the easiest case for FedAvg. Each client's data is a small random sample of the whole dataset, so local training pulls every client in a similar direction and averaging the results works well.

## Configuration

| Setting | Value |
|---|---|
| Model | torchvision ResNet-18, trained from scratch, 10-class output layer |
| Clients | 100 in total, 10 per round |
| Data per client | 500 images (480 used per epoch, because incomplete batches are dropped) |
| Local training | 5 epochs, batch size 32, SGD with learning rate 0.01 and momentum 0.9 |
| Augmentation | Random crop with 4-pixel padding, horizontal flip |
| Aggregation | Weighted average of all weights and BatchNorm statistics |
| Seed | 42 |

## Results

| Round | 1 | 3 | 5 | 10 | 15 | 20 | 24 |
|---|---|---|---|---|---|---|---|
| Test accuracy | 10.0% | 29.0% | 43.8% | 52.7% | 56.2% | 61.6% | **64.4%** |
| Test loss | 2.32 | 1.89 | 1.53 | 1.32 | 1.27 | 1.12 | 1.04 |

The notebook is set to 30 rounds, but its saved output ends at round 24, so that is the last result reported here. Accuracy was still rising at that point: it gained 3.8 points over the last five rounds.

## Run it

Open the notebook in Colab with the badge above, choose a GPU runtime and run all cells. CIFAR-10 downloads automatically. It also runs on a CPU, as the saved run did, but much more slowly.

To run it locally, install `torch`, `torchvision`, `numpy` and `matplotlib`, then open `FedIID.ipynb` in Jupyter.

## Limitations

- **No non-IID split.** Real clients usually hold skewed data, which pulls their local models apart and makes averaging less effective. This notebook doesn't test that.
- **No centralised baseline.** Without the same model trained on all the data in one place, the results don't show how much accuracy federated training costs.
- **The network isn't adapted to small images.** ResNet-18's first two layers were designed for ImageNet and shrink a 32×32 image to 8×8 before the first residual block, which discards detail and probably limits accuracy.
- **One run, one seed**, so there is no estimate of how much the results vary.
