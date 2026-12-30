# Parallel CNN training on CIFAR-10

ML System Optimization · Group 102

The [submission notebook](CIFAR10_MLSO_Group_102_Simple_T3_Submission.ipynb) compares serial training, synchronous data parallelism and a hybrid of data and pipeline parallelism on CPU. It includes the code, correctness checks, timing tables and convergence plots. You can read the saved outputs without retraining.

## Recorded comparison

The three designs train the same 24,234-parameter CNN for 50 epochs on all 50,000 training images. These measurements come from one paired run on a MacBook Air M2 with seed 102.

| Design | Training workers | Training time | Speedup | Final test accuracy |
|---|---:|---:|---:|---:|
| E0 · Serial | 1 | 795.97 s | 1.00× | 79.78% |
| E1 · Data parallel | 4 | 315.18 s | 2.53× | 79.71% |
| E2 · Data and pipeline parallel | 4 | 284.56 s | 2.80× | 79.35% |

The hybrid design used two replicas with two pipeline stages each. It completed training **9.71% faster than E1** and finished 0.43 percentage points below the serial baseline in test accuracy. Training times include batch preparation and synchronization. They exclude setup and test evaluation.

## Reproduce the comparison

1. Open the [submission notebook](CIFAR10_MLSO_Group_102_Simple_T3_Submission.ipynb) in Jupyter or VS Code with a Python 3.13 kernel.
2. Install the dependencies listed in section 3.1. The workers need PyTorch with Gloo, local loopback access and shared memory.
3. Set `CIFAR10_ROOT` if the dataset is outside `~/Downloads/data`. Torchvision downloads CIFAR-10 on first use.
4. Restart the kernel and run all cells. The three designs rotate execution order each epoch. Timings vary by machine and system load.

The notebook is self-contained. No separate training scripts, pretrained weights or experiment logs are required.
