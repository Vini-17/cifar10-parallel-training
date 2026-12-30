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

E2 saved **30.62 seconds (9.71%)** compared with E1 and finished 0.43 percentage points below the serial baseline in test accuracy. Training times include batch preparation and synchronization. They exclude setup and test evaluation.

### Why E2 finished first

| Four-worker design | Compute per step | Communication per step | Parallel efficiency |
|---|---:|---:|---:|
| E1 | 13.905 ms | 1.948 ms | 63.14% |
| E2 | 11.734 ms | 2.606 ms | 69.93% |

E2 spent 2.171 ms less on computation per worker per step, outweighing the extra 0.658 ms spent communicating. These averages include time waiting for other workers, so speedup is calculated from total elapsed training time.

E2 met the goal of keeping accuracy loss below one percentage point. It fell short of the 2.9× speedup and 80% accuracy targets. The comparison covers one seed on one machine.

## How the hybrid pipeline works

E2 divides a full batch of 128 images between two replicas. Each replica sends eight micro-batches of eight images through two workers.

```text
                           activations
Replica A · 64 images   W0 ───────────▶ W1
                           ◀───────────
                            gradients

                           activations
Replica B · 64 images   W2 ───────────▶ W3
                           ◀───────────
                            gradients
```

The early worker always runs the first convolution block. The late worker always runs the third block and classifier. To balance the work, the late worker also runs the middle block on micro-batches 1, 4 and 6. The early worker runs it on the other five.

Workers sum gradients for each block in shared memory before updating the weights. They divide by the actual batch size, including the final batch of 80 images.

## Reproduce the comparison

1. Open the [submission notebook](CIFAR10_MLSO_Group_102_Simple_T3_Submission.ipynb) in Jupyter or VS Code with a Python 3.13 kernel.
2. Install the dependencies listed in section 3.1. The workers need PyTorch with Gloo, local loopback access and shared memory.
3. Set `CIFAR10_ROOT` if the dataset is outside `~/Downloads/data`. Torchvision downloads CIFAR-10 on first use.
4. Restart the kernel and run all cells. The three designs rotate execution order each epoch. Timings vary by machine and system load.

The notebook is self-contained. No separate training scripts, pretrained weights or experiment logs are required.
