<div align="center">

<img src="assets/project-banner.svg" alt="Neural Network Layers in CUDA" width="100%">

# Experiment 5 — Neural Network Layers in CUDA

**A custom CUDA C++ forward pass, validated against a CPU implementation and benchmarked on an NVIDIA Tesla T4.**

![CUDA](https://img.shields.io/badge/CUDA-13.0-76B900?style=for-the-badge&logo=nvidia)
![C++](https://img.shields.io/badge/C%2B%2B-17%2B-00599C?style=for-the-badge&logo=cplusplus)
![GPU](https://img.shields.io/badge/GPU-Tesla%20T4-0F9D8A?style=for-the-badge)
![Status](https://img.shields.io/badge/Kernel%20Validation-3%2F3%20Passed-16A34A?style=for-the-badge)

<br>

| 3 CUDA kernels validated | 3 benchmark runs saved | 0.000000 max output difference |
|:---:|:---:|:---:|

</div>

---

## Project overview

This experiment implements the main computation steps of a small, two-layer neural-network **forward pass** in CUDA C++. It compares a CPU implementation with custom GPU kernels and checks that both paths produce matching outputs.

The GPU implementation contains three CUDA kernels:

- **Matrix multiplication + bias** — computes a dense layer.
- **ReLU** — applies the hidden-layer activation element by element.
- **Sigmoid** — applies the output activation element by element.

The same forward pass is implemented on the CPU to provide a reference for correctness and execution-time comparison.

> **Scope:** This is a forward-pass and performance experiment. It does not train a model or implement backpropagation.

## Results at a glance

<div align="center">

| Metric | Mean across 3 recorded runs |
|:--|--:|
| CPU forward-pass time | **3.1495 ms** |
| GPU kernel-only time | **0.03837 ms** |
| GPU end-to-end time | **0.15819 ms** |
| Mean recorded kernel-only speedup | **81.82×** |
| Mean recorded end-to-end speedup | **20.00×** |
| Maximum absolute CPU/GPU output difference | **0.000000** |

</div>

The distinction between the two GPU timings matters:

- **Kernel-only** measures the repeated CUDA forward-pass kernel launches.
- **End-to-end** includes host-to-device copies, GPU execution, synchronization, and device-to-host output retrieval.

The kernel-only speedup is therefore not the same as the complete end-to-end speedup. For this recorded workload, the mean end-to-end speedup was approximately **20.00×**.

## Network architecture

The notebook uses deterministic input and weight values and the following dimensions:

| Stage | Operation | Tensor shape |
|:--|:--|:--:|
| Input | Input batch | `256 × 128` |
| Hidden layer | Matrix multiplication + bias, then ReLU | `256 × 64` |
| Output layer | Matrix multiplication + bias, then Sigmoid | `256 × 10` |

```mermaid
flowchart LR
    A["Input batch<br/>256 × 128"] --> B["Dense layer<br/>W1 + bias"]
    B --> C["ReLU activation"]
    C --> D["Dense layer<br/>W2 + bias"]
    D --> E["Sigmoid activation"]
    E --> F["Output<br/>256 × 10"]
```

### CUDA execution design

| Kernel | Responsibility | Launch arrangement |
|:--|:--|:--|
| `matrixMulBiasKernel` | Dense matrix multiplication and bias addition | 2D grid, `16 × 16` threads per block |
| `reluKernel` | ReLU over a flattened array | 256 threads per block |
| `sigmoidKernel` | Sigmoid over a flattened array | 256 threads per block |

The forward pass launches the dense-layer kernel, applies ReLU, launches the second dense-layer kernel, and applies Sigmoid.

## Benchmark results

All plotted values below come from the three execution outputs saved in the notebook. The source measurements are available in [`results/benchmark_results.csv`](results/benchmark_results.csv).

<div align="center">

### 1. CPU vs GPU end-to-end time

<img src="graphs/01_cpu_vs_gpu_end_to_end.png" alt="CPU versus GPU end-to-end execution time" width="88%">

### 2. GPU kernel-only vs end-to-end time

<img src="graphs/02_gpu_kernel_vs_end_to_end.png" alt="GPU kernel-only and end-to-end timing" width="88%">

### 3. Kernel-only speedup

<img src="graphs/03_kernel_speedup.png" alt="Kernel-only speedup across three runs" width="88%">

### 4. End-to-end speedup

<img src="graphs/04_end_to_end_speedup.png" alt="End-to-end speedup across three runs" width="88%">

### 5. Mean execution time

<img src="graphs/05_mean_execution_time.png" alt="Mean CPU and GPU execution times" width="88%">

### 6. GPU timing gap

<img src="graphs/06_gpu_timing_gap.png" alt="Difference between end-to-end and kernel-only GPU timing" width="88%">

</div>

The timing gap in graph 6 is calculated as `GPU end-to-end time − GPU kernel-only time`. It is a derived comparison, not a separate profiler measurement.

### Recorded run values

| Run | CPU (ms) | GPU kernel-only (ms) | GPU end-to-end (ms) | Kernel speedup | End-to-end speedup |
|:--:|--:|--:|--:|--:|--:|
| 1 | 2.627647 | 0.034498 | 0.138950 | 76.17× | 18.91× |
| 2 | 3.456556 | 0.039741 | 0.151345 | 86.98× | 22.84× |
| 3 | 3.364299 | 0.040872 | 0.184281 | 82.31× | 18.26× |

Each timing in the program is averaged over **20 repetitions**. The table above records the three separate program executions saved in the notebook.

## Correctness and validation

The program tests each CUDA kernel before running the full forward pass.

| Validation | Result in recorded runs |
|:--|:--:|
| Matrix multiplication + bias kernel | ✅ PASSED |
| ReLU kernel | ✅ PASSED |
| Sigmoid kernel | ✅ PASSED |
| CPU and GPU full forward-pass outputs | ✅ MATCH |
| Maximum absolute output difference | `0.000000` |

The full CPU and GPU result comparison is performed element by element. The program reports a match when the maximum absolute difference is below its configured tolerance.

## Execution evidence

These are the screenshots captured from the VS Code Jupyter Notebook during the experiment. They are included as execution evidence, not recreated mockups.

### GPU and CUDA environment

<table>
<tr>
<td width="50%"><img src="screenshots/01-gpu-and-driver.png" alt="NVIDIA SMI output showing Tesla T4"></td>
<td width="50%"><img src="screenshots/02-cuda-toolchain-and-detection.png" alt="NVCC and CUDA availability output"></td>
</tr>
<tr>
<td align="center"><sub>NVIDIA driver, CUDA version and Tesla T4 detection</sub></td>
<td align="center"><sub>CUDA compiler, C++ compiler and PyTorch CUDA detection</sub></td>
</tr>
</table>

### Implementation and kernel validation

<table>
<tr>
<td width="50%"><img src="screenshots/03-cuda-source-generation.png" alt="CUDA source generation in notebook"></td>
<td width="50%"><img src="screenshots/04-cuda-source-inspection.png" alt="CUDA source inspection"></td>
</tr>
<tr>
<td width="50%"><img src="screenshots/05-activation-kernels.png" alt="ReLU and Sigmoid kernel source"></td>
<td width="50%"><img src="screenshots/06-kernel-test-structure.png" alt="CUDA kernel and test function inspection"></td>
</tr>
</table>

<details>
<summary><strong>View all three benchmark execution screenshots</strong></summary>
<br>

**Run 1**

<img src="screenshots/07-benchmark-run-01.png" alt="First CUDA benchmark output" width="100%">

**Run 2**

<img src="screenshots/08-benchmark-run-02.png" alt="Second CUDA benchmark output" width="100%">

**Run 3**

<img src="screenshots/09-benchmark-run-03.png" alt="Third CUDA benchmark output" width="100%">

</details>

## Environment recorded by the notebook

| Component | Recorded environment |
|:--|:--|
| GPU | NVIDIA Tesla T4 |
| NVIDIA-SMI version | `580.82.07` |
| Driver version | `580.82.07` |
| CUDA version reported by NVIDIA-SMI | `13.0` |
| CUDA compiler (`nvcc`) | `13.0.88` |
| GNU C++ compiler | `g++ 13.3.0` |
| Batch size | `256` |
| Input / hidden / output sizes | `128 / 64 / 10` |
| Repetitions per timing | `20` |

These are the versions and settings visible in the submitted notebook outputs. Different hardware, drivers, compiler builds, and runtime environments can produce different timings.

## Repository structure

```text
CUDA-Neural-Network-Experiment-5/
├── README.md
├── .gitignore
├── run.sh
│
├── src/
│   └── neural_network.cu
│
├── notebooks/
│   └── exp5_neural_network.ipynb
│
├── results/
│   ├── benchmark_results.csv
│   └── benchmark_summary.json
│
├── graphs/
│   ├── README.md
│   ├── 01_cpu_vs_gpu_end_to_end.png
│   ├── 02_gpu_kernel_vs_end_to_end.png
│   ├── 03_kernel_speedup.png
│   ├── 04_end_to_end_speedup.png
│   ├── 05_mean_execution_time.png
│   └── 06_gpu_timing_gap.png
│
├── screenshots/
│   ├── 01-gpu-and-driver.png
│   ├── 02-cuda-toolchain-and-detection.png
│   ├── 03-cuda-source-generation.png
│   ├── 04-cuda-source-inspection.png
│   ├── 05-activation-kernels.png
│   ├── 06-kernel-test-structure.png
│   ├── 07-benchmark-run-01.png
│   ├── 08-benchmark-run-02.png
│   └── 09-benchmark-run-03.png
│
└── assets/
    └── project-banner.svg
```

## Build and run

### Requirements

- An NVIDIA GPU supported by the installed CUDA Toolkit.
- A compatible NVIDIA driver.
- CUDA Toolkit with `nvcc` available on `PATH`.
- A C++ compiler supported by that CUDA Toolkit.
- A Linux/WSL shell for the included `run.sh` helper.

### Option A — Run the helper script

From the project root:

```bash
chmod +x run.sh
./run.sh
```

### Option B — Compile manually

```bash
nvcc -O2 src/neural_network.cu -o neural_network
./neural_network
```

The executable is intentionally excluded from Git. It is generated locally by the build command.

### Inspect the saved notebook

Open [`notebooks/exp5_neural_network.ipynb`](notebooks/exp5_neural_network.ipynb) in VS Code or Jupyter to review the original cells and their saved outputs.

## Reproducibility notes

- Inputs and weights are generated deterministically in the C++ program.
- The timing loop repeats each forward pass 20 times before reporting an average.
- GPU warm-up is performed before the recorded GPU timings.
- The notebook stores three separate program outputs; the graphs are generated from those exact recorded values.
- GPU kernel-only and end-to-end timings measure different portions of the execution path and should not be compared as if they were identical metrics.

## Git commands

Create an empty GitHub repository, copy its HTTPS or SSH URL, then run these commands from this project directory:

```bash
git init
git add .
git commit -m "Add CUDA neural network experiment with benchmarks"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

Replace `YOUR_REPOSITORY_URL` with the URL of your own GitHub repository.

---

<div align="center">

**Experiment 5 · Neural Network Layers in CUDA**

Built with CUDA C++ · Benchmarked on NVIDIA Tesla T4

<sub>Benchmark figures and screenshots are documented alongside the original executed notebook.</sub>

</div>
