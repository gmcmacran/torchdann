# torchdann

<!-- badges: start -->
[![R-CMD-check](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml)
[![Codecov test coverage](https://codecov.io/gh/gmcmacran/torchdann/branch/main/graph/badge.svg)](https://app.codecov.io/gh/gmcmacran/torchdann?branch=main)
<!-- badges: end -->

A [torch](https://torch.mlverse.org/) implementation of Discriminant Adaptive
Nearest Neighbor classification ([Hastie and Tibshirani,
1996](https://web.stanford.edu/~hastie/Papers/dann_IEEE.pdf)), the method in the
[dann](https://github.com/gmcmacran/dann) package.

`torchdann` uses the same function names and arguments as dann: `dann()`,
`sub_dann()`, `dann_set_threads()` and `dann_get_threads()`. Prediction
processes test observations in batches and runs on the CPU or a GPU.

Because the names match, attaching both packages masks one with the other.
Use `torchdann::dann()` and `dann::dann()` when both are loaded. Fitted models
have classes `torch_dann` and `torch_sub_dann`, so each package's `predict()`
method still finds its own models.

## Installation

```r
install.packages("torch")
torch::install_torch()
# NVIDIA GPU on Linux: also install the CUDA runtime package matching LibTorch
install.packages("cuda12.8", repos = c("https://mlverse.r-universe.dev", "https://cloud.r-project.org"))

# then, from the package directory
devtools::install()
```

## Usage

```r
library(torchdann)
library(mlbench)

set.seed(1)
train <- as.data.frame(mlbench.circle(1000, 2))
colnames(train) <- c("X1", "X2", "Y")
test <- as.data.frame(mlbench.circle(1000, 2))
colnames(test) <- c("X1", "X2", "Y")

model <- dann(Y ~ X1 + X2, train, k = 5, neighborhood_size = 50)
predict(model, test, "class")
predict(model, test, "prob")

# Force a device or batch size for one call
predict(model, test, device = "cpu", batch_size = 256)
```

### Arguments beyond dann's

| Argument     | Default     | Meaning |
|--------------|-------------|---------|
| `device`     | `"auto"`    | `"auto"` (CUDA, then MPS, then CPU, resolved at predict time), `"cpu"`, `"cuda"`, `"cuda:<n>"`, `"mps"` |
| `batch_size` | `NULL`      | Test rows per batch; `NULL` sizes batches from `options(torchdann.memory_budget)` (bytes; default 4e9 on CUDA, 1e9 elsewhere) |

### Precision

There is no precision argument. The costly passes over the training data run
in float32, which GPUs run many times faster than float64. The matrix
inversion, ill-conditioned neighborhoods and the final ranking of the k
nearest neighbors use float64 (float32 on MPS, which has none). Results match
dann up to rounding: in every benchmark case below, at least 99.9% of rows had
class probabilities within 1e-4 of dann's.

### Speed

`bench/benchmark.R`: 2,000 test points, k = 5, an RTX 5090 and a 16-thread
CPU. Seconds (median of three runs for torchdann), with the speedup over
`dann::dann()`.

With dann's default neighborhood size, `max(N / 5, 50)`:

| Training rows | Predictors | dann | GPU | CPU |
|---|---|---|---|---|
| 1,000   | 10 | 0.036 | 0.010 (4x)  | 0.022 (1.6x) |
| 1,000   | 50 | 0.157 | 0.015 (10x) | 0.115 (1.4x) |
| 10,000  | 10 | 0.339 | 0.013 (26x) | 0.119 (2.8x) |
| 10,000  | 50 | 1.19  | 0.023 (52x) | 0.395 (3.0x) |
| 100,000 | 10 | 4.14  | 0.075 (55x) | 1.28 (3.2x) |
| 100,000 | 50 | 14.9  | 0.213 (70x) | 13.7 (1.1x) |

With a neighborhood of 50:

| Training rows | Predictors | dann | GPU | CPU |
|---|---|---|---|---|
| 1,000   | 50 | 0.134 | 0.193 (0.7x) | 0.371 (0.4x) |
| 10,000  | 10 | 0.316 | 0.012 (26x)  | 0.064 (4.9x) |
| 10,000  | 50 | 1.09  | 0.199 (5.5x) | 0.562 (1.9x) |
| 100,000 | 10 | 3.99  | 0.044 (91x)  | 0.686 (5.8x) |
| 100,000 | 50 | 11.3  | 0.282 (40x)  | 4.23 (2.7x) |

The slow case is a neighborhood smaller than about the number of predictors
(or a predictor that is constant within neighborhoods). Its covariance matrix
is singular, so it falls back to an eigendecomposition that runs on the CPU
when there are more than 32 predictors.

The first `predict()` in a session loads GPU kernels (about 0.07 seconds),
which matters only for very small predictions.

## How it differs from dann

* Results match dann up to rounding (see Precision). Ties in distance are
  also broken by torch rather than by dann's (distance, class frequency,
  class) ordering, so data with tied distances can give different
  predictions.
* `torchdann::sub_dann()` finds the subspace with `fpc::ncoord()` at fit time,
  as dann does, but predicts without refitting an inner model. Use
  `dann::graph_eigenvalues()` to choose `numDim`.
* `torchdann::dann_set_threads()` sets torch's global CPU thread count, unlike
  `dann::dann_set_threads()`, which only affects dann. There is no
  `dann_has_openmp()`; `dann_torch_available()` reports whether torch can run.
* Fitted models hold only plain R objects, so they can be saved with
  `saveRDS()` and used by parallel tuning workers.
