
<!-- README.md is generated from README.Rmd. Please edit that file -->

# torchdann

<!-- badges: start -->

[![R-CMD-check](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml)
[![Codecov test
coverage](https://codecov.io/gh/gmcmacran/torchdann/branch/main/graph/badge.svg)](https://app.codecov.io/gh/gmcmacran/torchdann?branch=main)
[![CRAN
status](https://www.r-pkg.org/badges/version/torchdann)](https://cran.r-project.org/package=torchdann)
<!-- badges: end -->

Hastie and Tibshirani’s Discriminant Adaptive Nearest Neighbor
Classification in R, built on [torch](https://torch.mlverse.org/) so
prediction runs on a GPU or the CPU.

## Package Introduction

In k nearest neighbors, the shape of the neighborhood is usually
circular. Discriminant Adaptive Nearest Neighbor (dann) is a variation
of k nearest neighbors where the shape of the neighborhood is data
driven. The neighborhood is elongated along class boundaries and shrunk
in the orthogonal direction. See [Discriminant Adaptive Nearest Neighbor
Classification](https://web.stanford.edu/~hastie/Papers/dann_IEEE.pdf)
by Hastie and Tibshirani.

Models:

- dann
- sub_dann

This package implements the dann and sub-dann models described in
section 4.1 of the publication. Each test point gets its own
neighborhood shape, which makes dann expensive to predict with.
torchdann predicts many test points at once in batches, on an NVIDIA GPU
(CUDA), an Apple GPU (MPS) or the CPU.

## Installation

Install torchdann from CRAN, then download the LibTorch libraries torch
runs on. That second step is needed once per machine.

``` r
install.packages("torchdann")
torch::install_torch()
```

Or the development version from GitHub:

``` r
# install.packages("pak")
pak::pak("gmcmacran/torchdann")
```

## Example 1: dann

Arguments:

- k - The number of nearest neighbors used to classify a point.
  Identical to k in standard k nearest neighbors.
- neighborhood_size - The number of nearest neighbors used to estimate a
  good shape for the neighborhood.
- epsilon - Softening parameter. Usually has the least effect on
  performance.

In this example, data is simulated. The overall trend is a circle inside
a square.

``` r
knitr::opts_chunk$set(echo = TRUE, fig.width = 10, fig.height = 10)
library(torchdann)
library(dplyr, warn.conflicts = FALSE)
library(ggplot2)
library(mlbench)

set.seed(1)

# Create training data
train <- mlbench.circle(500, 2) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "Y")
train <- train |>
  mutate(Y = as.numeric(Y))

ggplot(train, aes(x = X1, y = X2, colour = as.factor(Y))) +
  geom_point() +
  labs(title = "Train Data", colour = "Y")
```

<img src="man/figures/README-Circle-1.png" alt="" width="100%" />

To train a model, call dann.

``` r
model <- dann(formula = Y ~ X1 + X2, data = train, k = 5, neighborhood_size = 50, epsilon = 1)
```

To get class predictions, call predict with type equal to “class”.

``` r
# Create test data
test <- mlbench.circle(500, 2) |>
  tibble::as_tibble()
colnames(test) <- c("X1", "X2", "Y")
test <- test |>
  mutate(Y = as.numeric(Y))

yhat <- predict(object = model, new_data = test, type = "class")
yhat
#> # A tibble: 500 × 1
#>    .pred_class
#>    <fct>      
#>  1 2          
#>  2 2          
#>  3 1          
#>  4 2          
#>  5 2          
#>  6 2          
#>  7 1          
#>  8 1          
#>  9 2          
#> 10 1          
#> # ℹ 490 more rows
```

To get probabilities, call predict with type equal to “prob”.

``` r
yhat <- predict(object = model, new_data = test, type = "prob")
yhat
#> # A tibble: 500 × 2
#>    .pred_1 .pred_2
#>      <dbl>   <dbl>
#>  1     0       1  
#>  2     0.2     0.8
#>  3     1       0  
#>  4     0       1  
#>  5     0       1  
#>  6     0       1  
#>  7     1       0  
#>  8     1       0  
#>  9     0       1  
#> 10     1       0  
#> # ℹ 490 more rows
```

## Example 2: sub_dann

dann struggles when unrelated variables are intermingled with
informative ones. sub_dann deals with this by projecting the data onto a
lower dimensional subspace and then running dann on that subspace. In
general, it does better than dann in this situation.

Arguments:

- k - The number of nearest neighbors used to classify a point.
  Identical to k in standard k nearest neighbors.
- neighborhood_size - The number of nearest neighbors used to estimate a
  good shape for the neighborhood.
- epsilon - Softening parameter. Usually has the least effect on
  performance.
- weighted - Should the individual between class covariance matrices be
  weighted? FALSE matches the original publication.
- sphere - Type of covariance matrix used to sphere the data.
- numDim - The number of dimensions to project the predictor variables
  on to.

In the example below, 2 variables are related to the outcome and 5 are
not.

``` r
######################
# Circle data with unrelated variables
######################
set.seed(1)
train <- mlbench.circle(500, 2) |>
  tibble::as_tibble()
colnames(train)[1:3] <- c("X1", "X2", "Y")

# Add 5 unrelated variables
train <- train |>
  mutate(
    U1 = runif(500, -1, 1),
    U2 = runif(500, -1, 1),
    U3 = runif(500, -1, 1),
    U4 = runif(500, -1, 1),
    U5 = runif(500, -1, 1)
  )

test <- mlbench.circle(500, 2) |>
  tibble::as_tibble()
colnames(test)[1:3] <- c("X1", "X2", "Y")

# Add 5 unrelated variables
test <- test |>
  mutate(
    U1 = runif(500, -1, 1),
    U2 = runif(500, -1, 1),
    U3 = runif(500, -1, 1),
    U4 = runif(500, -1, 1),
    U5 = runif(500, -1, 1)
  )
```

For sub_dann, the dimension of the subspace should be chosen based on
the number of large eigenvalues. The graph suggests 2 (the correct
answer).

``` r
knitr::opts_chunk$set(echo = TRUE, fig.width = 10, fig.height = 10)
set.seed(1)
graph_eigenvalues(
  formula = Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5,
  data = train,
  neighborhood_size = 50,
  weighted = FALSE,
  sphere = "mcd"
)
```

<img src="man/figures/README-graph-1.png" alt="" width="100%" />

``` r
dann_model <- dann(
  formula = Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5,
  data = train,
  k = 3,
  neighborhood_size = 50,
  epsilon = 1
)

# numDim based on large eigenvalues
# weighted, sphere, and neighborhood_size kept consistent between sub_dann and graph_eigenvalues
# sphere = "mcd" is random, so the same seed gives the same subspace as the graph
set.seed(1)
sub_dann_model <- sub_dann(
  formula = Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5,
  data = train,
  k = 3,
  neighborhood_size = 50,
  epsilon = 1,
  weighted = FALSE,
  sphere = "mcd",
  numDim = 2
)
```

As expected, the dann model fit on all seven variables has the lower
AUC.

``` r
library(yardstick)
dann_yhat <- predict(object = dann_model, new_data = test, type = "prob")
dann_yhat <- test |>
  select(Y) |>
  bind_cols(dann_yhat)
roc_auc(data = dann_yhat, truth = Y, event_level = "first", .pred_1)
#> # A tibble: 1 × 3
#>   .metric .estimator .estimate
#>   <chr>   <chr>          <dbl>
#> 1 roc_auc binary         0.864
```

sub_dann, fit on the two dimensional subspace, does better.

``` r
sub_dann_yhat <- predict(object = sub_dann_model, new_data = test, type = "prob")
sub_dann_yhat <- test |>
  select(Y) |>
  bind_cols(sub_dann_yhat)
roc_auc(data = sub_dann_yhat, truth = Y, event_level = "first", .pred_1)
#> # A tibble: 1 × 3
#>   .metric .estimator .estimate
#>   <chr>   <chr>          <dbl>
#> 1 roc_auc binary         0.930
```

## Devices and speed

Both models take two more arguments, which can also be passed to predict
to override them for one call.

- device - Where to predict. “auto” (the default) uses a CUDA GPU if
  there is one, then an Apple GPU, then the CPU. Also “cpu”, “cuda”,
  “cuda:1”, “mps”.
- batch_size - Test points predicted together. NULL (the default) sizes
  batches from `options(torchdann.memory_budget)`, in bytes: 4e9 on CUDA
  and 1e9 elsewhere.

``` r
predict(model, test, type = "prob", device = "cpu", batch_size = 256)
```

On the CPU, `dann_set_threads()` sets how many threads torch uses.

Prediction time for 2,000 test points with k = 5 and a neighborhood size
of `max(N / 5, 50)`, on an RTX 5090 and a 16-thread CPU (seconds, median
of three runs):

| Training rows | Predictors | GPU   | CPU   |
|---------------|------------|-------|-------|
| 1,000         | 10         | 0.010 | 0.022 |
| 1,000         | 50         | 0.015 | 0.115 |
| 10,000        | 10         | 0.013 | 0.119 |
| 10,000        | 50         | 0.023 | 0.395 |
| 100,000       | 10         | 0.075 | 1.28  |
| 100,000       | 50         | 0.213 | 13.7  |

Neighborhoods smaller than about the number of predictors are slower.
Their covariance matrices are singular, and the fallback that handles
them runs on the CPU when there are more than 32 predictors.

Most of the work runs in float32, which GPUs run many times faster than
float64. The steps where float32 is not accurate enough (inverting each
neighborhood’s covariance matrix and ranking the final k neighbors) run
in float64, except on Apple GPUs, which have no float64. In benchmarks,
at least 99.9% of predicted probabilities agreed with a float64
computation to within 1e-4.

Fitted models hold only plain R objects, so they can be saved with
`saveRDS()` and sent to parallel workers.

## Related package

The [dann](https://github.com/gmcmacran/dann) package implements the
same models in C++ for the CPU, with the same function names and
arguments. When both packages are attached, one masks the other. Call
`torchdann::dann()` or `dann::dann()` to choose.
