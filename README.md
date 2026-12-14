
<!-- README.md is generated from README.Rmd. Please edit that file -->

# torchdann <a><img src="man/figures/logo.png" align="right" height="138" alt="a nametag" /></a>

<!-- badges: start -->

[![R-CMD-check](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/gmcmacran/torchdann/actions/workflows/R-CMD-check.yaml)
[![Codecov test
coverage](https://codecov.io/gh/gmcmacran/torchdann/branch/main/graph/badge.svg)](https://app.codecov.io/gh/gmcmacran/torchdann?branch=main)
[![CRAN
status](https://www.r-pkg.org/badges/version/torchdann)](https://cran.r-project.org/package=torchdann)
<!-- badges: end -->

An implementation of Hastie and Tibshirani’s Discriminant Adaptive
Nearest Neighbor Classification in R, built on
[torch](https://torch.mlverse.org/) so prediction can run on a GPU or
the CPU.

`torchdann` provides the same modeling arguments and defaults as
[`dann`](https://CRAN.R-project.org/package=dann), plus controls for the
device and prediction batch size. GPU prediction can be substantially
faster, while CPU performance also benefits from batched tensor
operations. The tradeoff is the additional LibTorch dependency. The
package uses R’s native
[`torch`](https://cran.r-project.org/package=torch), so Python is not
required.

Fitted models store ordinary R objects rather than torch tensors, so
they can be serialized with `saveRDS()` and used by parallel workers.
Predictions are returned as tibbles that follow tidymodels conventions.

``` r
install.packages("torchdann")
# LibTorch is normally installed automatically in an interactive session.
# If needed, install it manually:
torch::install_torch()
```

GPU prediction uses CUDA on supported NVIDIA hardware or MPS on
supported Macs. Other systems use the CPU.

## Package Introduction

In k nearest neighbors, the shape of the neighborhood is usually
circular. Discriminant Adaptive Nearest Neighbor (dann) is a variation
of k nearest neighbors where the shape of the neighborhood is
data-driven. The neighborhood is elongated along class boundaries and
shrunk in the orthogonal direction. See [Discriminant Adaptive Nearest
Neighbor
Classification](https://web.stanford.edu/~hastie/Papers/dann_IEEE.pdf)
by Hastie and Tibshirani.

Models:

- dann
- sub_dann

This package implements the dann and sub-dann models described in
section 4.1 of the publication.

## Example 1: `dann()`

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

Fit the model with `dann()`.

``` r
model <- dann(formula = Y ~ X1 + X2, data = train, k = 5, neighborhood_size = 50, epsilon = 1)
```

Use `predict()` with `type = "class"` for class predictions.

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

Use `type = "prob"` for class probabilities.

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

## Example 2: `sub_dann()`

dann struggles when unrelated variables are intermingled with
informative ones. sub_dann deals with this by projecting the data onto a
lower-dimensional subspace and then calling dann on that subspace. In
general, it does better than dann in this situation.

Arguments:

- k - The number of nearest neighbors used to classify a point.
  Identical to k in standard k nearest neighbors.
- neighborhood_size - The number of nearest neighbors used to estimate a
  good shape for the neighborhood.
- epsilon - Softening parameter. Usually has the least effect on
  performance.
- weighted - Should the individual between-class covariance matrices be
  weighted? FALSE matches the original publication.
- sphere - Type of covariance matrix used to sphere the data.
- numDim - The number of dimensions onto which to project the predictor
  variables.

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

# Choose numDim from the large eigenvalues.
# Keep weighted, sphere, and neighborhood_size consistent with graph_eigenvalues().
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

## Hardware Considerations

Both models accept two hardware-related arguments. They can also be
passed to `predict()` to override the stored values for one call.

- `device`: Where prediction runs. `"auto"` (the default) selects CUDA,
  then MPS, then the CPU. Use `"cpu"`, `"cuda"`, `"cuda:<n>"`, or
  `"mps"` to request a specific backend. The value is resolved when
  prediction begins.
- `batch_size`: Number of test observations processed together. `NULL`
  (the default) sizes batches from `options(torchdann.memory_budget)`,
  measured in bytes. The default budget is 4e9 on CUDA and 1e9
  elsewhere.

``` r
predict(model, test, type = "prob", device = "cpu", batch_size = 256)
```

On the CPU, `dann_set_threads()` controls torch’s global intra-operation
thread pool. It does not affect GPU prediction.

## Tidymodels

The [tidydann](https://CRAN.R-project.org/package=tidydann) package adds
this package to the tidymodels ecosystem. Consider tidymodels for model
tuning and metric calculations.
