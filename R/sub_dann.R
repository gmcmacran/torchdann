#################
# constructor
#################
#' @keywords internal
new_sub_dann <- function(X, Y, k, neighborhood_size, epsilon, weighted, sphere, numDim, levels,
                         subspace, device, batch_size, blueprint) {
  validate_dann_fields(X, Y, k, neighborhood_size, epsilon, levels)
  validate_torch_fields(device, batch_size)
  validate_subspace_args(weighted, sphere)
  check_scalar_whole(numDim, "numDim", 1)
  if (numDim > ncol(X)) {
    stop("'numDim' should be at most the number of predictors.", call. = FALSE)
  }

  hardhat::new_model(
    X = X,
    Y = Y,
    k = k,
    neighborhood_size = neighborhood_size,
    epsilon = epsilon,
    weighted = weighted,
    sphere = sphere,
    numDim = numDim,
    levels = levels,
    subspace = subspace,
    device = device,
    batch_size = batch_size,
    blueprint = blueprint,
    class = "torch_sub_dann"
  )
}

#' @keywords internal
validate_subspace_args <- function(weighted, sphere) {
  if (length(weighted) != 1 || !is.logical(weighted) || is.na(weighted)) {
    stop("'weighted' should be TRUE or FALSE.", call. = FALSE)
  }
  if (length(sphere) != 1 || !is.character(sphere) || !(sphere %in% c("mve", "mcd", "classical", "none"))) {
    stop("'sphere' should be one of mve, mcd, classical or none.", call. = FALSE)
  }
  invisible(TRUE)
}

#################
# training function
#################
#' @keywords internal
sub_dann_impl <- function(predictors, outcomes, k, neighborhood_size, epsilon, weighted, sphere, numDim, levels) {
  # Discriminant coordinates are found once, at fit time, exactly as dann does.
  subspace <- fpc::ncoord(
    xd = predictors, clvecd = outcomes,
    nn = neighborhood_size, weighted = weighted,
    sphere = sphere, countmode = 999999999999999
  )

  list(
    X = predictors,
    Y = outcomes,
    k = k,
    neighborhood_size = neighborhood_size,
    epsilon = epsilon,
    weighted = weighted,
    sphere = sphere,
    numDim = numDim,
    levels = levels,
    subspace = subspace
  )
}

#################
# bridge
#################
#' @keywords internal
sub_dann_bridge <- function(processed, k, neighborhood_size, epsilon, weighted, sphere, numDim,
                            device, batch_size) {
  validate_torch_fields(device, batch_size)
  # Checked before fpc::ncoord() runs, which otherwise fails with a less
  # helpful match.arg() error.
  validate_subspace_args(weighted, sphere)
  check_fit_data(processed)

  predictors <- as.matrix(processed$predictors)
  hardhat::validate_predictors_are_numeric(predictors)
  check_finite_predictors(predictors)

  outcomes <- processed$outcomes[[1]]
  hardhat::validate_outcomes_are_univariate(outcomes)
  enc <- encode_outcome(outcomes)

  params <- fix_sub_dann_params(k, neighborhood_size, epsilon, numDim, predictors)

  fit <- sub_dann_impl(
    predictors, enc$Y, params$k, params$neighborhood_size, params$epsilon,
    weighted, sphere, params$numDim, enc$levels
  )

  new_sub_dann(
    X = fit$X,
    Y = fit$Y,
    k = fit$k,
    neighborhood_size = fit$neighborhood_size,
    epsilon = fit$epsilon,
    weighted = fit$weighted,
    sphere = fit$sphere,
    numDim = fit$numDim,
    levels = fit$levels,
    subspace = fit$subspace,
    device = device,
    batch_size = batch_size,
    blueprint = processed$blueprint
  )
}

#################
# User interface
#################
#' @title Discriminant Adaptive Nearest Neighbor With Subspace Reduction
#' @inheritParams dann
#' @param weighted Should the between class covariance matrices be weighted? FALSE matches the publication. Passed to [fpc::ncoord()].
#' @param sphere Type of covariance matrix used to sphere the data. One of "mcd", "mve", "classical", or "none". Passed to [fpc::ncoord()].
#' @param numDim Number of dimensions in the subspace dann is fit on. [graph_eigenvalues()] helps choose a value.
#' @return An S3 class of type `torch_sub_dann`.
#' @details
#' An implementation of Hastie and Tibshirani's sub-dann in section 4.1 of
#' [Discriminant Adaptive Nearest Neighbor
#' Classification](https://web.stanford.edu/~hastie/Papers/dann_IEEE.pdf).
#'
#' dann's performance suffers when unrelated variables are included in the model. sub_dann first
#' projects the predictors onto a lower dimensional subspace found by [fpc::ncoord()] and then fits
#' dann on that subspace. Simulations show sub_dann generally performs better in this scenario.
#'
#' This implementation finds the subspace at fit time and calls the torch DANN
#' kernel directly at prediction time. A fitted model stores the eigenvalues
#' used to choose `numDim` in `model$subspace$ev`.
#'
#' With `sphere = "mcd"` or `"mve"` the sphering is random, so call
#' [set.seed()] before fitting for reproducible results.
#' @export
sub_dann <- function(x, ..., k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                     weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(x) / 2),
                     device = "auto", batch_size = NULL) {
  UseMethod("sub_dann")
}

#' @inherit sub_dann title
#' @inheritParams sub_dann
#' @param x An object for which no `sub_dann()` method exists.
#' @inherit sub_dann return
#' @inherit sub_dann details
#' @export
sub_dann.default <- function(x, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                             weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(x) / 2),
                             device = "auto", batch_size = NULL, ...) {
  stop("`sub_dann()` is not defined for a '", class(x)[1], "'.", call. = FALSE)
}

#' @inherit sub_dann title
#' @inheritParams sub_dann
#' @param x A data frame.
#' @param y A vector of outcomes. Numeric, character, and factor are all accepted.
#' @inherit sub_dann return
#' @inherit sub_dann details
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'   y <- train$Y
#'   x <- train[, 1:2]
#'
#'   sub_dann(x, y, device = "cpu")
#' }
#' }
#' @export
sub_dann.data.frame <- function(x, y, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                                weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(x) / 2),
                                device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, y)
  sub_dann_bridge(processed, k, neighborhood_size, epsilon, weighted, sphere, numDim, device, batch_size)
}

#' @inherit sub_dann title
#' @inheritParams sub_dann
#' @param x A matrix.
#' @param y A vector of outcomes. Numeric, character, and factor are all accepted.
#' @inherit sub_dann return
#' @inherit sub_dann details
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'   y <- as.numeric(train$Y)
#'   x <- cbind(train$X1, train$X2)
#'
#'   sub_dann(x, y, device = "cpu")
#' }
#' }
#' @export
sub_dann.matrix <- function(x, y, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                            weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(x) / 2),
                            device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, y)
  sub_dann_bridge(processed, k, neighborhood_size, epsilon, weighted, sphere, numDim, device, batch_size)
}

#' @inherit sub_dann title
#' @inheritParams sub_dann
#' @param formula A formula specifying the outcome and predictors. For example, Y ~ X1 + X2.
#' @param data A data frame containing the variables in `formula` or in the recipe.
#' @inherit sub_dann return
#' @inherit sub_dann details
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'
#'   sub_dann(Y ~ X1 + X2, train, device = "cpu")
#' }
#' }
#' @export
sub_dann.formula <- function(formula, data, k = 5, neighborhood_size = max(floor(nrow(data) / 5), 50), epsilon = 1,
                             weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(data) / 2),
                             device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  hardhat::validate_no_formula_duplication(formula = formula, original = TRUE)
  processed <- hardhat::mold(formula, data)
  sub_dann_bridge(processed, k, neighborhood_size, epsilon, weighted, sphere, numDim, device, batch_size)
}

#' @inherit sub_dann title
#' @inheritParams sub_dann
#' @param x A recipe from the recipes package.
#' @param data A data frame containing the variables in `formula` or in the recipe.
#' @inherit sub_dann return
#' @inherit sub_dann details
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'   library(recipes)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'
#'   rec_obj <- recipe(Y ~ X1 + X2, data = train)
#'
#'   sub_dann(rec_obj, train, device = "cpu")
#' }
#' }
#' @export
sub_dann.recipe <- function(x, data, k = 5, neighborhood_size = max(floor(nrow(data) / 5), 50), epsilon = 1,
                            weighted = FALSE, sphere = "mcd", numDim = ceiling(ncol(data) / 2),
                            device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, data)
  sub_dann_bridge(processed, k, neighborhood_size, epsilon, weighted, sphere, numDim, device, batch_size)
}

#################
# prediction
#################
#' @inherit sub_dann title
#' @inheritParams predict.torch_dann
#' @param object A fitted model of class `torch_sub_dann`.
#' @return A data frame of predicted classes or class probabilities. Adheres to tidymodels standards.
#' @inherit sub_dann details
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'
#'   test <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(test) <- c("X1", "X2", "Y")
#'
#'   model <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
#'   predict(model, test, "class")
#'
#'   predict(model, test, "prob")
#' }
#' }
#' @export
predict.torch_sub_dann <- function(object, new_data, type = "class", ..., device = NULL, batch_size = NULL) {
  rlang::check_dots_empty()
  predictors <- forge_predictors(new_data, object$blueprint)

  # Project both sets onto the first numDim discriminant coordinates. Unlike
  # dann, the kernel is called directly instead of refitting a dann model.
  dims <- seq_len(object$numDim)
  units <- object$subspace$units[, dims, drop = FALSE]
  Xtrain <- object$subspace$proj[, dims, drop = FALSE]
  if (anyNA(predictors)) {
    stop("'new_data' must not contain missing values.", call. = FALSE)
  }
  Xtest <- predictors %*% units

  out <- predict_dann_bridge(object, Xtrain, Xtest, type, device, batch_size)
  hardhat::validate_prediction_size(out, new_data)
  out
}
