#################
# constructor
#################
#' @keywords internal
new_dann <- function(X, Y, k, neighborhood_size, epsilon, levels,
                     device, batch_size, blueprint) {
  validate_dann_fields(X, Y, k, neighborhood_size, epsilon, levels)
  validate_torch_fields(device, batch_size)

  hardhat::new_model(
    X = X,
    Y = Y,
    k = k,
    neighborhood_size = neighborhood_size,
    epsilon = epsilon,
    levels = levels,
    device = device,
    batch_size = batch_size,
    blueprint = blueprint,
    class = "torch_dann"
  )
}

#################
# training function
#################
#' @keywords internal
dann_impl <- function(predictors, outcomes, k, neighborhood_size, epsilon, levels) {
  # Like dann, fitting only stores the training data; the work happens at
  # predict time. Plain R objects only: torch tensors do not survive saveRDS().
  list(
    X = predictors,
    Y = outcomes,
    k = k,
    neighborhood_size = neighborhood_size,
    epsilon = epsilon,
    levels = levels
  )
}

#################
# bridge
#################
#' @keywords internal
dann_bridge <- function(processed, k, neighborhood_size, epsilon, device, batch_size) {
  validate_torch_fields(device, batch_size)
  check_fit_data(processed)

  predictors <- as.matrix(processed$predictors)
  hardhat::validate_predictors_are_numeric(predictors)
  check_finite_predictors(predictors)

  outcomes <- processed$outcomes[[1]]
  hardhat::validate_outcomes_are_univariate(outcomes)
  enc <- encode_outcome(outcomes)

  params <- fix_dann_params(k, neighborhood_size, epsilon, predictors)

  fit <- dann_impl(predictors, enc$Y, params$k, params$neighborhood_size, params$epsilon, enc$levels)

  new_dann(
    X = fit$X,
    Y = fit$Y,
    k = fit$k,
    neighborhood_size = fit$neighborhood_size,
    epsilon = fit$epsilon,
    levels = fit$levels,
    device = device,
    batch_size = batch_size,
    blueprint = processed$blueprint
  )
}

#################
# User interface
#################
#' @title Discriminant Adaptive Nearest Neighbor Classification
#' @param x A matrix, data frame, formula, or recipe.
#' @param ... Additional parameters passed to methods.
#' @param k The number of nearest neighbors used to classify a point. Identical to k in standard k nearest neighbors.
#' @param neighborhood_size The number of nearest neighbors used to estimate the between and within class covariance matrices that shape the neighborhood.
#' @param epsilon Softening parameter. Scales the identity matrix added to the between class covariance, which keeps the neighborhood from collapsing onto the class boundary. 1 matches the publication.
#' @param device Where prediction runs. `"auto"` (the default) selects CUDA,
#'   then MPS, then the CPU, and is resolved each time the model predicts.
#'   `"cpu"`, `"cuda"`, `"cuda:<n>"`, and `"mps"` request a specific backend.
#' @param batch_size Number of test observations processed at once. `NULL` (the
#'   default) chooses a size from the memory budget in
#'   `options(torchdann.memory_budget)`, which defaults to 4e9 bytes on CUDA and
#'   1e9 bytes elsewhere.
#' @return An S3 class of type `torch_dann`.
#' @details
#' This is an implementation of Hastie and Tibshirani's
#' [Discriminant Adaptive Nearest Neighbor
#' Classification](https://web.stanford.edu/~hastie/Papers/dann_IEEE.pdf).
#'
#' It uses the same modeling arguments and defaults as `dann::dann()`, plus
#' `device` and `batch_size`, and processes test observations in batches with
#' torch on a CPU or GPU. Most computation uses float32. Numerically sensitive
#' steps use float64, except on MPS, which does not support it. Distance ties
#' can be resolved differently from `dann`.
#' @export
dann <- function(x, ..., k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                 device = "auto", batch_size = NULL) {
  UseMethod("dann")
}

#' @inherit dann title
#' @inheritParams dann
#' @param x An object for which no `dann()` method exists.
#' @inherit dann return
#' @inherit dann details
#' @export
dann.default <- function(x, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                         device = "auto", batch_size = NULL, ...) {
  stop("`dann()` is not defined for a '", class(x)[1], "'.", call. = FALSE)
}

#' @inherit dann title
#' @inheritParams dann
#' @param x A data frame.
#' @param y A vector of outcomes. Numeric, character, and factor are all accepted.
#' @inherit dann return
#' @inherit dann details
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
#'   dann(x, y, device = "cpu")
#' }
#' }
#' @export
dann.data.frame <- function(x, y, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                            device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, y)
  dann_bridge(processed, k, neighborhood_size, epsilon, device, batch_size)
}

#' @inherit dann title
#' @inheritParams dann
#' @param x A matrix.
#' @param y A vector of outcomes. Numeric, character, and factor are all accepted.
#' @inherit dann return
#' @inherit dann details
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
#'   dann(x, y, device = "cpu")
#' }
#' }
#' @export
dann.matrix <- function(x, y, k = 5, neighborhood_size = max(floor(nrow(x) / 5), 50), epsilon = 1,
                        device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, y)
  dann_bridge(processed, k, neighborhood_size, epsilon, device, batch_size)
}

#' @inherit dann title
#' @inheritParams dann
#' @param formula A formula specifying the outcome and predictors. For example, Y ~ X1 + X2.
#' @param data A data frame containing the variables in `formula` or in the recipe.
#' @inherit dann return
#' @inherit dann details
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
#'   dann(Y ~ X1 + X2, train, device = "cpu")
#' }
#' }
#' @export
dann.formula <- function(formula, data, k = 5, neighborhood_size = max(floor(nrow(data) / 5), 50), epsilon = 1,
                         device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  hardhat::validate_no_formula_duplication(formula = formula, original = TRUE)
  processed <- hardhat::mold(formula, data)
  dann_bridge(processed, k, neighborhood_size, epsilon, device, batch_size)
}

#' @inherit dann title
#' @inheritParams dann
#' @param x A recipe from the recipes package.
#' @param data A data frame containing the variables in `formula` or in the recipe.
#' @inherit dann return
#' @inherit dann details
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
#'   dann(rec_obj, train, device = "cpu")
#' }
#' }
#' @export
dann.recipe <- function(x, data, k = 5, neighborhood_size = max(floor(nrow(data) / 5), 50), epsilon = 1,
                        device = "auto", batch_size = NULL, ...) {
  rlang::check_dots_empty()
  processed <- hardhat::mold(x, data)
  dann_bridge(processed, k, neighborhood_size, epsilon, device, batch_size)
}

#################
# prediction
#################
# Shared by predict.torch_dann and predict.torch_sub_dann. Xtrain and Xtest are
# already in the space the kernel should work in.
#' @keywords internal
predict_dann_bridge <- function(object, Xtrain, Xtest, type, device, batch_size) {
  if (length(type) != 1) {
    stop("'type' should have length one.", call. = FALSE)
  }
  type <- rlang::arg_match(type, c("class", "prob"))

  if (is.null(device)) device <- object$device
  if (is.null(batch_size)) batch_size <- object$batch_size
  validate_device(device)
  validate_batch_size(batch_size)

  if (anyNA(Xtest)) {
    stop("'new_data' must not contain missing values.", call. = FALSE)
  }

  votes <- dann_votes_torch(
    X = Xtrain,
    Y = object$Y,
    n_classes = length(object$levels),
    Xtest = Xtest,
    k = object$k,
    neighborhood_size = object$neighborhood_size,
    epsilon = object$epsilon,
    device = device,
    batch_size = batch_size
  )

  levels <- object$levels
  switch(type,
    class = {
      codes <- votes_to_class(votes)
      hardhat::spruce_class(factor(levels[codes + 1], levels = levels))
    },
    prob = {
      probs <- votes_to_prob(votes, object$k)
      hardhat::spruce_prob(levels, probs)
    }
  )
}

#' @keywords internal
forge_predictors <- function(new_data, blueprint) {
  processed <- hardhat::forge(new_data, blueprint)
  # Validate the data frame, not the matrix: as.matrix() of a zero row tibble
  # can come back logical.
  hardhat::validate_predictors_are_numeric(processed$predictors)
  predictors <- as.matrix(processed$predictors)
  storage.mode(predictors) <- "double"
  predictors
}

#' @inherit dann title
#' @param object A fitted model of class `torch_dann`.
#' @param new_data A data frame or matrix of predictors to score.
#' @param type Type of prediction. One of "class" or "prob".
#' @param ... Not used.
#' @param device,batch_size Override the values stored on the model for this
#'   call only. `NULL` (the default) uses the stored values.
#' @return A data frame of predicted classes or class probabilities. Adheres to tidymodels standards.
#' @inherit dann details
#' @importFrom stats predict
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
#'   model <- dann(Y ~ X1 + X2, train, device = "cpu")
#'   predict(model, test, "class")
#'
#'   predict(model, test, "prob")
#' }
#' }
#' @export
predict.torch_dann <- function(object, new_data, type = "class", ..., device = NULL, batch_size = NULL) {
  rlang::check_dots_empty()
  predictors <- forge_predictors(new_data, object$blueprint)
  out <- predict_dann_bridge(object, object$X, predictors, type, device, batch_size)
  hardhat::validate_prediction_size(out, new_data)
  out
}
