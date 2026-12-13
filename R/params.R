#################
# Parameter clamping (ported from dann) and shared field validation
#################

#' @keywords internal
fix_dann_params <- function(k, neighborhood_size, epsilon, data) {
  # A valid neighborhood_size is at least 2 and at most nrow(data), so with
  # fewer than two rows there is nothing to clamp toward.
  if (nrow(data) < 2) {
    stop("Training data should have at least two rows.", call. = FALSE)
  }

  if (k < 1) {
    k <- 1
    message("k cannot be less than 1. Changing to ", k, ".")
  }
  if (k > nrow(data)) {
    k <- nrow(data)
    message("k cannot be greater than nrow(data). Changing to ", k, ".")
  }
  if (k > neighborhood_size || neighborhood_size < 2) {
    neighborhood_size <- pmax(k, 2)
    message("Changing neighborhood_size to ", neighborhood_size, ".")
  }
  if (neighborhood_size > nrow(data)) {
    neighborhood_size <- nrow(data)
    message("neighborhood_size cannot be greater than nrow(data). Changing to ", neighborhood_size, ".")
  }
  if (epsilon < 0) {
    epsilon <- 0
    message("epsilon cannot be less than zero. Changing to ", epsilon, ".")
  }
  list(k = k, neighborhood_size = neighborhood_size, epsilon = epsilon)
}

#' @keywords internal
fix_sub_dann_params <- function(k, neighborhood_size, epsilon, numDim, data) {
  out <- fix_dann_params(k, neighborhood_size, epsilon, data)

  if (numDim < 1) {
    numDim <- 1
    message("numDim cannot be less than one. Changing to ", numDim, ".")
  }
  if (numDim > ncol(data)) {
    numDim <- ncol(data)
    message("numDim cannot be greater than the number of predictors. Changing to ", numDim, ".")
  }

  out$numDim <- numDim
  out
}

#' @keywords internal
check_scalar_whole <- function(x, name, min) {
  if (length(x) != 1) {
    stop("'", name, "' should be a length 1 vector.", call. = FALSE)
  }
  if (!is.numeric(x)) {
    stop("'", name, "' should be numeric.", call. = FALSE)
  }
  if (!is.finite(x)) {
    stop("'", name, "' should be finite.", call. = FALSE)
  }
  if (x < min) {
    stop("'", name, "' should be at least ", min, ".", call. = FALSE)
  }
  if (x != round(x)) {
    stop("'", name, "' should be a positive whole number.", call. = FALSE)
  }
  invisible(x)
}

# Fit-time checks on the molded data, run before as.matrix() (which turns a
# 0-row tibble into a logical matrix) and before fpc::ncoord() (which fails
# with "missing value where TRUE/FALSE needed" on an NA or short outcome).
#' @keywords internal
check_fit_data <- function(processed) {
  n <- nrow(processed$predictors)
  if (n < 1) {
    stop("The training data should have at least one row.", call. = FALSE)
  }
  hardhat::validate_predictors_are_numeric(processed$predictors)
  outcomes <- processed$outcomes
  if (NROW(outcomes) != n) {
    stop("The outcome should have one value per row of the predictors.", call. = FALSE)
  }
  if (anyNA(outcomes)) {
    stop("The outcome should not contain missing values.", call. = FALSE)
  }
  invisible(processed)
}

# Fit-time check on the predictors. Without it, Inf and -Inf pass the NA
# checks: dann() stores a model that fails at predict, and fpc::ncoord()
# either fails with its own message or, with sphere = "none", returns a
# subspace built from them.
#' @keywords internal
check_finite_predictors <- function(x, name = "The predictors") {
  if (!all(is.finite(x))) {
    stop(name, " should not contain NA, NaN, Inf or -Inf values.", call. = FALSE)
  }
  invisible(x)
}

# Strict checks shared by new_dann() and new_sub_dann(). By the time
# these run, fix_*_params has already clamped user input, so a failure here
# means an internal bug or a hand-built object.
#' @keywords internal
validate_dann_fields <- function(X, Y, k, neighborhood_size, epsilon, levels) {
  if (!is.numeric(X) || !is.matrix(X)) {
    stop("`X` should be a numeric matrix.", call. = FALSE)
  }
  if (ncol(X) < 1) {
    stop("`X` should have at least one column.", call. = FALSE)
  }
  if (nrow(X) < 1) {
    stop("`X` should have at least one row.", call. = FALSE)
  }
  if (!all(is.finite(X))) {
    stop("`X` should contain only finite values.", call. = FALSE)
  }

  if (!is.numeric(Y) || !is.vector(Y)) {
    stop("`Y` should be a numeric vector.", call. = FALSE)
  }
  if (anyNA(Y)) {
    stop("`Y` should not contain NA.", call. = FALSE)
  }
  if (nrow(X) != length(Y)) {
    stop("`Y` should have the same length as nrow('X').", call. = FALSE)
  }

  if (length(levels) < 2) {
    stop("'Y' should contain at least two classes.", call. = FALSE)
  }
  if (any(Y < 0) || any(Y >= length(levels)) || any(Y != round(Y))) {
    stop("`Y` should hold 0-based codes into 'levels'.", call. = FALSE)
  }

  check_scalar_whole(k, "k", 1)
  if (k > nrow(X)) {
    stop("'k' should be less than or equal to the number of rows in 'X'.", call. = FALSE)
  }

  check_scalar_whole(neighborhood_size, "neighborhood_size", 2)
  if (neighborhood_size > nrow(X)) {
    stop("'neighborhood_size' should be less than or equal to the number of rows in 'X'.", call. = FALSE)
  }
  if (k > neighborhood_size) {
    stop("'k' should be less than or equal to 'neighborhood_size'.", call. = FALSE)
  }

  if (length(epsilon) != 1) {
    stop("'epsilon' should be a length 1 vector.", call. = FALSE)
  }
  if (!is.numeric(epsilon)) {
    stop("'epsilon' should be numeric.", call. = FALSE)
  }
  if (!is.finite(epsilon) || epsilon < 0) {
    stop("'epsilon' should be at least 0.", call. = FALSE)
  }

  invisible(TRUE)
}

#' @keywords internal
validate_torch_fields <- function(device, batch_size) {
  validate_device(device)
  validate_batch_size(batch_size)
  invisible(TRUE)
}

#' @keywords internal
validate_device <- function(device) {
  if (!is.character(device) || length(device) != 1 || is.na(device)) {
    stop("'device' should be a single string.", call. = FALSE)
  }
  if (!grepl("^(auto|cpu|mps|cuda(:[0-9]+)?)$", device)) {
    stop("'device' should be one of 'auto', 'cpu', 'cuda', 'cuda:<n>' or 'mps'.", call. = FALSE)
  }
  invisible(device)
}

#' @keywords internal
validate_batch_size <- function(batch_size) {
  if (!is.null(batch_size)) {
    check_scalar_whole(batch_size, "batch_size", 1)
  }
  invisible(batch_size)
}

# Factor (or anything factor() accepts) to 0-based numeric codes.
#' @keywords internal
encode_outcome <- function(outcomes) {
  if (!is.factor(outcomes)) {
    outcomes <- factor(outcomes)
  }
  list(Y = as.numeric(as.integer(outcomes)) - 1, levels = levels(outcomes))
}
