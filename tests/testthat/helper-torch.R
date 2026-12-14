skip_if_no_torch <- function() {
  testthat::skip_if_not(dann_torch_available(), "torch backend is not usable")
}

skip_if_no_cuda <- function() {
  skip_if_no_torch()
  testthat::skip_if_not(torch::cuda_is_available(), "CUDA is not available")
}

skip_if_no_mps <- function() {
  skip_if_no_torch()
  testthat::skip_if_not(mps_available(), "MPS is not available")
}

# Continuous data with no exact distance ties.
make_blobs <- function(n, p, n_classes = 3, seed = 1) {
  set.seed(seed)
  y <- sample(seq_len(n_classes), n, replace = TRUE)
  centers <- matrix(rnorm(n_classes * p, sd = 1.5), n_classes, p)
  x <- centers[y, , drop = FALSE] + matrix(rnorm(n * p), n, p)
  colnames(x) <- paste0("X", seq_len(p))
  list(x = x, y = factor(y))
}

circle_df <- function(n, seed) {
  set.seed(seed)
  out <- as.data.frame(mlbench::mlbench.circle(n, 2))
  colnames(out) <- c("X1", "X2", "Y")
  out
}

# Share of rows whose class probabilities all lie within `tol` of the
# reference. torchdann mixes float32 and float64, so it matches dann up to
# rounding rather than exactly.
prob_match_share <- function(prob, ref, tol = 1e-4) {
  mean(rowSums(abs(as.matrix(prob) - as.matrix(ref)) > tol) == 0)
}

# Three classes in two informative dimensions plus four uniform noise columns.
noisy_normals <- function(n, seed) {
  set.seed(seed)
  base <- mlbench::mlbench.2dnormals(n, cl = 3, sd = 0.4)
  x <- cbind(base$x, matrix(runif(n * 4, -1, 1), n, 4))
  colnames(x) <- paste0("X", seq_len(ncol(x)))
  list(x = x, y = base$classes)
}

# Calls one of dann's generics (dann_ref("dann", ...)) so that S3 dispatch
# finds dann's methods. Test code runs inside torchdann's namespace, and S3
# dispatch looks for methods in the calling environment first, so a plain
# dann::dann(Y ~ ., data) from a test runs torchdann's dann.formula. Calling
# from the global environment avoids that.
dann_ref <- function(fun, ...) {
  do.call(getExportedValue("dann", fun), list(...), envir = globalenv())
}
