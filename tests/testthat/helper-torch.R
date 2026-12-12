skip_if_no_torch <- function() {
  testthat::skip_if_not(dann_torch_available(), "torch backend is not usable")
}

skip_if_no_cuda <- function() {
  skip_if_no_torch()
  testthat::skip_if_not(torch::cuda_is_available(), "CUDA is not available")
}

# Continuous data with no exact distance ties, so torchdann and dann should
# agree row for row.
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
