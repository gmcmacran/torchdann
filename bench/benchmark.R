# Benchmark: dann (C++/OpenMP) versus torchdann on CUDA and the CPU.
#
# Run from the package root:
#   Rscript bench/benchmark.R
#
# Each cell times predict() for M test points after one warm-up call (the median
# of three runs for torchdann and one run for dann) and reports seconds, the
# speedup over dann, and the share of rows whose class probabilities are
# within 1e-4 of dann's. Two neighborhood sizes are covered: dann's default,
# max(N / 5, 50), which is the common case, and a fixed 50.
#
# Environment variables:
#   TORCHDANN_BENCH_M    test points per cell (default 2000)
#   TORCHDANN_BENCH_CPU  "false" skips the CPU column, which is slow for large N

# Both packages export dann(), so every call below is namespace-qualified.
suppressPackageStartupMessages(devtools::load_all(quiet = TRUE, export_all = FALSE))

M <- as.integer(Sys.getenv("TORCHDANN_BENCH_M", "2000"))
with_cpu <- !identical(tolower(Sys.getenv("TORCHDANN_BENCH_CPU", "true")), "false")
Ns <- 5e5
Ps <- c(2, 5, 10)
neighborhoods <- c("default", "50")

# Devices to time. Precision is the same on both (see R/kernel.R). CUDA uses a
# fixed batch size of 256, near the fastest in bench/batch_size.R; the CPU
# sizes batches from the memory budget (batch_size = NULL).
runs <- list()
if (torch::cuda_is_available()) {
  runs$cuda <- list(device = "cuda", batch_size = 256)
}
if (with_cpu) {
  runs$cpu <- list(device = "cpu", batch_size = NULL)
}

make_data <- function(n, p, n_classes = 3) {
  y <- sample(seq_len(n_classes), n, replace = TRUE)
  centers <- matrix(rnorm(n_classes * p, sd = 1.5), n_classes, p)
  x <- centers[y, , drop = FALSE] + matrix(rnorm(n * p), n, p)
  colnames(x) <- paste0("X", seq_len(p))
  list(x = x, y = factor(y))
}

time_it <- function(expr) {
  start <- proc.time()[["elapsed"]]
  force(expr)
  proc.time()[["elapsed"]] - start
}

results <- list()
for (nb in neighborhoods) {
  for (N in Ns) {
    for (P in Ps) {
      set.seed(1)
      tr <- make_data(N, P)
      te <- make_data(M, P)$x
      ns <- if (nb == "default") max(floor(N / 5), 50) else 50

      dm <- dann::dann(tr$x, tr$y, k = 5, neighborhood_size = ns)
      t_dann <- time_it(ref <- predict(dm, te, "prob"))
      row <- list(ns = ns, N = N, P = P, dann = t_dann)

      for (nm in names(runs)) {
        fm <- torchdann::dann(
          tr$x, tr$y,
          k = 5, neighborhood_size = ns,
          device = runs[[nm]]$device,
          batch_size = runs[[nm]]$batch_size
        )
        # Warm up on the full set: the first call for each batch shape loads
        # GPU kernels, a one-time cost per session.
        invisible(predict(fm, te))
        # Median of three runs: single GPU timings pick up one-off pauses.
        times <- numeric(3)
        for (r in seq_along(times)) {
          times[r] <- time_it(pred <- predict(fm, te, "prob"))
        }
        t_fast <- stats::median(times)
        row[[nm]] <- t_fast
        row[[paste0(nm, "_x")]] <- t_dann / t_fast
        row[[paste0(nm, "_match")]] <- mean(rowSums(abs(as.matrix(pred) - as.matrix(ref)) > 1e-4) == 0)
      }

      results[[length(results) + 1]] <- as.data.frame(row)
      print(tail(do.call(rbind, results), 1), row.names = FALSE, digits = 3)
    }
  }
}

cat("\nM =", M, " threads: dann =", dann::dann_get_threads(), " torch =", torchdann::dann_get_threads(), "\n")
print(do.call(rbind, results), row.names = FALSE, digits = 3)
