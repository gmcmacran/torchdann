# Benchmark: the fastest CUDA batch size for torchdann's predict().
#
# Run from the package root:
#   Rscript bench/batch_size.R
#
# For N = 500,000 training rows and P = 15, times predict() on CUDA for M test
# points at a range of batch sizes, with both neighborhood sizes used in
# bench/benchmark.R: dann's default, max(N / 5, 50), and a fixed 50. Each batch
# size gets one warm-up call (the first call for a batch shape loads GPU
# kernels) and reports the median of three runs. "auto" is the size
# auto_batch_size() picks from options(torchdann.memory_budget). A batch size
# that runs out of GPU memory is reported as NA. The last column checks that
# every batch size returns the same probabilities as "auto".
#
# Environment variables:
#   TORCHDANN_BENCH_M  test points per run (default 2048)

suppressPackageStartupMessages(devtools::load_all(quiet = TRUE, export_all = FALSE))

if (!torch::cuda_is_available()) {
  stop("This benchmark needs a CUDA device.", call. = FALSE)
}

M <- as.integer(Sys.getenv("TORCHDANN_BENCH_M", "2048"))
N <- 5e5
P <- 15
neighborhoods <- c("default", "50")
batch_sizes <- unique(c(2^(4:12), M))
batch_sizes <- batch_sizes[batch_sizes <= M]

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

# The batch size the kernel would choose, following dann_votes_torch().
auto_size <- function(ns, n_classes) {
  budget <- torchdann:::memory_budget(torch::torch_device("cuda"))
  z_row_bytes <- P * (P + 1) / 2 * 4
  z_chunk <- if (N * z_row_bytes <= budget / 2) N else floor(budget / 4 / z_row_bytes)
  torchdann:::auto_batch_size(
    M = M, N = N, P = P, neighborhood_size = ns, n_classes = n_classes,
    n_candidates = 5 + max(32, 5), budget = budget - z_chunk * z_row_bytes
  )
}

# Median of three timed runs after a warm-up, or NA if the GPU runs out of
# memory.
time_batch <- function(fm, te, batch_size) {
  tryCatch(
    {
      invisible(predict(fm, te, "prob", batch_size = batch_size))
      times <- numeric(3)
      for (r in seq_along(times)) {
        times[r] <- time_it(pred <- predict(fm, te, "prob", batch_size = batch_size))
      }
      list(seconds = stats::median(times), pred = pred)
    },
    error = function(e) {
      if (!grepl("out of memory", conditionMessage(e), ignore.case = TRUE)) stop(e)
      gc()
      torch::cuda_empty_cache()
      list(seconds = NA_real_, pred = NULL)
    }
  )
}

set.seed(1)
tr <- make_data(N, P)
te <- make_data(M, P)$x

results <- list()
for (nb in neighborhoods) {
  ns <- if (nb == "default") max(floor(N / 5), 50) else 50
  fm <- torchdann::dann(tr$x, tr$y, k = 5, neighborhood_size = ns, device = "cuda")
  auto <- auto_size(ns, nlevels(tr$y))

  ref <- time_batch(fm, te, NULL)
  results[[length(results) + 1]] <- data.frame(
    ns = ns, batch_size = paste0("auto (", auto, ")"), seconds = ref$seconds,
    points_per_sec = M / ref$seconds, same_as_auto = TRUE
  )
  print(tail(results[[length(results)]], 1), row.names = FALSE, digits = 3)

  for (b in batch_sizes) {
    run <- time_batch(fm, te, b)
    same <- if (is.null(run$pred)) NA else max(abs(as.matrix(run$pred) - as.matrix(ref$pred))) <= 1e-6
    results[[length(results) + 1]] <- data.frame(
      ns = ns, batch_size = as.character(b), seconds = run$seconds,
      points_per_sec = M / run$seconds, same_as_auto = same
    )
    print(tail(results[[length(results)]], 1), row.names = FALSE, digits = 3)
  }
}

results <- do.call(rbind, results)
cat("\nN =", N, " P =", P, " M =", M, "\n")
print(results, row.names = FALSE, digits = 3)

cat("\nFastest batch size per neighborhood:\n")
for (ns in unique(results$ns)) {
  r <- results[results$ns == ns & !is.na(results$seconds), ]
  best <- r[which.min(r$seconds), ]
  cat("  ns =", ns, ": batch_size =", best$batch_size, " (", round(best$seconds, 3), "s )\n")
}
