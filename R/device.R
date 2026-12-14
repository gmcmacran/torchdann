#################
# Device, precision and batch size resolution
#################

#' Is a Working torch Backend Available?
#'
#' `torch::torch_is_installed()` only checks that the LibTorch files are on
#' disk. This function also creates a tensor, so it returns `FALSE` when LibTorch is
#' present but cannot be loaded, for example when the CUDA runtime it was built
#' against is missing.
#' @return A single logical value.
#' @examples
#' dann_torch_available()
#' @export
dann_torch_available <- function() {
  is.null(torch_load_error())
}

# NULL when torch works, otherwise the condition message from trying.
#' @keywords internal
torch_load_error <- function() {
  if (!torch::torch_is_installed()) {
    return("LibTorch is not installed. Run `torch::install_torch()`.")
  }
  # torch also warns when it fails to start; the error message says enough.
  suppressWarnings(tryCatch(
    {
      torch::torch_tensor(1)
      NULL
    },
    error = function(e) conditionMessage(e)
  ))
}

#' @keywords internal
check_torch_ready <- function() {
  err <- torch_load_error()
  if (!is.null(err)) {
    stop("The torch backend is not usable: ", err, call. = FALSE)
  }
  invisible(TRUE)
}

#' @keywords internal
mps_available <- function() {
  isTRUE(tryCatch(torch::backends_mps_is_available(), error = function(e) FALSE))
}

# Turns the stored device string into a torch_device. Resolution happens at
# predict time, not fit time, so a model fit with "auto" on a GPU machine still
# predicts on a CPU-only machine after saveRDS()/readRDS().
#' @keywords internal
resolve_device <- function(device) {
  validate_device(device)

  if (device == "auto") {
    if (torch::cuda_is_available()) {
      device <- "cuda"
    } else if (mps_available()) {
      device <- "mps"
    } else {
      device <- "cpu"
    }
  }

  if (startsWith(device, "cuda") && !torch::cuda_is_available()) {
    stop("device = '", device, "' was requested but CUDA is not available.", call. = FALSE)
  }
  if (device == "mps" && !mps_available()) {
    stop("device = 'mps' was requested but MPS is not available.", call. = FALSE)
  }

  torch::torch_device(device)
}

# The precision used where float32 would change results (see R/kernel.R):
# float64, except on MPS, which has none.
#' @keywords internal
exact_dtype <- function(device) {
  if (device$type == "mps") torch::torch_float32() else torch::torch_float64()
}

#' @keywords internal
bytes_per_element <- function(dtype) {
  if (dtype == torch::torch_float64()) 8 else 4
}

# Bytes the kernel may use. torch cannot report free GPU memory, so this is an
# option rather than a measurement.
#' @keywords internal
memory_budget <- function(device) {
  default <- if (device$type == "cuda") 4e9 else 1e9
  budget <- getOption("torchdann.memory_budget", default)
  # Inf would turn the limit off, and 0 or less would predict one row at a time.
  if (!is.numeric(budget) || length(budget) != 1 || !is.finite(budget) || budget <= 0) {
    stop("options(torchdann.memory_budget) should be a positive number of bytes.", call. = FALSE)
  }
  budget
}

# Number of test rows to process at once, from the memory left after any
# one-off allocations. Per test row the kernel holds a few length-N rows (the
# Euclidean distances, the DANN distances and topk's workspace), the
# gathered neighborhood and its class indicators, the step 7 candidates, and
# some P x P matrices; the "delta" method also holds a (N, P) difference block
# and its product with sigma.
#' @keywords internal
auto_batch_size <- function(M, N, P, neighborhood_size, n_classes,
                            n_candidates = 1, method = "gemm", budget = 1e9) {
  bytes <- 4 # the costly tensors are float32
  per_row <- bytes * 5 * N +
    bytes * 2 * neighborhood_size * (P + n_classes) +
    8 * (2 * n_candidates * P + 12 * P * P)
  if (method == "delta") {
    per_row <- per_row + bytes * 3 * N * P
  }
  b <- floor(max(budget, 0) / per_row)
  as.integer(max(1, min(M, b)))
}

#################
# thread control
#################
the <- new.env(parent = emptyenv())

#' @title Control the Number of CPU Threads Used by torch
#' @param n Number of threads to use. A positive whole number, or `NULL` to
#'   restore the number torch used before torchdann first changed it.
#' @return `dann_set_threads()` invisibly returns the previous count.
#'   `dann_get_threads()` returns the current count.
#' @details
#' CPU prediction runs on torch's intra-op thread pool. The setting is global
#' to torch: every torch computation in the R session uses it. It has no
#' effect on GPU prediction.
#'
#' On macOS, torch can set the count only before its first parallel
#' computation in the session. After that it keeps the count it has, and
#' `dann_set_threads` warns that the request had no effect.
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   previous <- dann_set_threads(2)
#'   dann_get_threads()
#'   dann_set_threads(previous)
#' }
#' }
#' @export
dann_set_threads <- function(n = NULL) {
  check_torch_ready()
  previous <- torch::torch_get_num_threads()
  if (is.null(the$default_threads)) {
    the$default_threads <- previous
  }

  if (is.null(n)) {
    n <- the$default_threads
  } else {
    check_scalar_whole(n, "n", 1)
  }

  torch::torch_set_num_threads(as.integer(n))
  # torch ignores the request on macOS once parallel work has run.
  current <- torch::torch_get_num_threads()
  if (current != n) {
    warning(
      "torch did not change its thread count: it uses ", current,
      " threads, not ", n, ". On macOS, torch can set the count only ",
      "before its first parallel computation in the session.",
      call. = FALSE
    )
  }
  invisible(previous)
}

#' @rdname dann_set_threads
#' @export
dann_get_threads <- function() {
  check_torch_ready()
  torch::torch_get_num_threads()
}
