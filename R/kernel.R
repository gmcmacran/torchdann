#################
# torch prediction kernel
#################
# Batched port of dann's dann_predict_all_C. For a batch of b test points:
#
#   1. squared Euclidean distance to every training row        (b, N)
#   2. the neighborhood_size nearest rows                       (b, ns, P)
#   3. within (W) and between (B) class covariance, eq. (8)     (b, P, P)
#   4. W+, the inverse of W with near-zero eigenvalues dropped rather than
#      inverted (dann's truncated pseudo-inverse)
#   5. sigma = W* (W* B W* + epsilon I) W*, eq. (2), where W* = W^(-1/2) is
#      the symmetric matrix square root; computed as W+ B W+ + epsilon W+ (b, P, P)
#   6. DANN distance to every training row                      (b, N)
#   7. vote among the k nearest                                 (b, C)
#
# Precision is fixed: float32 for the costly steps and float64 (the "exact"
# precision; float32 on MPS, which has none) where float32 would change
# results. Consumer GPUs run float64 at a small fraction of float32 speed.
#   - Steps 1 and 2 (the Euclidean neighborhood) run in float32. Rounding can
#     only swap points tied at the edge of the neighborhood to about 1e-7.
#   - Step 3 is a (P x ns) by (ns x P) multiply per test point, the costliest
#     step when the neighborhood is large. It runs in float32, on the
#     neighborhood shifted by the test point to limit cancellation.
#   - Step 4 inverts W with a batched Cholesky factorization in float64. That
#     equals dann's truncated pseudo-inverse whenever no eigenvalue is small
#     enough to be dropped, which the bound
#       lambda_min / lambda_max >= 1 / (||W||_F ||W^-1||_F)
#     certifies. For a W computed in float32 the bound is set at 1e4, so its
#     rounding stays negligible. Rows that fail (rank deficient or
#     ill-conditioned neighborhoods) are recomputed in float64 and, if they
#     still fail, go through the eigendecomposition dann uses. This must stay
#     float64: float32 cannot tell eigenvalues below ~3e-4 x max from noise,
#     while dann keeps everything above 1.5e-8 x max. An all-float32 kernel
#     changed 26-28% of predicted probabilities on rank-deficient
#     neighborhoods. On MPS, which lacks cholesky_inverse, eigh and float64,
#     the step 4 factorizations run on the CPU in float64.
#   - Step 6 is the other costly pass. It runs in float32 and only proposes
#     k + max(32, k) candidates, which are re-ranked exactly in float64.
#     Without the re-rank, agreement with dann on rank-deficient
#     neighborhoods fell from 99.95% to 99.5% of rows for a 1-5% saving.
#
# Step 6 is one matrix multiply rather than a (b, N, P) difference tensor:
#   (x - t)' S (x - t) = x'Sx - 2 (St)'x + t'St,
# where x'Sx = svec(S) . z(x), z(x) holds the products x_p x_q for p <= q, and
# t'St is constant per test point, so it does not change the ranking. Z (one
# row z(x) per training row) is built once per call when it fits in half the
# memory budget. Otherwise it is rebuilt per batch in chunks of training rows,
# which costs about 1/b of the multiply itself. The difference-tensor form
# ("delta") is kept only as a reference for tests.
#
# Ties in either ranking are broken by torch's topk, not by dann's
# (distance, class frequency, class) key, so tied cases can differ from dann.

# Returns an (M, n_classes) matrix of vote counts among the k nearest neighbors.
# `method` and `inverse` are for testing: "delta" is the slower reference for
# step 6, and inverse = "eigh" sends every row through the eigendecomposition.
#' @keywords internal
dann_votes_torch <- function(X, Y, n_classes, Xtest, k, neighborhood_size, epsilon,
                             device = "auto", batch_size = NULL,
                             method = c("auto", "gemm", "delta"),
                             inverse = c("auto", "eigh")) {
  check_torch_ready()
  method <- match.arg(method)
  inverse <- match.arg(inverse)

  if (!is.matrix(Xtest) || ncol(Xtest) != ncol(X)) {
    stop("'new_data' should have ", ncol(X), " predictor column(s).", call. = FALSE)
  }
  # Checked once here instead of on every batch's covariance matrix, which
  # would force a GPU sync per batch. Finite inputs give finite covariances.
  if (!all(is.finite(X)) || !all(is.finite(Xtest))) {
    stop("The predictors contain non-finite values.", call. = FALSE)
  }

  M <- nrow(Xtest)
  N <- nrow(X)
  P <- ncol(X)
  C <- as.integer(n_classes)
  k <- as.integer(k)
  ns <- as.integer(neighborhood_size)

  if (M == 0) {
    return(matrix(0, nrow = 0, ncol = C))
  }

  dev <- resolve_device(device)
  dt <- torch::torch_float32() # precision of the costly steps
  st <- exact_dtype(dev) # float64, except on MPS
  refine <- dt != st

  # Step 6 candidates. Without refinement the search is already exact.
  c2 <- if (refine) min(N, k + max(32L, k)) else k

  if (method == "auto") {
    method <- "gemm"
  }

  # Z is cached when it fits in half the budget, else built in row chunks
  # that each take at most a quarter of it.
  budget <- memory_budget(dev)
  n_pairs <- P * (P + 1) / 2
  z_row_bytes <- n_pairs * bytes_per_element(dt)
  cache_z <- N * z_row_bytes <= budget / 2
  z_chunk <- if (cache_z) N else as.integer(max(1, min(N, floor(budget / 4 / z_row_bytes))))
  z_bytes <- if (method == "gemm") z_chunk * z_row_bytes else 0

  if (is.null(batch_size)) {
    batch_size <- auto_batch_size(
      M = M, N = N, P = P, neighborhood_size = ns, n_classes = C,
      n_candidates = c2, method = method,
      budget = budget - z_bytes
    )
  }
  batch_size <- as.integer(min(batch_size, M))

  # Centering both sets on the training mean changes no distance but keeps the
  # |a|^2 - 2ab + |b|^2 expansions away from catastrophic cancellation.
  center <- colMeans(X)
  Xc <- sweep(X, 2, center)
  Xtc <- sweep(Xtest, 2, center)

  onehot <- matrix(0, nrow = N, ncol = C)
  onehot[cbind(seq_len(N), as.integer(Y) + 1L)] <- 1

  vote_batches <- list()

  torch::with_no_grad({
    tXs <- torch::torch_tensor(Xc, dtype = st, device = dev)
    tHs <- torch::torch_tensor(onehot, dtype = st, device = dev)
    tX <- if (refine) tXs$to(dtype = dt) else tXs
    tXt <- tX$t()
    tXsq <- tX$pow(2)$sum(dim = 2)$unsqueeze(1) # (1, N)
    tH <- if (refine) tHs$to(dtype = dt) else tHs

    eps_cut <- sqrt(torch::torch_finfo(st)$eps)
    # Largest certified condition number for the Cholesky path: anything past
    # 1 / eps_cut could have an eigenvalue dann drops. For a W computed in
    # float32 the bound is much tighter, so its rounding stays negligible.
    kappa_exact <- 1 / eps_cut
    kappa <- if (refine) 1e4 else kappa_exact

    if (method == "gemm") {
      pairs <- which(upper.tri(diag(P), diag = TRUE), arr.ind = TRUE)
      p_row <- torch::torch_tensor(pairs[, 1], dtype = torch::torch_long(), device = dev)
      p_col <- torch::torch_tensor(pairs[, 2], dtype = torch::torch_long(), device = dev)
      # Position of S[r, c] in S reshaped row-major to length P * P.
      p_lin <- torch::torch_tensor((pairs[, 1] - 1) * P + pairs[, 2], dtype = torch::torch_long(), device = dev)
      # Off-diagonal entries appear twice in x'Sx.
      p_wt <- torch::torch_tensor(ifelse(pairs[, 1] == pairs[, 2], 1, 2), dtype = dt, device = dev)
      make_zt <- function(Xpart) (Xpart$index_select(2, p_row) * Xpart$index_select(2, p_col))$t()
      z_starts <- seq.int(1L, N, by = z_chunk)
      tZt <- if (cache_z) make_zt(tX) # (n_pairs, N)
    }

    for (s in seq.int(1L, M, by = batch_size)) {
      rows <- s:min(s + batch_size - 1L, M)
      b <- length(rows)
      tXbs <- torch::torch_tensor(Xtc[rows, , drop = FALSE], dtype = st, device = dev) # (b, P)
      tXb <- if (refine) tXbs$to(dtype = dt) else tXbs

      # Steps 1-2: neighborhood by squared Euclidean distance.
      d2 <- tXb$pow(2)$sum(dim = 2, keepdim = TRUE) - 2 * tXb$matmul(tXt) + tXsq
      nb_idx <- torch::torch_topk(d2, ns, dim = 2, largest = FALSE, sorted = FALSE)[[2]] # (b, ns), 1-based
      rm(d2)

      # Step 3: covariances in float32.
      mom <- neighborhood_moments(tX, tH, nb_idx, tXb)

      # Steps 4-5: sigma, via Cholesky where certified.
      W <- mom$W$to(dtype = st)
      B <- mom$B$to(dtype = st)
      rm(mom)
      fast <- sigma_cholesky(W, B, epsilon, kappa)
      ok <- if (inverse == "eigh") rep(FALSE, b) else torch::as_array(fast$ok$cpu())
      sigma <- fast$sigma
      if (!all(ok)) {
        bad <- which(!ok)
        bad_t <- torch::torch_tensor(bad, dtype = torch::torch_long(), device = dev)
        sigma$index_copy_(1, bad_t, rescue_sigma(
          W = W$index_select(1, bad_t), B = B$index_select(1, bad_t),
          recompute = refine && inverse != "eigh",
          tXs = tXs, tHs = tHs, nb_idx = nb_idx$index_select(1, bad_t),
          tXbs = tXbs$index_select(1, bad_t), epsilon = epsilon,
          kappa = if (inverse == "eigh") 0 else kappa_exact,
          eps_cut = eps_cut, dev = dev
        ))
      }
      sigma_dt <- if (refine) sigma$to(dtype = dt) else sigma

      # Step 6: DANN distance to every training row, up to a per-row constant.
      if (method == "gemm") {
        svec <- sigma_dt$reshape(c(b, P * P))$index_select(2, p_lin) * p_wt # (b, n_pairs)
        St <- sigma_dt$matmul(tXb$unsqueeze(3))$squeeze(3) # (b, P)
        if (cache_z) {
          dd <- svec$matmul(tZt) - 2 * St$matmul(tXt) # (b, N)
        } else {
          dd <- torch::torch_cat(lapply(z_starts, function(z) {
            part <- tX[z:min(z + z_chunk - 1L, N), , drop = FALSE]
            svec$matmul(make_zt(part)) - 2 * St$matmul(part$t())
          }), dim = 2)
        }
      } else {
        delta <- tX$unsqueeze(1) - tXb$unsqueeze(2) # (b, N, P)
        dd <- (delta$matmul(sigma_dt) * delta)$sum(dim = 3)
      }

      # Step 7: vote among the k nearest.
      k_idx <- nearest(dd, k, c2, tXs, tXbs, sigma = sigma)
      Hk <- tHs$index_select(1, k_idx$reshape(-1))$reshape(c(b, k, C))
      vote_batches[[length(vote_batches) + 1L]] <- Hk$sum(dim = 2)

      # Each batch leaves GPU tensors that R frees only when it garbage
      # collects. Left to itself, torch's CUDA allocator notices the growing
      # memory and triggers a full gc(), which roughly doubled predict time at
      # N = 1e5, P = 10 (0.12 s vs 0.06 s). A minor collection here frees the
      # batch's tensors first and costs a few milliseconds.
      if (dev$type == "cuda") {
        gc(full = FALSE)
      }
    }

    # One device-to-host copy at the end instead of a sync per batch.
    votes <- torch::as_array(torch::torch_cat(vote_batches, dim = 1)$cpu())
  })

  votes
}

# Within (W) and between (B) class covariance of each test point's
# neighborhood, eq. (8), in the precision of tX. The neighborhood is shifted
# by its test point first: W and B do not change, and in float32 the
# moment formula W = (Xs'Xs - sum_c n_c m_c m_c') / ns then cancels far less
# than it would around the global mean.
#' @keywords internal
neighborhood_moments <- function(tX, tH, nb_idx, tXb) {
  b <- nb_idx$size(1)
  ns <- nb_idx$size(2)
  P <- tX$size(2)
  C <- tH$size(2)
  flat <- nb_idx$reshape(-1)

  Xs <- tX$index_select(1, flat)$reshape(c(b, ns, P))
  Xs$sub_(tXb$unsqueeze(2))
  Hn <- tH$index_select(1, flat)$reshape(c(b, ns, C))

  cnt <- Hn$sum(dim = 2) # (b, C)
  S1 <- Hn$transpose(2, 3)$matmul(Xs) # (b, C, P) class sums
  m <- S1 / cnt$clamp(min = 1)$unsqueeze(3) # class means; absent classes are 0

  W <- (Xs$transpose(2, 3)$matmul(Xs) - S1$transpose(2, 3)$matmul(m)) / ns
  W <- 0.5 * (W + W$transpose(2, 3))

  mu <- S1$sum(dim = 2, keepdim = TRUE) / ns # (b, 1, P)
  D <- m - mu # absent classes carry weight 0 below
  B <- D$transpose(2, 3)$matmul(D * (cnt / ns)$unsqueeze(3))

  list(W = W, B = B)
}

# sigma = W^-1 B W^-1 + epsilon W^-1 from a batched Cholesky factorization,
# and which rows are certified: factorization succeeded and
# ||W||_F ||W^-1||_F < kappa, so no eigenvalue falls below dann's cutoff.
#' @keywords internal
sigma_cholesky <- function(W, B, epsilon, kappa) {
  # MPS has no cholesky_inverse (and no float64): factor and invert on the CPU
  # in float64, then hand sigma back to the device in its own dtype.
  if (W$device$type == "mps") {
    cpu <- sigma_cholesky(
      W$cpu()$to(dtype = torch::torch_float64()),
      B$cpu()$to(dtype = torch::torch_float64()),
      epsilon, kappa
    )
    return(list(sigma = cpu$sigma$to(device = W$device, dtype = W$dtype), ok = cpu$ok))
  }
  fac <- torch::linalg_cholesky_ex(W)
  factored <- fac$info == 0
  # Failed factors are swapped for the identity before inverting: the CPU
  # cholesky_inverse errors on a singular factor. Those rows are not
  # certified, so the caller replaces their sigma.
  eye <- torch::torch_eye(W$size(3), dtype = W$dtype, device = W$device)$unsqueeze(1)
  L <- torch::torch_where(factored$view(c(-1, 1, 1)), fac$L, eye)
  W_inv <- torch::torch_cholesky_inverse(L)
  cond <- W$pow(2)$sum(dim = c(2, 3))$sqrt() * W_inv$pow(2)$sum(dim = c(2, 3))$sqrt()
  ok <- factored & torch::torch_isfinite(cond) & (cond < kappa)
  list(sigma = sigma_from_inverse(W_inv, B, epsilon), ok = ok)
}

#' @keywords internal
sigma_from_inverse <- function(W_inv, B, epsilon) {
  sigma <- W_inv$matmul(B)$matmul(W_inv) + epsilon * W_inv
  0.5 * (sigma + sigma$transpose(2, 3))
}

# sigma for rows the Cholesky path could not certify. If their W and B were
# computed in float32, recompute them in float64 and retry Cholesky; rows that
# still fail take dann's route, an eigendecomposition with near-zero
# eigenvalues dropped.
#' @keywords internal
rescue_sigma <- function(W, B, recompute, tXs, tHs, nb_idx, tXbs, epsilon, kappa, eps_cut, dev) {
  if (recompute) {
    mom <- neighborhood_moments(tXs, tHs, nb_idx, tXbs)
    W <- mom$W
    B <- mom$B
    fast <- sigma_cholesky(W, B, epsilon, kappa)
    ok <- torch::as_array(fast$ok$cpu())
    if (all(ok)) {
      return(fast$sigma)
    }
    sigma <- fast$sigma
    bad_t <- torch::torch_tensor(which(!ok), dtype = torch::torch_long(), device = dev)
    sigma$index_copy_(1, bad_t, sigma_eigh(W$index_select(1, bad_t), B$index_select(1, bad_t), epsilon, eps_cut, dev))
    return(sigma)
  }
  sigma_eigh(W, B, epsilon, eps_cut, dev)
}

# dann's route: W+ from an eigendecomposition, with eigenvalues below
# sqrt(eps) * max dropped rather than inverted.
#' @keywords internal
sigma_eigh <- function(W, B, epsilon, eps_cut, dev) {
  P <- W$size(3)
  eig <- batched_eigh(W, dev)
  lam <- eig[[1]]$clamp(min = 0) # (b, P), ascending
  V <- eig[[2]]
  tol <- lam[, P]$unsqueeze(2) * eps_cut
  inv <- torch::torch_where(lam > tol, lam$clamp(min = .Machine$double.xmin)$reciprocal(), torch::torch_zeros_like(lam))
  W_plus <- (V * inv$unsqueeze(2))$matmul(V$transpose(2, 3))
  sigma_from_inverse(W_plus, B, epsilon)
}

# The n nearest training rows by `dist` (b, N), as (b, n) 1-based indices.
# When n_cand > n, `dist` only proposes n_cand candidates; their distances to
# the test points are recomputed exactly from the precise copies tXs and tXbs
# (Euclidean when sigma is NULL, otherwise under sigma) and the n nearest of
# those are returned.
#' @keywords internal
nearest <- function(dist, n, n_cand, tXs, tXbs, sigma) {
  if (n_cand <= n) {
    return(torch::torch_topk(dist, n, dim = 2, largest = FALSE, sorted = FALSE)[[2]])
  }
  b <- dist$size(1)
  P <- tXs$size(2)
  cand <- torch::torch_topk(dist, n_cand, dim = 2, largest = FALSE, sorted = FALSE)[[2]] # (b, n_cand)
  delta <- tXs$index_select(1, cand$reshape(-1))$reshape(c(b, n_cand, P)) - tXbs$unsqueeze(2)
  exact <- if (is.null(sigma)) {
    delta$pow(2)$sum(dim = 3)
  } else {
    (delta$matmul(sigma) * delta)$sum(dim = 3)
  }
  pos <- torch::torch_topk(exact, n, dim = 2, largest = FALSE, sorted = FALSE)[[2]]
  cand$gather(2, pos)
}

# cuSOLVER's batched symmetric eigensolver only handles matrices up to 32 x 32.
# Above that, torch falls back to one solve per matrix and is roughly 10x
# slower than LAPACK on the CPU (measured on an RTX 5090, P = 50 and 64), so
# larger problems are moved to the CPU for this step only. MPS has no eigh
# and no float64, so it always solves on the CPU, in float64.
#' @keywords internal
batched_eigh <- function(W, dev) {
  if (dev$type == "mps") {
    eig <- torch::linalg_eigh(W$cpu()$to(dtype = torch::torch_float64()))
    return(lapply(eig, function(t) t$to(device = dev, dtype = W$dtype)))
  }
  if (dev$type == "cuda" && W$size(3) > 32) {
    eig <- torch::linalg_eigh(W$cpu())
    return(list(eig[[1]]$to(device = dev), eig[[2]]$to(device = dev)))
  }
  torch::linalg_eigh(W)
}

# Class codes (0-based) and probabilities from vote counts. Ties in the vote go
# to the lowest class code, matching dann's compute_mode.
#' @keywords internal
votes_to_class <- function(votes) {
  max.col(votes, ties.method = "first") - 1
}

#' @keywords internal
votes_to_prob <- function(votes, k) {
  votes / k
}
