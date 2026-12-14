# torchdann's own kernel tests: batching, memory, numerical paths, devices
# and serialization.
###############################################
# Kernel invariances and edge cases
###############################################
test_that("batch size does not change results", {
  skip_if_no_torch()
  d <- make_blobs(400, 4, 3, seed = 21)
  m <- dann(d$x[1:300, ], d$y[1:300], device = "cpu")
  test <- d$x[301:400, ]
  ref <- predict(m, test, "prob", batch_size = 100)
  expect_equal(predict(m, test, "prob", batch_size = 1), ref)
  expect_equal(predict(m, test, "prob", batch_size = 7), ref)
  expect_equal(predict(m, test, "prob", batch_size = 1e6), ref)
})

test_that("memory budget sets the automatic batch size", {
  skip_if_no_torch()
  expect_equal(auto_batch_size(1000, 1000, 5, 100, 3, budget = 1e9), 1000)
  expect_equal(auto_batch_size(1000, 1000, 5, 100, 3, budget = 1), 1)
  # the delta method needs far more memory per row
  expect_lt(
    auto_batch_size(1e6, 1e5, 50, 50, 3, method = "delta", budget = 1e9),
    auto_batch_size(1e6, 1e5, 50, 50, 3, method = "gemm", budget = 1e9)
  )

  old <- options(torchdann.memory_budget = 123)
  on.exit(options(old))
  expect_equal(memory_budget(torch::torch_device("cpu")), 123)
})

test_that("an invalid memory budget errors", {
  skip_if_no_torch()
  old <- options(torchdann.memory_budget = NULL)
  on.exit(options(old))
  cpu <- torch::torch_device("cpu")
  bad <- list("1e9", NA, NaN, Inf, 0, -1, TRUE, c(1e9, 2e9))
  for (value in bad) {
    options(torchdann.memory_budget = value)
    expect_error(memory_budget(cpu), "torchdann.memory_budget", label = deparse(value))
  }

  d <- make_blobs(200, 3, 2, seed = 22)
  options(torchdann.memory_budget = NULL)
  m <- dann(d$x[1:150, ], d$y[1:150], device = "cpu")
  options(torchdann.memory_budget = "1e9")
  expect_error(predict(m, d$x[151:200, ]), "torchdann.memory_budget")
})

test_that("GEMM and difference-tensor distances agree", {
  skip_if_no_torch()
  d <- make_blobs(600, 6, 3, seed = 28)
  args <- list(
    X = d$x[1:400, ], Y = as.numeric(d$y[1:400]) - 1, n_classes = 3,
    Xtest = d$x[401:600, ], k = 5, neighborhood_size = 40, epsilon = 1, device = "cpu"
  )
  expect_equal(
    do.call(dann_votes_torch, c(args, method = "gemm")),
    do.call(dann_votes_torch, c(args, method = "delta"))
  )

  # A budget too small to cache Z builds it in row chunks instead.
  old <- options(torchdann.memory_budget = 4000)
  on.exit(options(old))
  expect_equal(
    do.call(dann_votes_torch, args),
    do.call(dann_votes_torch, c(args, method = "delta"))
  )
})

test_that("Cholesky path matches the eigendecomposition path", {
  skip_if_no_torch()
  d <- make_blobs(700, 8, 3, seed = 30)
  args <- list(
    X = d$x[1:500, ], Y = as.numeric(d$y[1:500]) - 1, n_classes = 3,
    Xtest = d$x[501:700, ], k = 5, neighborhood_size = 100, epsilon = 1, device = "cpu"
  )
  expect_equal(
    do.call(dann_votes_torch, args),
    do.call(dann_votes_torch, c(args, inverse = "eigh"))
  )
})

test_that("rank deficient neighborhoods are rescued", {
  skip_if_no_torch()
  d <- make_blobs(400, 4, 3, seed = 31)
  W <- torch::torch_zeros(2, 3, 3, dtype = torch::torch_float64())
  W[1, , ] <- diag(3)
  W[2, , ] <- diag(c(1, 1, 0)) # singular
  fast <- sigma_cholesky(W, torch::torch_zeros_like(W), 1, 1e8)
  expect_equal(torch::as_array(fast$ok), c(TRUE, FALSE))

  # A predictor that is constant makes every W singular, so every row goes
  # through the rescue. Results must match the eigendecomposition path.
  x <- cbind(d$x, X5 = 2)
  args <- list(
    X = x[1:300, ], Y = as.numeric(d$y[1:300]) - 1, n_classes = 3,
    Xtest = x[301:400, ], k = 5, neighborhood_size = 60, epsilon = 1, device = "cpu"
  )
  expect_equal(
    do.call(dann_votes_torch, args),
    do.call(dann_votes_torch, c(args, inverse = "eigh"))
  )
})

test_that("edge cases run", {
  skip_if_no_torch()
  # One predictor
  d1 <- make_blobs(200, 1, 2, seed = 22)
  m <- dann(d1$x, d1$y, device = "cpu")
  expect_equal(nrow(predict(m, d1$x)), 200)

  # k = 1 predicts the training labels on the training data
  d <- make_blobs(150, 3, 3, seed = 23)
  m <- dann(d$x, d$y, k = 1, neighborhood_size = 20, device = "cpu")
  expect_equal(predict(m, d$x)$.pred_class, d$y)

  # neighborhood is all of the training data
  m <- dann(d$x, d$y, k = 5, neighborhood_size = 150, device = "cpu")
  expect_equal(nrow(predict(m, d$x)), 150)

  # constant column makes W singular
  xc <- cbind(d$x, X4 = 3)
  m <- dann(xc, d$y, device = "cpu")
  expect_gt(mean(predict(m, xc)$.pred_class == d$y), 0.8)

  # a neighborhood holding a single class
  far <- rbind(matrix(rnorm(100), 50, 2), matrix(rnorm(100, mean = 100), 50, 2))
  colnames(far) <- c("X1", "X2")
  yf <- factor(rep(c("a", "b"), each = 50))
  m <- dann(far, yf, k = 3, neighborhood_size = 10, device = "cpu")
  expect_equal(predict(m, far)$.pred_class, yf)
})

test_that("non-finite training data is caught", {
  skip_if_no_torch()
  expect_error(
    dann_votes_torch(
      X = matrix(c(1, Inf, 3, 4), 2), Y = c(0, 1), n_classes = 2,
      Xtest = matrix(c(1, 1), 1), k = 1, neighborhood_size = 2, epsilon = 1, device = "cpu"
    ),
    "non-finite"
  )
})

###############################################
# Devices and serialization
###############################################
test_that("unavailable devices error clearly", {
  skip_if_no_torch()
  skip_if(torch::cuda_is_available())
  d <- make_blobs(100, 2, 2)
  m <- dann(d$x, d$y, device = "cuda")
  expect_error(predict(m, d$x), "CUDA is not available")
})

test_that("device = 'mps' errors when MPS is unavailable", {
  skip_if_no_torch()
  skip_if(mps_available())
  d <- make_blobs(100, 2, 2)
  m <- dann(d$x, d$y, device = "mps")
  expect_error(predict(m, d$x), "MPS is not available")
})

# Runs only on an Apple GPU that torch can see. MPS has no float64, so the
# float64 steps run in float32 there: compare like the dann comparison does,
# by the share of rows whose probabilities agree within 1e-4.
test_that("MPS matches CPU", {
  skip_on_cran()
  skip_if_no_mps()
  d <- make_blobs(700, 6, 4, seed = 25)
  test <- d$x[501:700, ]
  m <- dann(d$x[1:500, ], d$y[1:500], device = "cpu")
  expect_gte(prob_match_share(predict(m, test, "prob", device = "mps"), predict(m, test, "prob")), 0.999)

  s <- sub_dann(d$x[1:500, ], d$y[1:500], numDim = 3, device = "cpu")
  expect_gte(prob_match_share(predict(s, test, "prob", device = "mps"), predict(s, test, "prob")), 0.999)

  w <- make_blobs(500, 40, 3, seed = 27)
  m <- dann(w$x[1:400, ], w$y[1:400], device = "cpu")
  expect_gte(
    prob_match_share(predict(m, w$x[401:500, ], "prob", device = "mps"), predict(m, w$x[401:500, ], "prob")),
    0.999
  )
})

test_that("CUDA matches CPU", {
  skip_on_cran()
  skip_if_no_cuda()
  d <- make_blobs(700, 6, 4, seed = 25)
  m <- dann(d$x[1:500, ], d$y[1:500], device = "cpu")
  test <- d$x[501:700, ]
  expect_equal(predict(m, test, "prob", device = "cuda"), predict(m, test, "prob"))

  s <- sub_dann(d$x[1:500, ], d$y[1:500], numDim = 3, device = "cpu")
  expect_equal(predict(s, test, "prob", device = "cuda"), predict(s, test, "prob"))

  # P > 32 takes the CPU eigensolver path on CUDA
  w <- make_blobs(500, 40, 3, seed = 27)
  m <- dann(w$x[1:400, ], w$y[1:400], device = "cpu")
  expect_equal(predict(m, w$x[401:500, ], "prob", device = "cuda"), predict(m, w$x[401:500, ], "prob"))
})

test_that("models survive saveRDS and readRDS", {
  skip_if_no_torch()
  d <- make_blobs(300, 3, 3, seed = 26)
  m <- dann(d$x[1:200, ], d$y[1:200], device = "cpu")
  s <- sub_dann(d$x[1:200, ], d$y[1:200], numDim = 2, device = "cpu")
  before <- list(predict(m, d$x[201:300, ]), predict(s, d$x[201:300, ]))

  path <- tempfile(fileext = ".rds")
  on.exit(unlink(path))
  saveRDS(list(m, s), path)
  loaded <- readRDS(path)
  expect_equal(predict(loaded[[1]], d$x[201:300, ]), before[[1]])
  expect_equal(predict(loaded[[2]], d$x[201:300, ]), before[[2]])
})
