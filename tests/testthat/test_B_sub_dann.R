noisy_normals <- function(n, seed) {
  set.seed(seed)
  base <- mlbench::mlbench.2dnormals(n, cl = 3, sd = 0.4)
  x <- cbind(base$x, matrix(runif(n * 4, -1, 1), n, 4))
  colnames(x) <- paste0("X", seq_len(ncol(x)))
  list(x = x, y = base$classes)
}

test_that("all interfaces fit and store the subspace", {
  d <- noisy_normals(200, 1)
  df <- as.data.frame(d$x)
  df$Y <- d$y
  rec <- recipes::recipe(Y ~ ., data = df)

  fits <- list(
    sub_dann(as.data.frame(d$x), d$y, numDim = 2, device = "cpu"),
    sub_dann(d$x, d$y, numDim = 2, device = "cpu"),
    sub_dann(Y ~ ., df, numDim = 2, device = "cpu"),
    sub_dann(rec, df, numDim = 2, device = "cpu")
  )
  for (m in fits) {
    expect_s3_class(m, "torch_sub_dann")
    expect_equal(m$numDim, 2)
    expect_equal(dim(m$subspace$units), c(6, 6))
  }
})

test_that("numDim is clamped", {
  d <- noisy_normals(150, 2)
  expect_message(m <- sub_dann(d$x, d$y, numDim = 0, device = "cpu"), "numDim cannot be less than one")
  expect_equal(m$numDim, 1)
  expect_message(m <- sub_dann(d$x, d$y, numDim = 50, device = "cpu"), "numDim cannot be greater")
  expect_equal(m$numDim, 6)
})

test_that("bad input errors", {
  d <- noisy_normals(150, 3)
  expect_error(sub_dann(1:10, device = "cpu"), "not defined")
  expect_error(sub_dann(d$x, d$y, sphere = "bad", device = "cpu"), "sphere")
  expect_error(sub_dann(d$x, d$y, weighted = NA, device = "cpu"), "weighted")
})

test_that("print shows parameters", {
  d <- noisy_normals(150, 4)
  m <- sub_dann(d$x, d$y, numDim = 2, device = "cpu")
  expect_output(print(m), "numDim : 2")
  expect_output(print(m), "sphere : mcd")
})

test_that("predictions have the right structure", {
  skip_if_no_torch()
  d <- noisy_normals(300, 5)
  m <- sub_dann(d$x, d$y, numDim = 2, device = "cpu")
  cls <- predict(m, d$x)
  prob <- predict(m, d$x, "prob")
  expect_named(cls, ".pred_class")
  expect_named(prob, c(".pred_1", ".pred_2", ".pred_3"))
  expect_equal(rowSums(as.matrix(prob)), rep(1, 300))
  expect_error(predict(m, d$x[, 1:3]))
})

test_that("matches dann::sub_dann", {
  skip_if_no_torch()
  skip_if_not_installed("dann")
  tr <- noisy_normals(500, 6)
  te <- noisy_normals(300, 7)
  for (nd in c(1, 2, 6)) {
    # sphere = "mcd" samples at random, so fit both from the same seed.
    set.seed(100 + nd)
    fm <- sub_dann(tr$x, tr$y, numDim = nd, device = "cpu")
    set.seed(100 + nd)
    dm <- suppressMessages(dann::sub_dann(tr$x, tr$y, numDim = nd))
    agree <- mean(predict(fm, te$x)$.pred_class == predict(dm, te$x)$.pred_class)
    expect_gte(agree, 0.995, label = paste("numDim", nd))
  }
})

test_that("sub_dann ignores noise dimensions better than dann", {
  skip_if_no_torch()
  tr <- noisy_normals(600, 8)
  te <- noisy_normals(400, 9)
  sub <- sub_dann(tr$x, tr$y, numDim = 2, device = "cpu")
  full <- dann(tr$x, tr$y, device = "cpu")
  acc_sub <- mean(predict(sub, te$x)$.pred_class == te$y)
  acc_full <- mean(predict(full, te$x)$.pred_class == te$y)
  expect_gt(acc_sub, 0.8)
  expect_gte(acc_sub, acc_full - 0.02)
})
