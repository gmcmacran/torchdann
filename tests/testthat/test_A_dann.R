###############################################
# Fitting: interfaces, clamping, validation
###############################################
test_that("all interfaces fit the same model", {
  train <- circle_df(200, 1)
  x <- as.matrix(train[, 1:2])
  rec <- recipes::recipe(Y ~ X1 + X2, data = train)

  m_df <- dann(train[, 1:2], train$Y, device = "cpu")
  m_mat <- dann(x, train$Y, device = "cpu")
  m_form <- dann(Y ~ X1 + X2, train, device = "cpu")
  m_rec <- dann(rec, train, device = "cpu")

  for (m in list(m_df, m_mat, m_form, m_rec)) {
    expect_s3_class(m, "torch_dann")
    expect_equal(unname(m$X), unname(x))
    expect_equal(m$Y, as.numeric(train$Y) - 1)
    expect_equal(m$levels, levels(train$Y))
    expect_equal(m$neighborhood_size, 50)
  }
})

test_that("model holds no torch tensors", {
  train <- circle_df(100, 2)
  m <- dann(Y ~ X1 + X2, train, device = "cpu")
  is_tensor <- vapply(m, function(v) inherits(v, "torch_tensor"), logical(1))
  expect_false(any(is_tensor))
})

test_that("parameters are clamped with messages", {
  train <- circle_df(100, 3)
  expect_message(m <- dann(Y ~ X1 + X2, train, k = 0, neighborhood_size = 5, device = "cpu"), "k cannot be less than 1")
  expect_equal(m$k, 1)
  expect_message(
    expect_message(m <- dann(Y ~ X1 + X2, train, k = 500, neighborhood_size = 5, device = "cpu"), "k cannot be greater"),
    "Changing neighborhood_size"
  )
  expect_equal(m$k, 100)
  expect_equal(m$neighborhood_size, 100)
  expect_message(m <- dann(Y ~ X1 + X2, train, neighborhood_size = 1000, device = "cpu"), "neighborhood_size cannot be greater")
  expect_message(m <- dann(Y ~ X1 + X2, train, epsilon = -1, device = "cpu"), "epsilon cannot be less than zero")
  expect_equal(m$epsilon, 0)
})

test_that("bad input errors", {
  train <- circle_df(100, 4)
  expect_error(dann(1:10, device = "cpu"), "not defined")
  expect_error(dann(Y ~ X1 + X2, train, device = "gpu"), "'device'")
  expect_error(dann(Y ~ X1 + X2, train, batch_size = 0, device = "cpu"), "batch_size")
  expect_error(dann(Y ~ X1 + X2, train, foo = 1, device = "cpu"))
  one_class <- train
  one_class$Y <- factor(rep("a", 100))
  expect_error(dann(Y ~ X1 + X2, one_class, device = "cpu"), "at least two classes")
  expect_error(dann(Y ~ X1 + X2, train[1, ], device = "cpu"), "at least two rows")
})

test_that("print shows parameters", {
  train <- circle_df(100, 5)
  m <- dann(Y ~ X1 + X2, train, k = 3, device = "cpu")
  expect_output(print(m), "k : 3")
  expect_output(print(m), "device : cpu")
  expect_output(print(m), "batch_size : auto")
})

###############################################
# Prediction structure
###############################################
test_that("predictions follow tidymodels conventions", {
  skip_if_no_torch()
  train <- circle_df(300, 6)
  test <- circle_df(150, 7)
  m <- dann(Y ~ X1 + X2, train, device = "cpu")

  cls <- predict(m, test, "class")
  expect_s3_class(cls, "tbl_df")
  expect_named(cls, ".pred_class")
  expect_equal(levels(cls$.pred_class), levels(train$Y))
  expect_equal(nrow(cls), nrow(test))

  prob <- predict(m, test, "prob")
  expect_named(prob, c(".pred_1", ".pred_2"))
  expect_equal(rowSums(as.matrix(prob)), rep(1, nrow(test)))

  expect_error(predict(m, test, "raw"))
  expect_error(predict(m, test, c("class", "prob")), "length one")
  expect_error(predict(m, test, "class", foo = 1))
})

test_that("unused levels get a zero probability column", {
  skip_if_no_torch()
  train <- circle_df(200, 8)
  train$Y <- factor(train$Y, levels = c("1", "2", "3"))
  m <- dann(Y ~ X1 + X2, train, device = "cpu")
  prob <- predict(m, train, "prob")
  expect_named(prob, c(".pred_1", ".pred_2", ".pred_3"))
  expect_true(all(prob$.pred_3 == 0))
  expect_equal(levels(predict(m, train)$.pred_class), c("1", "2", "3"))
})

test_that("missing values in new_data error", {
  skip_if_no_torch()
  train <- circle_df(100, 9)
  m <- dann(as.matrix(train[, 1:2]), train$Y, device = "cpu")
  test <- as.matrix(train[1:5, 1:2])
  test[2, 1] <- NA
  expect_error(predict(m, test), "missing values")
})

test_that("zero row new_data returns zero rows", {
  skip_if_no_torch()
  train <- circle_df(100, 10)
  m <- dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(nrow(predict(m, train[0, ])), 0)
  expect_equal(nrow(predict(m, train[0, ], "prob")), 0)
})

###############################################
# Parity with dann
###############################################
test_that("matches dann up to rounding on data without ties", {
  skip_if_no_torch()
  skip_if_not_installed("dann")
  for (cfg in list(c(n = 400, p = 2, C = 2), c(n = 500, p = 5, C = 3), c(n = 300, p = 10, C = 4))) {
    d <- make_blobs(cfg[["n"]] + 200, cfg[["p"]], cfg[["C"]], seed = cfg[["p"]])
    tr <- seq_len(cfg[["n"]])
    te <- setdiff(seq_len(nrow(d$x)), tr)

    fd <- dann(d$x[tr, ], d$y[tr], k = 7, neighborhood_size = 60, device = "cpu")
    dd <- dann::dann(d$x[tr, ], d$y[tr], k = 7, neighborhood_size = 60)

    expect_gte(mean(predict(fd, d$x[te, ])$.pred_class == predict(dd, d$x[te, ])$.pred_class), 0.999)
    expect_gte(prob_match_share(predict(fd, d$x[te, ], "prob"), predict(dd, d$x[te, ], "prob")), 0.999)
  }
})

test_that("accuracy matches dann on mlbench problems", {
  skip_if_no_torch()
  skip_if_not_installed("dann")
  problems <- list(
    circle = function(n) mlbench::mlbench.circle(n, 2),
    spirals = function(n) mlbench::mlbench.spirals(n, 1, sd = 0.05),
    normals = function(n) mlbench::mlbench.2dnormals(n, cl = 3, sd = 0.4)
  )
  for (nm in names(problems)) {
    set.seed(11)
    tr <- problems[[nm]](600)
    te <- problems[[nm]](400)
    colnames(tr$x) <- colnames(te$x) <- c("X1", "X2")
    fd <- dann(tr$x, tr$classes, device = "cpu")
    dd <- dann::dann(tr$x, tr$classes)
    acc_f <- mean(predict(fd, te$x)$.pred_class == te$classes)
    acc_d <- mean(predict(dd, te$x)$.pred_class == te$classes)
    expect_lt(abs(acc_f - acc_d), 0.02, label = nm)
  }
})

test_that("dann's hand-checked problem 2 (rank deficient W) is reproduced", {
  skip_if_no_torch()
  xTrain <- cbind(
    X1 = c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5),
    X2 = c(6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    X3 = c(10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
  )
  yTrain <- rep(1:5, each = 2)
  xTest <- cbind(
    X1 = c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5),
    X2 = c(7, 7, 8, 8, 10, 10, 12, 12, 14, 14),
    X3 = c(10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
  )
  m <- dann(xTrain, yTrain, 1, 4, 1, device = "cpu")
  correct <- factor(c(1, 1, 2, 2, 3, 2, 4, 4, 5, 5), levels = as.character(1:5))
  expect_equal(predict(m, xTest)$.pred_class, correct)
})
