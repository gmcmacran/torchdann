skip_if_no_torch()

library(mlbench, warn.conflicts = FALSE)
library(dplyr, warn.conflicts = FALSE)
library(recipes, warn.conflicts = FALSE)


###############################################
# Test different interfaces
###############################################
# dann does not do much during fit.
# So data does not matter.
# Confirming all interfaces work and return the
# same results.

set.seed(1)
train <- mlbench.2dnormals(1000, cl = 2, r = sqrt(2), sd = .2) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "Y")

xTrain <- train |>
  select(X1, X2) |>
  as.matrix()

yTrain <- train |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

rec_obj <- recipe(Y ~ X1 + X2, data = train)

test_that("No errors?", {
  expect_no_error(dann(train[, 1:2], yTrain, device = "cpu"))
  expect_no_error(dann(Y ~ X1 + X2, train, device = "cpu"))
  expect_no_error(dann(xTrain, yTrain, device = "cpu"))
  expect_no_error(dann(rec_obj, train, device = "cpu"))
})

rm(train, xTrain, yTrain, rec_obj)

###############################################
# default values match
###############################################
test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(dann.data.frame)$k)
  expect_true(formals(dann)$neighborhood_size == formals(dann.data.frame)$neighborhood_size)
  expect_true(formals(dann)$epsilon == formals(dann.data.frame)$epsilon)
})

test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(dann.formula)$k)
  expect_true(formals(dann)$epsilon == formals(dann.formula)$epsilon)
})

test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(dann.default)$k)
  expect_true(formals(dann)$neighborhood_size == formals(dann.default)$neighborhood_size)
  expect_true(formals(dann)$epsilon == formals(dann.default)$epsilon)
})

test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(dann.matrix)$k)
  expect_true(formals(dann)$neighborhood_size == formals(dann.matrix)$neighborhood_size)
  expect_true(formals(dann)$epsilon == formals(dann.matrix)$epsilon)
})

test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(dann.recipe)$k)
  expect_true(formals(dann.formula)$neighborhood_size == formals(dann.recipe)$neighborhood_size)
  expect_true(formals(dann)$epsilon == formals(dann.recipe)$epsilon)
})

###############################################
# Create data for checking
###############################################
set.seed(1)
xTest <- matrix(0, nrow = 100, ncol = 2)
xTrain <- matrix(0, nrow = 100, ncol = 2)

xTrain[, 1] <- runif(100, -10, 1)
xTrain[, 2] <- runif(100, -1, 1)
yTrain <- c(rep(1, 50), rep(2, 50))

xTest[, 1] <- runif(100, -1, 1)
xTest[, 2] <- runif(100, -1, 1)

colnames(xTrain) <- c("X1", "X2")
colnames(xTest) <- c("X1", "X2")

xTrainDF <- tibble::tibble(X1 = xTrain[, 1], X2 = xTrain[, 2])
colnames(xTrainDF) <- c("X1", "X2")
dat <- dplyr::mutate(xTrainDF, Y = yTrain)
rec_obj <- recipe(formula = Y ~ X1 + X2, data = dat)

###############################################
# Input checking
###############################################
#######
# Data checks
#######
chars <- matrix("A", nrow = 5, ncol = 2)
colnames(chars) <- c("X1", "X2")
test_that("Nonnumeric inputs error", {
  expect_error(dann(chars, yTrain, 3, 3, 1, device = "cpu"), "must be numeric")
  expect_error(dann(xTrain, chars, 3, 3, 1, device = "cpu"), "numeric")
})
rm(chars)

missingValues <- xTrain
missingValues[1, 1] <- NA
test_that("Missing values in inputs error", {
  expect_error(dann(missingValues, yTrain, k = 1, neighborhood_size = 2, device = "cpu"), "should not contain NA")
})

missingValues <- yTrain
missingValues[1] <- NA
test_that("Missing values in inputs error", {
  expect_error(dann(xTrain, missingValues, device = "cpu"), "should not contain missing values")
})
rm(missingValues)

test_that("non-finite predictors error at fit time", {
  for (value in c(Inf, -Inf, NaN)) {
    bad <- xTrain
    bad[1, 1] <- value
    expect_error(dann(bad, yTrain, device = "cpu"), "Inf", label = format(value))
    badTrain <- dat
    badTrain$X1[1] <- value
    expect_error(dann(Y ~ X1 + X2, badTrain, device = "cpu"), "Inf", label = format(value))
  }
})

xTrainrowMissing <- xTrain[1:(nrow(xTrain) - 1), ]
yTrainrowMissing <- yTrain[1:(length(yTrain) - 1)]
test_that("Different numbers of rows in xTrain and yTrain error.", {
  expect_error(dann(xTrainrowMissing, yTrain, device = "cpu"), "one value per row")
  expect_error(dann(xTrain, yTrainrowMissing, device = "cpu"), "one value per row")
})
rm(xTrainrowMissing, yTrainrowMissing)

noDataxTrain <- xTrain[0, ]
noDatayTrain <- yTrain[0]
test_that("No rows in inputs error", {
  expect_error(suppressMessages(dann(noDataxTrain, noDatayTrain, device = "cpu")), "at least one row")
  expect_error(suppressMessages(dann(xTrain, noDatayTrain, device = "cpu")), "one value per row")
})
rm(noDataxTrain, noDatayTrain)

#######
# non data checks
#######
test_that("k checks works", {
  expect_message(dann(xTrain, yTrain, "3", 100, 1, device = "cpu"), NULL)
  expect_message(dann(xTrain, yTrain, 100000, 100, 1, device = "cpu"), NULL)
  expect_message(dann(xTrain, yTrain, 0, 3, 1, device = "cpu"), NULL)
})

test_that("neighborhood_size checks works", {
  expect_message(dann(xTrain, yTrain, 2, "3", 1, device = "cpu"), NULL)
  expect_message(dann(xTrain, yTrain, 2, 100000, 1, device = "cpu"), NULL)
  expect_message(dann(xTrain, yTrain, 2, 0, 1, device = "cpu"), NULL)
})

test_that("epsilon checks works", {
  expect_error(dann(xTrain, yTrain, 2, 2, "1", device = "cpu"), "'epsilon' should be numeric")
  expect_message(dann(xTrain, yTrain, 2, 2, -1, device = "cpu"), NULL)
})

test_that("... checks works", {
  expect_error(dann(x = xTrainDF, y = yTrain, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(dann(formula = Y ~ X1 + X2, data = dat, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(dann(x = xTrain, y = yTrain, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(dann(x = rec_obj, data = dat, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
})

#######
# Too few rows to build any neighborhood
#######
oneRowX <- matrix(c(1, 2), nrow = 1, ncol = 2)
colnames(oneRowX) <- c("X1", "X2")
oneRowY <- factor("a", levels = c("a", "b"))

# A neighborhood_size must be at least 2 and at most nrow(x), so a single row
# cannot be corrected into a usable model. Error rather than clamping to a
# value the constructor then rejects.
test_that("Fewer than two rows errors", {
  expect_error(dann(oneRowX, oneRowY, k = 5, device = "cpu"), "at least two rows")
  expect_error(sub_dann(oneRowX, oneRowY, k = 5, device = "cpu"), "at least two rows")
})

rm(oneRowX, oneRowY)

###############################################
# torchdann: model contents and torch arguments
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

test_that("parameters are clamped to the stated values", {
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

test_that("device, batch_size and class checks work", {
  train <- circle_df(100, 4)
  expect_error(dann(1:10, device = "cpu"), "not defined")
  expect_error(dann(Y ~ X1 + X2, train, device = "gpu"), "'device'")
  expect_error(dann(Y ~ X1 + X2, train, batch_size = 0, device = "cpu"), "batch_size")
  one_class <- train
  one_class$Y <- factor(rep("a", 100))
  expect_error(dann(Y ~ X1 + X2, one_class, device = "cpu"), "at least two classes")
})
