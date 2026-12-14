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
  expect_no_error(sub_dann(train[, 1:2], yTrain, device = "cpu"))
  expect_no_error(sub_dann(Y ~ X1 + X2, train, device = "cpu"))
  expect_no_error(sub_dann(xTrain, yTrain, device = "cpu"))
  expect_no_error(sub_dann(rec_obj, train, device = "cpu"))
})

rm(train, xTrain, yTrain, rec_obj)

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
# All legitimate values of weighted work
###############################################
subDannPreds <- sub_dann(xTrain, yTrain, 2, 5, 1, FALSE, "mcd", 2, device = "cpu")
test_that("No errors?", {
  expect_no_error(sub_dann(xTrain, yTrain, 2, 5, 1, FALSE, "mcd", 2, device = "cpu"))
  expect_no_error(sub_dann(xTrain, yTrain, 2, 5, 1, TRUE, "mcd", 2, device = "cpu"))
})

###############################################
# All legitimate values of sphere work
###############################################
test_that("Validate structure", {
  expect_no_error(sub_dann(xTrain, yTrain, 2, 50, 1, FALSE, "mve", 2, device = "cpu"))
  expect_no_error(sub_dann(xTrain, yTrain, 2, 50, 1, FALSE, "mcd", 2, device = "cpu"))
  expect_no_error(sub_dann(xTrain, yTrain, 2, 50, 1, FALSE, "classical", 2, device = "cpu"))
  expect_no_error(sub_dann(xTrain, yTrain, 2, 50, 1, FALSE, "none", 2, device = "cpu"))
})

###############################################
# default values match
###############################################
test_that("Default values match?", {
  expect_true(formals(dann)$k == formals(sub_dann)$k)
  expect_true(formals(dann)$neighborhood_size == formals(sub_dann)$neighborhood_size)
  expect_true(formals(dann)$epsilon == formals(sub_dann)$epsilon)
})

test_that("Default values match?", {
  expect_true(formals(sub_dann)$k == formals(sub_dann.data.frame)$k)
  expect_true(formals(sub_dann)$neighborhood_size == formals(sub_dann.data.frame)$neighborhood_size)
  expect_true(formals(sub_dann)$epsilon == formals(sub_dann.data.frame)$epsilon)
  expect_true(formals(sub_dann)$weighted == formals(sub_dann.data.frame)$weighted)
  expect_true(formals(sub_dann)$sphere == formals(sub_dann.data.frame)$sphere)
  expect_true(formals(sub_dann)$numDim == formals(sub_dann.data.frame)$numDim)
})

test_that("Default values match?", {
  expect_true(formals(sub_dann)$k == formals(sub_dann.default)$k)
  expect_true(formals(sub_dann)$neighborhood_size == formals(sub_dann.default)$neighborhood_size)
  expect_true(formals(sub_dann)$epsilon == formals(sub_dann.default)$epsilon)
  expect_true(formals(sub_dann)$weighted == formals(sub_dann.default)$weighted)
  expect_true(formals(sub_dann)$sphere == formals(sub_dann.default)$sphere)
  expect_true(formals(sub_dann)$numDim == formals(sub_dann.default)$numDim)
})

test_that("Default values match?", {
  expect_true(formals(sub_dann)$k == formals(sub_dann.formula)$k)
  expect_true(formals(sub_dann)$epsilon == formals(sub_dann.formula)$epsilon)
  expect_true(formals(sub_dann)$weighted == formals(sub_dann.formula)$weighted)
  expect_true(formals(sub_dann)$sphere == formals(sub_dann.formula)$sphere)
})

test_that("Default values match?", {
  expect_true(formals(sub_dann)$k == formals(sub_dann.matrix)$k)
  expect_true(formals(sub_dann)$neighborhood_size == formals(sub_dann.matrix)$neighborhood_size)
  expect_true(formals(sub_dann)$epsilon == formals(sub_dann.matrix)$epsilon)
  expect_true(formals(sub_dann)$weighted == formals(sub_dann.matrix)$weighted)
  expect_true(formals(sub_dann)$sphere == formals(sub_dann.matrix)$sphere)
  expect_true(formals(sub_dann)$numDim == formals(sub_dann.matrix)$numDim)
})

test_that("Default values match?", {
  expect_true(formals(sub_dann)$k == formals(sub_dann.recipe)$k)
  expect_true(formals(sub_dann.formula)$neighborhood_size == formals(sub_dann.recipe)$neighborhood_size)
  expect_true(formals(sub_dann)$epsilon == formals(sub_dann.recipe)$epsilon)
  expect_true(formals(sub_dann)$weighted == formals(sub_dann.recipe)$weighted)
  expect_true(formals(sub_dann)$sphere == formals(sub_dann.recipe)$sphere)
  expect_true(formals(sub_dann.formula)$numDim == formals(sub_dann.recipe)$numDim)
})


###############################################
# Input checking
###############################################
#######
# Data checks
#######
chars <- matrix("A", nrow = 5, ncol = 2)
colnames(chars) <- c("X1", "X2")
test_that("Nonnumeric inputs error", {
  expect_error(sub_dann(chars, yTrain, 3, 10, 1, device = "cpu"), "must be numeric")
  expect_error(sub_dann(xTrain, chars, 3, 10, 1, device = "cpu"), "numeric")
})
rm(chars)

missingValues <- xTrain
missingValues[1, 1] <- NA
test_that("Missing values in inputs error", {
  expect_error(sub_dann(missingValues, yTrain, device = "cpu"), "should not contain NA")
})
missingValues <- yTrain
missingValues[1] <- NA
test_that("Missing values in inputs error", {
  expect_error(sub_dann(xTrain, missingValues, device = "cpu"), "should not contain missing values")
})
rm(missingValues)

test_that("non-finite predictors error at fit time", {
  for (value in c(Inf, -Inf, NaN)) {
    bad <- xTrain
    bad[1, 1] <- value
    # sphere = "none" skips fpc's own finite check, so it fitted before.
    for (sphere in c("mcd", "none")) {
      expect_error(
        sub_dann(bad, yTrain, sphere = sphere, device = "cpu"), "Inf",
        label = paste(format(value), sphere)
      )
    }
    badTrain <- dat
    badTrain$X1[1] <- value
    expect_error(sub_dann(Y ~ X1 + X2, badTrain, device = "cpu"), "Inf", label = format(value))
  }
})

xTrainrowMissing <- xTrain[1:(nrow(xTrain) - 1), ]
yTrainrowMissing <- yTrain[1:(length(yTrain) - 1)]
test_that("Different numbers of rows in xTrain and yTrain error.", {
  expect_error(sub_dann(xTrainrowMissing, yTrain, device = "cpu"), "one value per row")
  expect_error(sub_dann(xTrain, yTrainrowMissing, device = "cpu"), "one value per row")
})
rm(xTrainrowMissing, yTrainrowMissing)

noDataxTrain <- xTrain[0, ]
noDatayTrain <- yTrain[0]
test_that("No rows in inputs error", {
  expect_error(sub_dann(noDataxTrain, noDatayTrain, device = "cpu"), "at least one row")
})
rm(noDataxTrain, noDatayTrain)

#######
# non data checks
#######
test_that("k checks works", {
  expect_message(sub_dann(xTrain, yTrain, "3", 100, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
  expect_message(sub_dann(xTrain, yTrain, 100000, 100, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
  expect_message(sub_dann(xTrain, yTrain, 0, 3, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
})

test_that("neighborhood_size checks works", {
  expect_message(sub_dann(xTrain, yTrain, 2, "3", 1, FALSE, "mcd", 2, device = "cpu"), NULL)
  expect_message(sub_dann(xTrain, yTrain, 2, 100000, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
  expect_message(sub_dann(xTrain, yTrain, 2, 0, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
  expect_message(sub_dann(xTrain, yTrain, 4, 3, 1, FALSE, "mcd", 2, device = "cpu"), NULL)
})

test_that("epsilon checks works", {
  expect_error(sub_dann(xTrain, yTrain, 2, 2, "1", FALSE, "mcd", 2, device = "cpu"), "'epsilon' should be numeric")
  expect_message(sub_dann(xTrain, yTrain, 2, 2, -1, FALSE, "mcd", 2, device = "cpu"), NULL)
})

test_that("weighted checks works", {
  expect_error(sub_dann(xTrain, yTrain, 2, 2, 1, "TRUE", "mcd", 2, device = "cpu"), "'weighted'")
})

test_that("sphere checks works", {
  expect_error(sub_dann(xTrain, yTrain, 2, 2, 1, FALSE, FALSE, 2, device = "cpu"), "'sphere'")
  expect_error(sub_dann(xTrain, yTrain, 2, 2, 1, FALSE, "foo", 2, device = "cpu"), "'sphere'")
})

test_that("numDim checks works", {
  expect_error(sub_dann(xTrain, yTrain, 2, 2, 1, FALSE, "mcd", "2", device = "cpu"), "'numDim' should be numeric")
  expect_message(sub_dann(xTrain, yTrain, 2, 2, 1, FALSE, "mcd", 0, device = "cpu"), NULL)
})

test_that("... checks works", {
  expect_error(sub_dann(x = xTrainDF, y = yTrain, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(sub_dann(formula = Y ~ X1 + X2, data = dat, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(sub_dann(x = xTrain, y = yTrain, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
  expect_error(sub_dann(x = rec_obj, data = dat, k = 2, neighborhood_size = 2, epsilonn = 1, device = "cpu"), "must be empty")
})

###############################################
# torchdann: stored subspace and numDim clamping
###############################################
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

test_that("numDim is clamped to the stated values", {
  d <- noisy_normals(150, 2)
  expect_message(m <- sub_dann(d$x, d$y, numDim = 0, device = "cpu"), "numDim cannot be less than one")
  expect_equal(m$numDim, 1)
  expect_message(m <- sub_dann(d$x, d$y, numDim = 50, device = "cpu"), "numDim cannot be greater")
  expect_equal(m$numDim, 6)
})

test_that("bad sub_dann input errors with clear messages", {
  d <- noisy_normals(150, 3)
  expect_error(sub_dann(1:10, device = "cpu"), "not defined")
  expect_error(sub_dann(d$x, d$y, sphere = "bad", device = "cpu"), "sphere")
  expect_error(sub_dann(d$x, d$y, weighted = NA, device = "cpu"), "weighted")
})
