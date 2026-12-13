skip_if_no_torch()

library(mlbench, warn.conflicts = FALSE)
library(dplyr, warn.conflicts = FALSE)
library(recipes, warn.conflicts = FALSE)
library(tibble, warn.conflicts = FALSE)

###############################################
# Easy problems
###############################################
######################
# Problem 1
######################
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

test <- mlbench.2dnormals(1000, cl = 2, r = sqrt(2), sd = .2) |>
  tibble::as_tibble()
colnames(test) <- c("X1", "X2", "Y")

xTest <- test |>
  select(X1, X2) |>
  as.matrix()

yTest <- test |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

model <- sub_dann(xTrain, yTrain, 5, 50, 1, FALSE, "mcd", 2, device = "cpu")
sub_dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(sub_dannPreds))
  expect_true(is.factor(sub_dannPreds$.pred_class))
  expect_true(nrow(sub_dannPreds) == nrow(xTest))
})

test_that("Compare predictions to observed #1", {
  expect_true(all(sub_dannPreds == yTest))
})

rm(train, test)
rm(xTrain, yTrain)
rm(xTest, yTest)
rm(model, sub_dannPreds)

######################
# Problem 2
######################
set.seed(1)
train <- mlbench.hypercube(n = 1000, d = 3, sides = rep(1, 3), sd = 0.1) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "X3", "Y")

xTrain <- train |>
  select(X1, X2, X3) |>
  as.matrix()

yTrain <- train |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

test <- mlbench.hypercube(n = 1000, d = 3, sides = rep(1, 3), sd = 0.1) |>
  tibble::as_tibble()
colnames(test) <- c("X1", "X2", "X3", "Y")

xTest <- test |>
  select(X1, X2, X3) |>
  as.matrix()

yTest <- test |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

model <- sub_dann(xTrain, yTrain, 5, 60, 1, FALSE, "mcd", 3, device = "cpu")
sub_dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(sub_dannPreds))
  expect_true(is.factor(sub_dannPreds$.pred_class))
  expect_true(nrow(sub_dannPreds) == nrow(xTest))
})

test_that("Compare predictions to observed #2", {
  expect_true(mean(sub_dannPreds == yTest) >= .90)
})

######################
# probabilities
######################
xTest <- matrix(0, nrow = 100, ncol = 2)
xTrain <- matrix(0, nrow = 100, ncol = 2)

xTrain[, 1] <- runif(100)
xTrain[, 2] <- runif(100)
yTrain <- c(rep(-3, 2), rep(-2, 3))

xTest[, 1] <- runif(100)
xTest[, 2] <- runif(100)

colnames(xTrain) <- c("X1", "X2")
colnames(xTest) <- c("X1", "X2")

yTrain <- c(rep(0, 50), rep(1, 50))
model <- sub_dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
sub_dannPreds <- predict(model, xTest, "prob")

test_that("Validate structure", {
  expect_true(is_tibble(sub_dannPreds))
  expect_true(is.numeric(sub_dannPreds$.pred_0))
  expect_true(is.numeric(sub_dannPreds$.pred_1))
  expect_true(nrow(sub_dannPreds) == nrow(xTest))
  expect_true(ncol(sub_dannPreds) == 2)
  expect_true(all(colnames(sub_dannPreds) == c(".pred_0", ".pred_1")))
})

yTrain <- c(rep(-4, 50), rep(-1, 50))
model <- sub_dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
sub_dannPreds <- predict(model, xTest, "prob")
test_that("Validate structure", {
  expect_true(is_tibble(sub_dannPreds))
  expect_true(is.numeric(sub_dannPreds[[".pred_-4"]]))
  expect_true(is.numeric(sub_dannPreds[[".pred_-1"]]))
  expect_true(nrow(sub_dannPreds) == nrow(xTest))
  expect_true(ncol(sub_dannPreds) == 2)
  expect_true(all(colnames(sub_dannPreds) == c(".pred_-4", ".pred_-1")))
})

rm(train, test)
rm(xTest, yTest)
rm(model, sub_dannPreds)

###############################################
# Confirm class probabilities look correct.
###############################################
######################
# Generate problem
######################
set.seed(1)
train <- mlbench.circle(20, 2) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "Y")

xTrain <- train |>
  select(X1, X2) |>
  as.matrix()

yTrain <- train |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

test <- mlbench.circle(20, 2) |>
  tibble::as_tibble()
colnames(test) <- c("X1", "X2", "Y")

xTest <- test |>
  select(X1, X2) |>
  as.matrix()

yTest <- test |>
  pull(Y) |>
  as.numeric() |>
  as.vector()

######################
# K
######################
ks <- c(1, 2, 5, 10)
for (i in seq_len(length(ks))) {
  k <- ks[i]

  model <- sub_dann(xTrain, yTrain, k, 15, 1, FALSE, "mcd", 2, device = "cpu")
  sub_dannPreds <- predict(model, xTest, "prob")

  test_that("Validate structure", {
    expect_true(is_tibble(sub_dannPreds))
    expect_true(is.numeric(sub_dannPreds$.pred_1))
    expect_true(is.numeric(sub_dannPreds$.pred_2))
    expect_true(nrow(sub_dannPreds) == nrow(xTest))
    expect_true(ncol(sub_dannPreds) == 2)
    expect_true(all(colnames(sub_dannPreds) == c(".pred_1", ".pred_2")))
  })

  test_that("Confirm class probabilities sum to 1", {
    expect_true(all(rowSums(sub_dannPreds) == 1))
  })

  possibleProb <- 0:k / k
  sub_dannPreds <- as.matrix(sub_dannPreds)
  test_that("Confirm class probabilities are divisible by k", {
    expect_true(all(sub_dannPreds %in% possibleProb))
  })
}

rm(train, test)
rm(xTrain, yTrain)
rm(xTest, yTest)
rm(k, ks)

###############################################
# predict works regardless of interface
###############################################

set.seed(1)
train <- mlbench.2dnormals(50, cl = 2, r = sqrt(2), sd = .2) |>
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

model <- sub_dann(train[, 1:2], yTrain, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, train[, 1:2]))
})

model <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, train))
})

model <- sub_dann(xTrain, yTrain, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, xTrain))
})

model <- sub_dann(rec_obj, train, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, train))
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

model <- sub_dann(xTrain, yTrain, 2, 5, 1, device = "cpu")

###############################################
# All legitimate values of type work
###############################################
test_that("No errors?", {
  expect_no_error(predict(model, xTest, "class"))
  expect_no_error(predict(model, xTest, "prob"))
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
  expect_error(predict(model, chars, "class"), "Can't convert")
  expect_error(predict(model, chars, "prob"), "Can't convert")
})
rm(chars)

missingValues <- xTrain
missingValues[1] <- NA
test_that("Missing values in inputs error", {
  expect_error(predict(model, missingValues, "class"), "missing values")
})
rm(missingValues)

noDataxTrain <- xTrain[0, ]
test_that("No rows in new_data return no predictions", {
  for (type in c("class", "prob")) {
    empty <- predict(model, noDataxTrain, type)
    full <- predict(model, xTest, type)
    expect_equal(nrow(empty), 0, label = type)
    expect_identical(lapply(empty, class), lapply(full, class), label = type)
  }
})
rm(noDataxTrain)

#######
# non data checks
#######
test_that("probability checks works", {
  expect_error(predict(model, xTest, "foo"), "must be one of")
  expect_error(predict(model, xTest, c("class", "prob")), "length one")
})

###############################################
# Levels carrying no training rows
###############################################
set.seed(2)
emptyN <- 200
emptyX <- data.frame(X1 = runif(emptyN, -1, 1), X2 = runif(emptyN, -1, 1))
emptyY <- factor(ifelse(emptyX$X1^2 + emptyX$X2^2 < .5, "a", "c"), levels = c("a", "b", "c"))

model <- sub_dann(emptyX, emptyY, k = 5, neighborhood_size = 40, numDim = 2, device = "cpu")
subDannProbs <- predict(model, emptyX, "prob")

test_that("Unused level still gets a probability column", {
  expect_equal(model$levels, c("a", "b", "c"))
  expect_equal(names(subDannProbs), c(".pred_a", ".pred_b", ".pred_c"))
  expect_true(all(subDannProbs$.pred_b == 0))
  expect_true(all(abs(rowSums(subDannProbs) - 1) < 1e-12))
})

rm(emptyN, emptyX, emptyY, model, subDannProbs)

###############################################
# torchdann: structure and noise dimensions
###############################################
test_that("sub_dann predictions have the right structure", {
  d <- noisy_normals(300, 5)
  m <- sub_dann(d$x, d$y, numDim = 2, device = "cpu")
  cls <- predict(m, d$x)
  prob <- predict(m, d$x, "prob")
  expect_named(cls, ".pred_class")
  expect_named(prob, c(".pred_1", ".pred_2", ".pred_3"))
  expect_equal(rowSums(as.matrix(prob)), rep(1, 300))
  expect_error(predict(m, d$x[, 1:3]))
})

test_that("sub_dann ignores noise dimensions at least as well as dann", {
  tr <- noisy_normals(600, 8)
  te <- noisy_normals(400, 9)
  sub <- sub_dann(tr$x, tr$y, numDim = 2, device = "cpu")
  full <- dann(tr$x, tr$y, device = "cpu")
  acc_sub <- mean(predict(sub, te$x)$.pred_class == te$y)
  acc_full <- mean(predict(full, te$x)$.pred_class == te$y)
  expect_gt(acc_sub, 0.8)
  expect_gte(acc_sub, acc_full - 0.02)
})
