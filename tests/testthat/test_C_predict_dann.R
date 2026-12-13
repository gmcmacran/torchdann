skip_if_no_torch()

library(mlbench, warn.conflicts = FALSE)
library(dplyr, warn.conflicts = FALSE)
library(recipes, warn.conflicts = FALSE)
library(tibble, warn.conflicts = FALSE)

###############################################
# Same results as python version?
###############################################
######################
# Problem 1
######################
xTest <- matrix(0, nrow = 5, ncol = 2)
xTrain <- matrix(0, nrow = 5, ncol = 2)

xTrain[, 1] <- c(1, 2, 3, 4, 5)
xTrain[, 2] <- c(6, 7, 8, 9, 10)
colnames(xTrain) <- c("X1", "X2")
yTrain <- c(rep(1, 2), rep(2, 3))

xTest[, 1] <- c(5, 4, 3, 2, 1)
xTest[, 2] <- c(10, 9, 8, 7, 6)
colnames(xTest) <- c("X1", "X2")

model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

correct <- tibble(.pred_class = factor(x = c(2, 2, 2, 1, 1), levels = c("1", "2")))
test_that("Compare results to python version. Problem #1", {
  expect_equal(dannPreds, correct)
})

rm(xTest, xTrain, yTrain, dannPreds, model)

######################
# Problem 2
######################
xTest <- matrix(0, nrow = 10, ncol = 3)
xTrain <- matrix(0, nrow = 10, ncol = 3)

xTrain[, 1] <- c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5)
xTrain[, 2] <- c(6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
xTrain[, 3] <- c(10, 9, 8, 7, 6, 5, 4, 3, 2, 1)
yTrain <- c(rep(1, 2), rep(2, 2), rep(3, 2), rep(4, 2), rep(5, 2))

xTest[, 1] <- c(1, 2, 3, 4, 5, 1, 2, 3, 4, 5)
xTest[, 2] <- c(7, 7, 8, 8, 10, 10, 12, 12, 14, 14)
xTest[, 3] <- c(10, 9, 8, 7, 6, 5, 4, 3, 2, 1)

colnames(xTrain) <- c("X1", "X2", "X3")
colnames(xTest) <- c("X1", "X2", "X3")

model <- dann(xTrain, yTrain, 1, 4, 1, device = "cpu")
dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

# X3 is an exact linear function of X2 here (X3 == 16 - X2), so the within
# class covariance is rank deficient and the DANN metric collapses onto a
# subspace. The 6th value read 3 while W^(-1/2) was computed as an element-wise
# square root; under the matrix square root of Hastie and Tibshirani equation
# (2) the 6th test point is nearest to training row 4, of class 2, by a clear
# margin rather than by a 17th significant digit tie.
correct <- tibble(.pred_class = factor(c(1, 1, 2, 2, 3, 2, 4, 4, 5, 5), levels = c("1", "2", "3", "4", "5")))
test_that("Compare results to python version. Problem #1", {
  expect_equal(dannPreds, correct)
})

rm(xTest, xTrain, yTrain, model, dannPreds)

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

model <- dann(xTrain, yTrain, device = "cpu")
dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

test_that("Compare predictions to observed #1", {
  expect_true(all(dannPreds == yTest))
})

rm(train, test)
rm(xTrain, yTrain)
rm(xTest, yTest)
rm(model, dannPreds)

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

model <- dann(xTrain, yTrain, 7, 100, 1, device = "cpu")
dannPreds <- predict(model, xTest, "class")

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

# One of the 1000 test points lies 0.42 from its own class centroid while the
# generating sd is 0.1, and is assigned to a neighbouring vertex of the cube.
# Assert accuracy rather than a perfect score so the test is not knife edge.
test_that("Compare predictions to observed #2", {
  expect_true(mean(dannPreds == yTest) >= 0.99)
})

rm(train, test)
rm(xTrain, yTrain)
rm(xTest, yTest)
rm(model, dannPreds)

######################
# Ties give the same prediction every time
######################
# The test point is equally far from all three training points. Which
# neighbor wins follows torch_topk's order, not dann's (distance, class
# frequency, class) key, so the test checks repeatability only.
xTrain <- matrix(c(0, 0, 1), nrow = 3, ncol = 1)

yTrain <- matrix(c(0, 0, 1), nrow = 3, ncol = 1)

colnames(xTrain) <- c("X1")
colnames(yTrain) <- c("Y")

# Splits 0 and 1 evenly.
xTest <- matrix(.5, nrow = 1, ncol = 1)
colnames(xTest) <- c("X1")

model <- dann(xTrain, yTrain, 1, 3, 1, device = "cpu")

test_that("Repeated predictions on a tie agree", {
  first_class <- predict(model, xTest, "class")
  first_prob <- predict(model, xTest, "prob")
  for (i in 1:5) {
    expect_identical(predict(model, xTest, "class"), first_class)
    expect_identical(predict(model, xTest, "prob"), first_prob)
  }
  expect_identical(predict(model, xTest, "class", batch_size = 1), first_class)
})

rm(xTrain, yTrain, xTest)
rm(model)

###############################################
# Confirm class numeric value shifting works as expected
###############################################
######################
# Class
######################
xTest <- matrix(0, nrow = 5, ncol = 2)
xTrain <- matrix(0, nrow = 5, ncol = 2)

xTrain[, 1] <- c(1, 2, 3, 4, 5)
xTrain[, 2] <- c(6, 7, 8, 9, 10)
yTrain <- c(rep(-3, 2), rep(-2, 3))

xTest[, 1] <- c(5, 4, 3, 2, 1)
xTest[, 2] <- c(10, 9, 8, 7, 6)

colnames(xTrain) <- c("X1", "X2")
colnames(xTest) <- c("X1", "X2")

model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest)

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

test_that("Shift logic test #1", {
  expect_true(all(dannPreds == c(-2, -2, -2, -3, -3)))
})

# Repeat with non sequental classes
yTrain <- c(rep(-3, 2), rep(2, 3))
model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest)

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

test_that("Shift logic test #2", {
  expect_true(all(dannPreds == c(2, 2, 2, -3, -3)))
})

# Repeat normal use case. 0 and 1.
yTrain <- c(rep(0, 2), rep(1, 3))
model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest)
test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.factor(dannPreds$.pred_class))
  expect_true(nrow(dannPreds) == nrow(xTest))
})

test_that("Shift logic test #3", {
  expect_true(all(dannPreds == c(1, 1, 1, 0, 0)))
})

######################
# probabilities
######################

yTrain <- c(rep(0, 2), rep(1, 3))
model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest, "prob")

test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.numeric(dannPreds$.pred_0))
  expect_true(is.numeric(dannPreds$.pred_1))
  expect_true(nrow(dannPreds) == nrow(xTest))
  expect_true(ncol(dannPreds) == 2)
  expect_true(all(colnames(dannPreds) == c(".pred_0", ".pred_1")))
})

yTrain <- c(rep(-4, 2), rep(-1, 3))
model <- dann(xTrain, yTrain, 3, 5, 1, device = "cpu")
dannPreds <- predict(model, xTest, "prob")
test_that("Validate structure", {
  expect_true(is_tibble(dannPreds))
  expect_true(is.numeric(dannPreds[[".pred_-4"]]))
  expect_true(is.numeric(dannPreds[[".pred_-1"]]))
  expect_true(nrow(dannPreds) == nrow(xTest))
  expect_true(ncol(dannPreds) == 2)
  expect_true(all(colnames(dannPreds) == c(".pred_-4", ".pred_-1")))
})

rm(xTest, xTrain, yTrain, model, dannPreds)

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

  model <- dann(xTrain, yTrain, k, 15, 1, device = "cpu")
  dannPreds <- predict(model, xTest, "prob")

  test_that("Validate structure", {
    expect_true(is_tibble(dannPreds))
    expect_true(is.numeric(dannPreds$.pred_1))
    expect_true(is.numeric(dannPreds$.pred_2))
    expect_true(nrow(dannPreds) == nrow(xTest))
    expect_true(ncol(dannPreds) == 2)
    expect_true(all(colnames(dannPreds) == c(".pred_1", ".pred_2")))
  })

  test_that("Confirm class probabilities sum to 1", {
    expect_true(all(rowSums(dannPreds) == 1))
  })

  possibleProb <- 0:k / k
  dannPreds <- as.matrix(dannPreds)
  test_that("Confirm class probabilities are divisible by k", {
    expect_true(all(dannPreds %in% possibleProb))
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

model <- dann(train[, 1:2], yTrain, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, train[, 1:2]))
})

model <- dann(Y ~ X1 + X2, train, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, train))
})

model <- dann(xTrain, yTrain, device = "cpu")
test_that("No errors?", {
  expect_no_error(predict(model, xTrain))
})

model <- dann(rec_obj, train, device = "cpu")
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

model <- dann(xTrain, yTrain, 2, 5, 1, device = "cpu")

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
# Metric invariance
###############################################
# Hastie and Tibshirani (1996) section 2.2 states that the metric of equation
# (2) is invariant under nonsingular transformations of the predictors.
# Orthogonal maps also leave Euclidean distances, and therefore the initial
# neighborhood, unchanged, so predictions must come back identical. This fails
# whenever W^(-1/2) is formed element-wise, because an element-wise square root
# discards negative covariances but keeps positive ones.
set.seed(9)
invN <- 300
invX <- cbind(runif(invN, -1, 1), runif(invN, -1, 1), runif(invN, -1, 1))
invY <- as.numeric(invX[, 1]^2 + invX[, 2]^2 < 0.6)

predict_transformed <- function(mat) {
  x <- invX %*% mat
  colnames(x) <- c("X1", "X2", "X3")
  model <- dann(x, invY, k = 5, neighborhood_size = 50, device = "cpu")
  as.character(predict(model, x, "class")$.pred_class)
}

set.seed(4)
invRotation <- qr.Q(qr(matrix(rnorm(9), nrow = 3, ncol = 3)))
invBaseline <- predict_transformed(diag(3))

test_that("Predictions are invariant under orthogonal transformations", {
  expect_equal(predict_transformed(diag(c(1, -1, 1))), invBaseline)
  expect_equal(predict_transformed(diag(3)[, c(2, 1, 3)]), invBaseline)
  expect_equal(predict_transformed(invRotation), invBaseline)
})

rm(invN, invX, invY, predict_transformed, invRotation, invBaseline)

###############################################
# Levels carrying no training rows
###############################################
# A factor keeps its levels through filtering, so a level can reach dann with
# no rows behind it. It still needs a probability column, or the result has
# fewer columns than there are levels.
set.seed(2)
emptyN <- 200
emptyX <- data.frame(X1 = runif(emptyN, -1, 1), X2 = runif(emptyN, -1, 1))
emptyY <- factor(ifelse(emptyX$X1^2 + emptyX$X2^2 < .5, "a", "c"), levels = c("a", "b", "c"))

model <- dann(emptyX, emptyY, k = 5, neighborhood_size = 40, device = "cpu")
dannPreds <- predict(model, emptyX, "class")
dannProbs <- predict(model, emptyX, "prob")

test_that("Unused level still gets a probability column", {
  expect_equal(names(dannProbs), c(".pred_a", ".pred_b", ".pred_c"))
  expect_true(all(dannProbs$.pred_b == 0))
  expect_true(all(abs(rowSums(dannProbs) - 1) < 1e-12))
})

test_that("Unused level does not disturb class predictions", {
  expect_true(all(levels(dannPreds$.pred_class) == c("a", "b", "c")))
  expect_true(all(as.character(dannPreds$.pred_class) %in% c("a", "c")))
  argmax <- c("a", "b", "c")[apply(as.matrix(dannProbs), 1, which.max)]
  expect_true(all(as.character(dannPreds$.pred_class) == argmax))
})

rm(emptyN, emptyX, emptyY, model, dannPreds, dannProbs)

###############################################
# torchdann: tidymodels conventions
###############################################
test_that("predictions follow tidymodels conventions", {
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

test_that("missing values in new_data error clearly", {
  train <- circle_df(100, 9)
  m <- dann(as.matrix(train[, 1:2]), train$Y, device = "cpu")
  test <- as.matrix(train[1:5, 1:2])
  test[2, 1] <- NA
  expect_error(predict(m, test), "missing values")
})

test_that("zero row new_data returns zero rows", {
  train <- circle_df(100, 10)
  m <- dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(nrow(predict(m, train[0, ])), 0)
  expect_equal(nrow(predict(m, train[0, ], "prob")), 0)
})
