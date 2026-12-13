######################
# Circle data with 2 related variables and 5 unrelated variables
######################
set.seed(1)
train <- mlbench::mlbench.circle(500, 2) |>
  tibble::as_tibble()
colnames(train)[1:3] <- c("X1", "X2", "Y")

# Add 5 unrelated variables
train <- train |>
  dplyr::mutate(
    U1 = runif(500, -1, 1),
    U2 = runif(500, -1, 1),
    U3 = runif(500, -1, 1),
    U4 = runif(500, -1, 1),
    U5 = runif(500, -1, 1)
  )

rec_obj <- recipes::recipe(Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5, data = train)

xTrain <- train |>
  dplyr::select(X1, X2, U1, U2, U3, U4, U5) |>
  as.matrix()

yTrain <- train |>
  dplyr::pull(Y) |>
  as.numeric() |>
  as.vector()

###############################################
# Every interface works
###############################################
test_that("every interface works", {
  expect_no_error(graph_eigenvalues(train[, 1:2], yTrain))
  expect_no_error(graph_eigenvalues(Y ~ X1 + X2, train))
  expect_no_error(graph_eigenvalues(xTrain, yTrain))
  expect_no_error(graph_eigenvalues(rec_obj, train))
})

test_that("the result is a ggplot of every eigenvalue", {
  graph <- graph_eigenvalues(xTrain, yTrain, 50, FALSE, "classical")
  expect_s3_class(graph, "ggplot")
  expect_equal(graph$data$order, seq_len(ncol(xTrain)))
})

test_that("the plot is labelled", {
  graph <- graph_eigenvalues(xTrain, yTrain, 50, FALSE, "classical")
  expect_identical(graph$labels$x, "Rank Order")
  expect_identical(graph$labels$y, "Eigenvalues")
})

###############################################
# Eigenvalue values
###############################################
# sphere = "classical" is deterministic, so these need no seed.
test_that("eigenvalues are non-negative and in decreasing order", {
  for (weighted in c(FALSE, TRUE)) {
    ev <- graph_eigenvalues(xTrain, yTrain, 50, weighted, "classical")$data$eigenValues
    expect_true(all(ev >= 0), label = paste("weighted =", weighted))
    expect_false(is.unsorted(rev(ev)), label = paste("weighted =", weighted))
  }
})

test_that("the two informative directions stand out", {
  # Only X1 and X2 relate to Y, so 2 eigenvalues should be large and 5 small.
  # Observed ratio is about 6.5.
  for (weighted in c(FALSE, TRUE)) {
    ev <- graph_eigenvalues(xTrain, yTrain, 50, weighted, "classical")$data$eigenValues
    expect_gt(min(ev[1:2]) / max(ev[3:7]), 3, label = paste("weighted =", weighted))
  }
})

test_that("every interface gives the same eigenvalues", {
  ev <- function(graph) graph$data$eigenValues
  expected <- ev(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "classical"))
  predictors <- train[, c("X1", "X2", "U1", "U2", "U3", "U4", "U5")]
  expect_equal(ev(graph_eigenvalues(predictors, yTrain, 50, FALSE, "classical")), expected)
  expect_equal(
    ev(graph_eigenvalues(Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5, train, 50, FALSE, "classical")),
    expected
  )
  expect_equal(ev(graph_eigenvalues(rec_obj, train, 50, FALSE, "classical")), expected)
})

test_that("an unsupported input errors", {
  expect_error(graph_eigenvalues(list(1, 2)), "not defined for a 'list'")
})

###############################################
# All legitimate values of weighted and sphere work
###############################################
test_that("every weighted value works", {
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "mcd"))
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, TRUE, "mcd"))
})

test_that("every sphere value works", {
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "mve"))
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "mcd"))
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "classical"))
  expect_no_error(graph_eigenvalues(xTrain, yTrain, 50, FALSE, "none"))
})

###############################################
# The graph shows sub_dann's subspace
###############################################
test_that("the eigenvalues are the ones sub_dann uses", {
  skip_if_no_torch()
  set.seed(2)
  graph <- graph_eigenvalues(Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5, train)
  set.seed(2)
  model <- sub_dann(Y ~ X1 + X2 + U1 + U2 + U3 + U4 + U5, train, device = "cpu")

  expect_equal(graph$data$eigenValues, model$subspace$ev)
})

###############################################
# Default values match
###############################################
test_that("defaults match sub_dann", {
  for (arg in c("neighborhood_size", "weighted", "sphere")) {
    expect_identical(formals(graph_eigenvalues)[[arg]], formals(sub_dann)[[arg]], label = arg)
  }
})

test_that("defaults match across methods", {
  for (cls in c("default", "data.frame", "matrix", "formula", "recipe")) {
    method <- get(paste0("graph_eigenvalues.", cls))
    for (arg in c("weighted", "sphere")) {
      expect_identical(formals(method)[[arg]], formals(graph_eigenvalues)[[arg]], label = paste(cls, arg))
    }
  }
  for (cls in c("default", "data.frame", "matrix")) {
    method <- get(paste0("graph_eigenvalues.", cls))
    expect_identical(
      formals(method)$neighborhood_size, formals(graph_eigenvalues)$neighborhood_size,
      label = cls
    )
  }
  expect_identical(
    formals(graph_eigenvalues.formula)$neighborhood_size, formals(graph_eigenvalues.recipe)$neighborhood_size
  )
})

###############################################
# Input checking
###############################################
#######
# Data checks
#######
test_that("nonnumeric inputs error", {
  chars <- matrix("A", nrow = 5, ncol = 2)
  colnames(chars) <- c("X1", "X2")
  expect_error(graph_eigenvalues(chars, yTrain, 50, FALSE, "mcd"))
  expect_error(graph_eigenvalues(xTrain, chars, 50, FALSE, "mcd"))
})

test_that("missing values error", {
  missingValues <- yTrain
  missingValues[1] <- NA
  expect_error(graph_eigenvalues(missingValues, yTrain, 50, FALSE, "mcd"))
  expect_error(graph_eigenvalues(xTrain, missingValues, 50, FALSE, "mcd"))
  expect_error(graph_eigenvalues_base(xTrain, missingValues, 50), "NA values")
})

test_that("non-finite predictors error", {
  for (value in c(Inf, -Inf, NaN)) {
    bad <- xTrain
    bad[1, 1] <- value
    # sphere = "none" skips fpc's own finite check.
    for (sphere in c("classical", "none")) {
      expect_error(
        graph_eigenvalues(bad, yTrain, 50, FALSE, sphere), "Inf",
        label = paste(format(value), sphere)
      )
    }
  }
})

test_that("different numbers of rows error", {
  expect_error(graph_eigenvalues(xTrain[-1, ], yTrain))
  expect_error(graph_eigenvalues(xTrain, yTrain[-1]))
  expect_error(graph_eigenvalues_base(xTrain, yTrain[-1], 50), "should match")
})

test_that("no rows error", {
  expect_error(graph_eigenvalues(xTrain[0, ], yTrain[0]))
})

#######
# Non-data checks
#######
test_that("neighborhood_size is checked", {
  expect_error(graph_eigenvalues(xTrain, yTrain, c(2, 3), FALSE, "mcd"), "length 1")
  expect_error(graph_eigenvalues(xTrain, yTrain, "3", FALSE, "mcd"), "numeric")
  expect_error(graph_eigenvalues(xTrain, yTrain, 100000, FALSE, "mcd"), "at most")
  expect_error(graph_eigenvalues(xTrain, yTrain, 0, FALSE, "mcd"), "at least 2")
})

test_that("weighted is checked", {
  expect_error(graph_eigenvalues(xTrain, yTrain, 3, c(TRUE, FALSE), "mcd"), "weighted")
  expect_error(graph_eigenvalues(xTrain, yTrain, 3, "FALSE", "mcd"), "weighted")
})

test_that("sphere is checked", {
  expect_error(graph_eigenvalues(xTrain, yTrain, 3, FALSE, c("mcd", "mcd")), "sphere")
  expect_error(graph_eigenvalues(xTrain, yTrain, 3, FALSE, FALSE), "sphere")
  expect_error(graph_eigenvalues(xTrain, yTrain, 3, FALSE, "foo"), "sphere")
})

test_that("extra arguments error", {
  expect_error(graph_eigenvalues(xTrain, yTrain, foo = 1))
})
