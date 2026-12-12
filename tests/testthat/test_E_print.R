# Ported from the dann package's test_F_print.R. These tests check torchdann's
# results on their own; nothing here calls dann. Every fit runs on the CPU, and
# setup.R limits torch to two threads, per CRAN policy.
skip_if_no_torch()

library(mlbench, warn.conflicts = FALSE)

###############################################
# Make data
###############################################

set.seed(1)
train <- mlbench.2dnormals(1000, cl = 2, r = sqrt(2), sd = .2) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "Y")

###############################################
# Test dann's print
###############################################
model <- dann(Y ~ X1 + X2, train, device = "cpu")
test_that("works for one sample.", {
  expect_output(print(model))
})

###############################################
# Test sub_dann's print
###############################################
model <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
test_that("works for one sample.", {
  expect_output(print(model))
})

###############################################
# torchdann: printed fields
###############################################
test_that("dann print shows parameters", {
  train <- circle_df(100, 5)
  m <- dann(Y ~ X1 + X2, train, k = 3, device = "cpu")
  expect_output(print(m), "k : 3")
  expect_output(print(m), "device : cpu")
  expect_output(print(m), "batch_size : auto")
})

test_that("sub_dann print shows parameters", {
  d <- noisy_normals(150, 4)
  m <- sub_dann(d$x, d$y, numDim = 2, device = "cpu")
  expect_output(print(m), "numDim : 2")
  expect_output(print(m), "sphere : mcd")
})
