# Ported from the dann package's test_G_threads.R. torchdann sets torch's
# thread pool, so dann's OpenMP-only tests (dann_has_openmp() and clamping
# above the available thread count) have no counterpart here.
skip_if_no_torch()

###############################################
# Setting and reading the thread count
###############################################
# setup.R caps the suite at 2 threads. Each test here puts back whatever it
# found so the rest of the suite is unaffected. No test asks for more than 2.

test_that("setup.R caps the suite at two threads", {
  expect_equal(dann_get_threads(), 2)
})

test_that("dann_get_threads reports the current setting", {
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  expect_equal(dann_get_threads(), 1)
})

test_that("dann_set_threads returns the previous setting", {
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  expect_equal(dann_set_threads(2), 1)
  expect_equal(dann_get_threads(), 2)
})

test_that("NULL restores the default", {
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  # The default is whatever torch used before torchdann first changed it, so
  # all that can be asserted portably is that it is a positive whole number.
  expect_equal(dann_set_threads(NULL), 1)
  expect_true(dann_get_threads() >= 1)
})

test_that("the previous setting round trips through NULL", {
  start <- dann_get_threads()
  on.exit(dann_set_threads(start))

  dann_set_threads(NULL)
  default <- dann_get_threads()
  previous <- dann_set_threads(2)

  # torch always reports a count, so the previous value is the default rather
  # than NULL.
  expect_equal(previous, default)
  expect_equal(dann_get_threads(), 2)
})

###############################################
# Bad input
###############################################
test_that("bad input is rejected", {
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  expect_error(dann_set_threads(c(1, 2)), "length 1")
  expect_error(dann_set_threads("2"), "numeric")
  expect_error(dann_set_threads(NA), "numeric")
  expect_error(dann_set_threads(NA_real_), "finite")
  expect_error(dann_set_threads(2.5), "whole number")
  expect_error(dann_set_threads(0), "at least 1")
  expect_error(dann_set_threads(-1), "at least 1")
  expect_error(dann_set_threads(NaN), "finite")
  expect_error(dann_set_threads(Inf), "finite")
  expect_error(dann_set_threads(-Inf), "finite")

  # A rejected call leaves the setting alone.
  expect_equal(dann_get_threads(), 1)
})

test_that("state survives a rejected call", {
  previous <- dann_set_threads(2)
  on.exit(dann_set_threads(previous))

  expect_error(dann_set_threads(Inf))

  expect_equal(dann_set_threads(1), 2)
  expect_equal(dann_get_threads(), 1)
})

###############################################
# Predictions do not depend on the thread count
###############################################
test_that("thread count does not change predictions", {
  set.seed(1)
  train <- mlbench::mlbench.circle(300, 2) |>
    tibble::as_tibble()
  colnames(train) <- c("X1", "X2", "Y")

  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  model <- dann(Y ~ X1 + X2, train, device = "cpu")
  serial <- predict(model, train, "class")

  dann_set_threads(2)
  parallel <- predict(model, train, "class")

  expect_equal(serial, parallel)
})
