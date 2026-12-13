# Ported from the dann package's test_G_threads.R. torchdann sets torch's
# thread pool, so dann's OpenMP-only tests (dann_has_openmp() and clamping
# above the available thread count) have no counterpart here.
skip_if_no_torch()

###############################################
# Setting and reading the thread count
###############################################
# setup.R caps the suite at 2 threads. Each test here puts back whatever it
# found so the rest of the suite is unaffected. No test asks for more than 2.
#
# Tests that change the count skip on macOS: there torch keeps its count once
# parallel work has run, and dann_set_threads() only warns.

test_that("setup.R caps the suite at two threads", {
  expect_equal(dann_get_threads(), 2)
})

test_that("dann_get_threads reports the current setting", {
  skip_on_os("mac")
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  expect_equal(dann_get_threads(), 1)
})

test_that("dann_set_threads returns the previous setting", {
  skip_on_os("mac")
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  expect_equal(dann_set_threads(2), 1)
  expect_equal(dann_get_threads(), 2)
})

test_that("NULL restores the default", {
  skip_on_os("mac")
  previous <- dann_set_threads(1)
  on.exit(dann_set_threads(previous))

  # The default is whatever torch used before torchdann first changed it, so
  # all that can be asserted portably is that it is a positive whole number.
  expect_equal(dann_set_threads(NULL), 1)
  expect_true(dann_get_threads() >= 1)
})

test_that("the previous setting round trips through NULL", {
  skip_on_os("mac")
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
  before <- dann_get_threads()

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
  expect_equal(dann_get_threads(), before)
})

###############################################
# A request torch ignores
###############################################
test_that("dann_set_threads warns when torch keeps its count", {
  # Stands in for macOS, where torch ignores the request once parallel work
  # has run.
  local_mocked_bindings(torch_set_num_threads = function(...) NULL, .package = "torch")
  before <- dann_get_threads()

  expect_warning(previous <- dann_set_threads(before + 1), "did not change")
  expect_equal(previous, before)
  expect_equal(dann_get_threads(), before)
  expect_no_warning(dann_set_threads(before))
})

test_that("state survives a rejected call", {
  skip_on_os("mac")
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
  skip_on_os("mac")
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
