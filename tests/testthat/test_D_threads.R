test_that("thread count can be set and restored", {
  skip_if_no_torch()
  start <- dann_get_threads()
  on.exit(dann_set_threads(start))

  previous <- dann_set_threads(1)
  expect_equal(previous, start)
  expect_equal(dann_get_threads(), 1)

  dann_set_threads(NULL)
  expect_gte(dann_get_threads(), 1)
})

test_that("bad thread counts error", {
  skip_if_no_torch()
  expect_error(dann_set_threads(0), "at least 1")
  expect_error(dann_set_threads(1.5), "whole number")
  expect_error(dann_set_threads(c(1, 2)), "length 1")
  expect_error(dann_set_threads("a"), "numeric")
  expect_error(dann_set_threads(NA_real_), "finite")
})
