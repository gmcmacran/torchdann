# Programmatic comparison between torchdann and the dann package. torchdann
# keeps dann's function names, argument names, argument order and defaults so
# the tidydann engines can call either one. These tests fail when the two
# drift apart. An intended difference belongs in one of the lists below.
#
# Every call into dann goes through dann_ref() (helper-torch.R). A plain
# dann::dann() from test code dispatches to torchdann's methods.
skip_if_not_installed("dann")

dann_ns <- asNamespace("dann")
torch_ns <- asNamespace("torchdann")

is_fun <- function(ns) {
  nms <- ls(ns, all.names = FALSE)
  nms[vapply(nms, function(n) is.function(get(n, envir = ns)), logical(1))]
}

# dann functions torchdann deliberately does not have.
not_ported <- c(
  # OpenMP has no torch counterpart; see dann_torch_available().
  "dann_has_openmp",
  # dann's C++ prediction loop and its R wrappers, replaced by dann_votes_torch().
  "dann_predict_base", "dann_predict_class", "dann_predict_prob",
  "sub_dann_predict_base", "sub_dann_predict_class", "sub_dann_predict_prob",
  "predict_sub_dann_bridge"
)

# S3 methods are renamed with the class: dann -> torch_dann.
renamed <- c(
  predict.dann = "predict.torch_dann", predict.sub_dann = "predict.torch_sub_dann",
  print.dann = "print.torch_dann", print.sub_dann = "print.torch_sub_dann"
)

# Arguments torchdann adds to dann's.
torch_args <- c("device", "batch_size")

compare_formals <- function(dann_fun, torch_fun) {
  d <- formals(get(dann_fun, envir = dann_ns))
  t <- formals(get(torch_fun, envir = torch_ns))
  label <- paste(dann_fun, "vs", torch_fun)

  # Same arguments in the same order, apart from torchdann's additions.
  testthat::expect_equal(setdiff(names(t), torch_args), names(d), label = label)
  testthat::expect_true(all(setdiff(names(t), names(d)) %in% torch_args), label = label)

  # Same default for every shared argument.
  for (arg in names(d)) {
    testthat::expect_identical(t[[arg]], d[[arg]], label = paste(label, "argument", arg))
  }
}

###############################################
# Function names
###############################################
test_that("every dann function has a same-named torchdann function", {
  dann_funs <- is_fun(dann_ns)
  # Drop the wrappers around dann's compiled code.
  dann_funs <- dann_funs[!endsWith(dann_funs, "_C")]
  expected <- setdiff(dann_funs, c(not_ported, names(renamed)))
  expect_equal(setdiff(expected, is_fun(torch_ns)), character(0))
  expect_true(all(renamed %in% is_fun(torch_ns)))
})

test_that("exports match dann's", {
  dann_exports <- getNamespaceExports("dann")
  torch_exports <- getNamespaceExports("torchdann")
  expect_setequal(
    torch_exports,
    c(setdiff(dann_exports, "dann_has_openmp"), "dann_torch_available")
  )
})

test_that("dann, sub_dann and graph_eigenvalues have the same S3 methods", {
  for (generic in c("dann", "sub_dann", "graph_eigenvalues")) {
    classes <- c("data.frame", "default", "formula", "matrix", "recipe")
    for (cls in classes) {
      expect_true(is.function(utils::getS3method(generic, cls, envir = dann_ns)), label = paste(generic, cls, "dann"))
      expect_true(is.function(utils::getS3method(generic, cls, envir = torch_ns)), label = paste(generic, cls, "torchdann"))
    }
  }
})

###############################################
# Argument names, order and defaults
###############################################
test_that("fitting functions have dann's arguments and defaults", {
  for (generic in c("dann", "sub_dann")) {
    compare_formals(generic, generic)
    for (cls in c("data.frame", "default", "formula", "matrix", "recipe")) {
      fn <- paste(generic, cls, sep = ".")
      compare_formals(fn, fn)
    }
  }
})

test_that("graph_eigenvalues has dann's arguments and defaults", {
  compare_formals("graph_eigenvalues", "graph_eigenvalues")
  for (cls in c("data.frame", "default", "formula", "matrix", "recipe")) {
    fn <- paste("graph_eigenvalues", cls, sep = ".")
    compare_formals(fn, fn)
  }
  compare_formals("graph_eigenvalues_base", "graph_eigenvalues_base")
  compare_formals("graph_eigenvalues_bridge", "graph_eigenvalues_bridge")
})

test_that("predict and print have dann's arguments and defaults", {
  for (fn in names(renamed)) {
    compare_formals(fn, renamed[[fn]])
  }
})

test_that("thread functions have dann's arguments and defaults", {
  compare_formals("dann_set_threads", "dann_set_threads")
  compare_formals("dann_get_threads", "dann_get_threads")
})

test_that("internal pipeline functions keep dann's argument names", {
  # The fit pipeline mirrors dann's: same functions, dann's arguments, plus the
  # torch ones where the model stores them.
  for (fn in c("fix_dann_params", "fix_sub_dann_params", "dann_impl", "sub_dann_impl")) {
    compare_formals(fn, fn)
  }
})

###############################################
# Fitted models
###############################################
set.seed(1)
train <- mlbench::mlbench.circle(200, 2) |>
  tibble::as_tibble()
colnames(train) <- c("X1", "X2", "Y")

test_that("model classes are dann's with a torch_ prefix", {
  d <- dann_ref("dann", Y ~ X1 + X2, train)
  t <- dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(class(t)[1], paste0("torch_", class(d)[1]))
  expect_equal(class(t)[-1], class(d)[-1])

  set.seed(2)
  d <- dann_ref("sub_dann", Y ~ X1 + X2, train)
  set.seed(2)
  t <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(class(t)[1], paste0("torch_", class(d)[1]))
  expect_equal(class(t)[-1], class(d)[-1])
})

test_that("models hold dann's fields plus the torch ones", {
  d <- dann_ref("dann", Y ~ X1 + X2, train)
  t <- dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(setdiff(names(t), torch_args), names(d))

  set.seed(2)
  d <- dann_ref("sub_dann", Y ~ X1 + X2, train)
  set.seed(2)
  t <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
  expect_equal(setdiff(names(t), torch_args), names(d))
  expect_equal(names(t$subspace), names(d$subspace))
})

test_that("predictions have dann's columns and types", {
  skip_if_no_torch()
  d <- dann_ref("dann", Y ~ X1 + X2, train)
  t <- dann(Y ~ X1 + X2, train, device = "cpu")
  for (type in c("class", "prob")) {
    pd <- predict(d, train, type)
    pt <- predict(t, train, type)
    expect_equal(class(pt), class(pd), label = type)
    expect_equal(names(pt), names(pd), label = type)
    expect_equal(vapply(pt, class, character(1)), vapply(pd, class, character(1)), label = type)
  }
  expect_equal(levels(predict(t, train)$.pred_class), levels(predict(d, train)$.pred_class))
})

###############################################
# Messages and errors
###############################################
messages_of <- function(expr) {
  out <- character(0)
  withCallingHandlers(
    tryCatch(expr, error = function(e) NULL),
    message = function(m) {
      out <<- c(out, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
  )
  out
}

test_that("parameter clamping gives dann's messages", {
  cases <- list(
    list(k = 0, neighborhood_size = 5),
    list(k = 500, neighborhood_size = 5),
    list(k = "3", neighborhood_size = 100),
    list(neighborhood_size = 1000),
    list(neighborhood_size = 0),
    list(epsilon = -1)
  )
  for (args in cases) {
    label <- paste(names(args), args, collapse = ", ")
    d <- messages_of(do.call(dann_ref, c(list("dann", Y ~ X1 + X2, train), args)))
    t <- messages_of(do.call(dann, c(list(Y ~ X1 + X2, train, device = "cpu"), args)))
    expect_equal(t, d, label = label)
  }

  for (args in list(list(numDim = 0), list(numDim = 50))) {
    label <- paste(names(args), args)
    set.seed(3)
    d <- messages_of(do.call(dann_ref, c(list("sub_dann", Y ~ X1 + X2, train), args)))
    set.seed(3)
    t <- messages_of(do.call(sub_dann, c(list(Y ~ X1 + X2, train, device = "cpu"), args)))
    expect_equal(t, d, label = label)
  }
})

test_that("both packages reject the same bad input", {
  bad <- list(
    list(epsilon = "1"),
    list(epsilonn = 1),
    list(k = c(1, 2))
  )
  for (args in bad) {
    label <- paste(names(args), collapse = ", ")
    expect_error(do.call(dann_ref, c(list("dann", Y ~ X1 + X2, train), args)), label = paste("dann", label))
    expect_error(do.call(dann, c(list(Y ~ X1 + X2, train, device = "cpu"), args)), label = paste("torchdann", label))
  }
  for (args in list(list(sphere = "foo"), list(weighted = "TRUE"), list(numDim = "2"))) {
    label <- names(args)
    expect_error(do.call(dann_ref, c(list("sub_dann", Y ~ X1 + X2, train), args)), label = paste("dann", label))
    expect_error(do.call(sub_dann, c(list(Y ~ X1 + X2, train, device = "cpu"), args)), label = paste("torchdann", label))
  }
})

test_that("both packages reject the same bad data", {
  x <- as.matrix(train[, c("X1", "X2")])
  y <- as.numeric(train$Y)
  na_x <- x
  na_x[1, 1] <- NA
  na_y <- y
  na_y[1] <- NA
  chars <- matrix("A", nrow(x), 2, dimnames = list(NULL, c("X1", "X2")))
  bad <- list(
    "non-numeric predictors" = list(chars, y),
    "NA predictor" = list(na_x, y),
    "NA outcome" = list(x, na_y),
    "short predictors" = list(x[-1, ], y),
    "short outcome" = list(x, y[-1]),
    "no rows" = list(x[0, ], y[0])
  )
  for (label in names(bad)) {
    for (fun in c("dann", "sub_dann")) {
      args <- bad[[label]]
      expect_error(suppressMessages(do.call(dann_ref, c(list(fun), args))), label = paste("dann", fun, label))
      expect_error(
        suppressMessages(do.call(fun, c(args, device = "cpu"))),
        label = paste("torchdann", fun, label)
      )
    }
  }
})

test_that("torchdann is stricter than dann on non-finite predictors", {
  x <- as.matrix(train[, c("X1", "X2")])
  x[1, 1] <- Inf
  y <- as.numeric(train$Y)
  expect_no_error(dann_ref("dann", x, y))
  expect_error(dann(x, y, device = "cpu"), "Inf")
})

test_that("predicting on 0 rows: dann errors, torchdann returns 0 rows", {
  skip_if_no_torch()
  d <- dann_ref("dann", Y ~ X1 + X2, train)
  t <- dann(Y ~ X1 + X2, train, device = "cpu")
  empty <- train[0, c("X1", "X2")]
  expect_error(predict(d, as.matrix(empty)))
  expect_equal(nrow(predict(t, as.matrix(empty))), 0)
})

test_that("ties: dann prefers the most common class, torchdann follows row order", {
  skip_if_no_torch()
  # The test point is equally far from all three training points; with k = 1
  # one of them decides. dann picks class 0 (the most common) in any row
  # order. torchdann takes torch_topk's pick, which follows row order.
  xTest <- matrix(0.5, 1, 1, dimnames = list(NULL, "X1"))
  for (rows in list(c(1, 2, 3), c(3, 1, 2))) {
    xTrain <- matrix(c(0, 0, 1)[rows], 3, 1, dimnames = list(NULL, "X1"))
    yTrain <- c(0, 0, 1)[rows]
    d <- dann_ref("dann", xTrain, yTrain, 1, 3, 1)
    expect_equal(as.character(predict(d, xTest)$.pred_class), "0")
  }
  t1 <- dann(matrix(c(0, 0, 1), 3, 1, dimnames = list(NULL, "X1")), c(0, 0, 1), 1, 3, 1, device = "cpu")
  t2 <- dann(matrix(c(1, 0, 0), 3, 1, dimnames = list(NULL, "X1")), c(1, 0, 0), 1, 3, 1, device = "cpu")
  expect_equal(as.character(predict(t1, xTest)$.pred_class), "0")
  expect_equal(as.character(predict(t2, xTest)$.pred_class), "1")
})

###############################################
# Results
###############################################
# torchdann mixes float32 and float64, so it matches dann up to rounding:
# at least 99.9% of rows with class probabilities within 1e-4.
test_that("matches dann up to rounding on data without ties", {
  skip_if_no_torch()
  for (cfg in list(c(n = 400, p = 2, C = 2), c(n = 500, p = 5, C = 3), c(n = 300, p = 10, C = 4))) {
    d <- make_blobs(cfg[["n"]] + 200, cfg[["p"]], cfg[["C"]], seed = cfg[["p"]])
    tr <- seq_len(cfg[["n"]])
    te <- setdiff(seq_len(nrow(d$x)), tr)

    fd <- dann(d$x[tr, ], d$y[tr], k = 7, neighborhood_size = 60, device = "cpu")
    dd <- dann_ref("dann", d$x[tr, ], d$y[tr], k = 7, neighborhood_size = 60)

    expect_gte(mean(predict(fd, d$x[te, ])$.pred_class == predict(dd, d$x[te, ])$.pred_class), 0.999)
    expect_gte(prob_match_share(predict(fd, d$x[te, ], "prob"), predict(dd, d$x[te, ], "prob")), 0.999)
  }
})

test_that("accuracy matches dann on mlbench problems", {
  skip_if_no_torch()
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
    dd <- dann_ref("dann", tr$x, tr$classes)
    acc_f <- mean(predict(fd, te$x)$.pred_class == te$classes)
    acc_d <- mean(predict(dd, te$x)$.pred_class == te$classes)
    expect_lt(abs(acc_f - acc_d), 0.02, label = nm)
  }
})

test_that("rank-deficient neighborhoods match dann", {
  skip_if_no_torch()
  # P = 50 with a neighborhood of 50: W is rank deficient. Computing
  # everything in float32 agreed with dann on only 76% of rows here.
  d <- make_blobs(2300, 50, 3, seed = 29)
  tr <- 1:2000
  te <- 2001:2300
  dd <- dann_ref("dann", d$x[tr, ], d$y[tr], k = 5, neighborhood_size = 50)
  ref <- predict(dd, d$x[te, ])

  m <- dann(d$x[tr, ], d$y[tr], k = 5, neighborhood_size = 50, device = "cpu")
  expect_equal(predict(m, d$x[te, ]), ref)

  skip_on_cran()
  skip_if_not(torch::cuda_is_available(), "CUDA is not available")
  expect_equal(predict(m, d$x[te, ], device = "cuda"), ref)
})

test_that("matches dann at the default neighborhood size", {
  skip_if_no_torch()
  for (p in c(10, 50)) {
    d <- make_blobs(3000, p, 3, seed = 32 + p)
    tr <- 1:2500
    te <- 2501:3000
    ref <- predict(dann_ref("dann", d$x[tr, ], d$y[tr]), d$x[te, ])$.pred_class
    m <- dann(d$x[tr, ], d$y[tr], device = "cpu")
    agree <- mean(predict(m, d$x[te, ])$.pred_class == ref)
    expect_gte(agree, 0.999, label = paste("P =", p))
  }
})

test_that("sub_dann matches dann::sub_dann", {
  skip_if_no_torch()
  tr <- noisy_normals(500, 6)
  te <- noisy_normals(300, 7)
  for (nd in c(1, 2, 6)) {
    # sphere = "mcd" samples at random, so fit both from the same seed.
    set.seed(100 + nd)
    fm <- sub_dann(tr$x, tr$y, numDim = nd, device = "cpu")
    set.seed(100 + nd)
    dm <- suppressMessages(dann_ref("sub_dann", tr$x, tr$y, numDim = nd))
    label <- paste("numDim", nd)
    # Both packages compute the subspace with fpc::ncoord(), so it is identical.
    expect_equal(fm$subspace, dm$subspace, label = label)
    agree <- mean(predict(fm, te$x)$.pred_class == predict(dm, te$x)$.pred_class)
    expect_gte(agree, 0.999, label = label)
    expect_gte(prob_match_share(predict(fm, te$x, "prob"), predict(dm, te$x, "prob")), 0.999, label = label)
  }
})

test_that("graph_eigenvalues matches dann::graph_eigenvalues", {
  tr <- noisy_normals(500, 6)
  for (sphere in c("mcd", "classical")) {
    for (weighted in c(FALSE, TRUE)) {
      # sphere = "mcd" samples at random, so draw both graphs from the same seed.
      set.seed(3)
      t <- graph_eigenvalues(tr$x, tr$y, weighted = weighted, sphere = sphere)
      set.seed(3)
      d <- dann_ref("graph_eigenvalues", tr$x, tr$y, weighted = weighted, sphere = sphere)
      label <- paste(sphere, weighted)
      expect_equal(t$data$order, as.integer(d$data$order), label = label)
      expect_equal(t$data$eigenValues, d$data$eigenValues, label = label)
      expect_equal(t$labels$x, d$labels$x, label = label)
      expect_equal(t$labels$y, d$labels$y, label = label)
    }
  }
})
