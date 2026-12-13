#' @keywords internal
print_fields <- function(x, params) {
  for (p in params) {
    value <- x[[p]]
    if (is.null(value)) value <- "auto"
    cat(p, ":", paste(value, collapse = ", "), "\n")
  }
  invisible(x)
}

#' Print a torch_dann Model
#'
#' @param x A `torch_dann` model.
#' @param ... Not used.
#' @return The model, invisibly. Called for the side effect of printing.
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'
#'   model <- dann(Y ~ X1 + X2, train, device = "cpu")
#'   print(model)
#' }
#' }
#' @export
print.torch_dann <- function(x, ...) {
  print_fields(x, c("k", "neighborhood_size", "epsilon", "levels", "device", "batch_size"))
}

#' Print a torch_sub_dann Model
#'
#' @param x A `torch_sub_dann` model.
#' @param ... Not used.
#' @return The model, invisibly. Called for the side effect of printing.
#' @examples
#' \donttest{
#' if (dann_torch_available()) {
#'   library(torchdann)
#'   library(mlbench)
#'   library(dplyr)
#'
#'   dann_set_threads(2) # CRAN thread limit
#'
#'   set.seed(1)
#'   train <- mlbench.circle(300, 2) |>
#'     tibble::as_tibble()
#'   colnames(train) <- c("X1", "X2", "Y")
#'
#'   model <- sub_dann(Y ~ X1 + X2, train, device = "cpu")
#'   print(model)
#' }
#' }
#' @export
print.torch_sub_dann <- function(x, ...) {
  print_fields(x, c(
    "k", "neighborhood_size", "epsilon", "weighted", "sphere", "numDim", "levels",
    "device", "batch_size"
  ))
}
