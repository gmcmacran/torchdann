#' @keywords internal
print_fields <- function(x, params) {
  for (p in params) {
    value <- x[[p]]
    if (is.null(value)) value <- "auto"
    cat(p, ":", paste(value, collapse = ", "), "\n")
  }
  invisible(x)
}

#' Print torch_dann model
#'
#' @param x A torch_dann model.
#' @param ... Not used.
#' @return The model, invisibly. Called for the side effect of printing.
#' @export
print.torch_dann <- function(x, ...) {
  print_fields(x, c("k", "neighborhood_size", "epsilon", "levels", "device", "batch_size"))
}

#' Print torch_sub_dann model
#'
#' @param x A torch_sub_dann model.
#' @param ... Not used.
#' @return The model, invisibly. Called for the side effect of printing.
#' @export
print.torch_sub_dann <- function(x, ...) {
  print_fields(x, c(
    "k", "neighborhood_size", "epsilon", "weighted", "sphere", "numDim", "levels",
    "device", "batch_size"
  ))
}
