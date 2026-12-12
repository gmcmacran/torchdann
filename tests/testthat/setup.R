# CRAN checks must not use more than two cores.
if (dann_torch_available()) {
  dann_set_threads(2)
}
