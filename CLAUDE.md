# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`torchdann` is a torch port of the sibling `dann` package (`../dann`): Discriminant Adaptive Nearest Neighbor classification from Hastie and Tibshirani (1996). It exports `dann()`, `sub_dann()`, their `predict()` and `print()` methods, `graph_eigenvalues()`, `dann_set_threads()`, `dann_get_threads()`, and `dann_torch_available()`. A later step will register it as an engine in `../tidydann`, so model argument names and defaults deliberately match `dann::dann()` and `dann::sub_dann()`.

## Commands

```r
devtools::document()                 # regenerate NAMESPACE and man/
devtools::test()                     # all tests (torch tests skip without LibTorch)
devtools::test(filter = "kernel")    # one file
devtools::check()                    # --as-cran: torch tests skip on this machine (see below)
devtools::check(cran = FALSE)        # runs the torch tests inside the check
lintr::lint_package()                # install first (R CMD INSTALL .) or object_usage_linter reports false positives
Rscript bench/benchmark.R            # dann vs torchdann CPU/CUDA timing + agreement
```

CI (`.github/workflows/`, adapted from `dann`) runs R CMD check, test coverage, and test-on-commit workflows. They install CPU LibTorch through `.github/actions/install-libtorch`, which caches successful installations by operating system, architecture, and torch version. The installation step uses `continue-on-error`; if it fails, torch-dependent tests skip. CI runners have no GPU, so CUDA tests always skip. On macOS, torch cannot change its thread count after parallel work begins, so tests that change it also skip. Style checks use `styler::style_pkg(dry = "fail")`; run `styler::style_pkg()` locally. Third-party actions are pinned to full commit SHAs with a version comment (`uses: owner/repo@<sha> # vX.Y.Z`); `.github/dependabot.yml` updates them weekly in one grouped PR. Pin any new action the same way. Check workflow changes with `actionlint` from `~/.local/bin`. Coverage requires the `CODECOV_TOKEN` repository secret.

Torch setup on this machine: `torch` 0.17 with the CUDA 12.8 LibTorch, plus the `cuda12.8` R package from `https://mlverse.r-universe.dev`, which provides `libcudart.so.12`. Without it, LibTorch fails to load.

Under `--as-cran` (RStudio's Check button, plain `devtools::check()`), R CMD check runs the tests with a library holding only torchdann's declared dependencies. `cuda12.8` isn't one (it isn't on CRAN, so it must not be added to DESCRIPTION), so torch warns "libcudart.so.12: cannot open shared object file" and every torch test skips. That is expected. Use `devtools::check(cran = FALSE)` or `devtools::test()` to run them. Every test that predicts with a torchdann model needs `skip_if_no_torch()`, or it errors in that setup.

## Tests

Two groups:

- `test_A` through `test_H`: correctness. A–F mirror `dann`'s tests, with `device = "cpu"` added to every fit: A–D cover `dann()`, `sub_dann()`, and their prediction methods; E covers `graph_eigenvalues()`; and F covers printing. G adapts `dann`'s thread tests to torch, and H covers `torchdann`'s kernel internals. These tests must not call `dann`; they validate `torchdann` independently.
- `test_I_compare_dann.R`: programmatic comparison with `dann`. It covers function names, exports, S3 methods, argument names, order and defaults, model classes and fields, prediction columns, clamping messages, and result agreement. Record intended differences from `dann` in its `not_ported`, `renamed`, or `torch_args` lists.
- Call dann from tests only through `dann_ref()` (`helper-torch.R`). Test code runs inside torchdann's namespace, and S3 dispatch looks there first, so a plain `dann::dann(Y ~ ., data)` runs torchdann's `dann.formula`.

## Architecture

The package uses the same hardhat stack as `dann`: generic → methods (data frame/matrix/formula/recipe/default) → bridge (`mold()`, outcome encoding, `fix_*_params()`) → implementation → constructor (`new_dann()`/`new_sub_dann()`, with strict validation through `validate_dann_fields()`).

- `R/params.R`: parameter clamping (ported from dann) and shared validation.
- `R/device.R`: device resolution, `exact_dtype()`, memory budget, automatic batch size, thread control.
- `R/kernel.R`: `dann_votes_torch()`, the batched torch port of dann's C++ `dann_predict_all_C`. It returns vote counts; `predict_dann_bridge()` in `R/dann.R` turns them into hardhat-spruced class or probability tibbles.
- `R/graph_eigenvalues.R`: dann's `graph_eigenvalues()` ported as is. It needs no torch (`fpc::ncoord()` with the same arguments as `sub_dann_impl()`, then ggplot2), so it has no `device`/`batch_size` and its examples need no torch guard.
- `R/sub_dann.R`: subspace from `fpc::ncoord()` at fit time; predict projects onto `units[, 1:numDim]` and calls the kernel directly (dann refits a `dann` model on every predict).

Rules:
- Function names match `dann` wherever it has a counterpart, including exported and internal functions such as `dann()`, `sub_dann()`, `new_dann()`, `dann_impl()`, `dann_bridge()`, `fix_dann_params()`, and `dann_set_threads()`. The S3 classes are the exception: they remain `torch_dann` and `torch_sub_dann`, because classes named `dann` and `sub_dann` would register competing prediction methods and break `dann` models whenever both packages are loaded. Inside this package, call the reference implementation as `dann::dann()`.
- Models store only plain R objects. Never put torch tensors on a model; they do not survive `saveRDS()` or parallel tune workers. Tensors are built inside `dann_votes_torch()`.
- `device = "auto"` is resolved at predict time, not fit time.
- Distance ties are broken by `torch_topk`, not by `dann`'s `(distance, class frequency, class)` key, so parity with `dann` is statistical and tested row by row only on tie-free data. Vote ties go to the lowest class code through `max.col(ties.method = "first")`, matching `dann`.
- Precision is fixed; there is no `dtype` argument (it was removed on purpose to keep one code path). See the header of `R/kernel.R`. float32 covers steps 1–3 (Euclidean neighborhood; neighborhood moments shifted by the test point) and the step 6 GEMM. float64 (`exact_dtype()`, float32 on MPS) covers step 4 (on MPS, `sigma_cholesky()` and `batched_eigh()` run on the CPU in float64, because MPS has no `cholesky_inverse`, eigh or float64), where batched Cholesky is certified per row by `||W||_F ||W^-1||_F < 1e4` (1/sqrt(eps) for float64 recomputes). Uncertified rows go through `rescue_sigma()`: a float64 recompute, then the eigh truncation dann uses. float64 also covers step 7, where `nearest()` re-ranks `k + max(32, k)` candidates exactly. Matching dann means ≥ 99.9% of rows with probabilities within 1e-4 (`prob_match_share()` in the test helpers). Don't make the kernel all-float32: it changed 26–28% of probabilities on rank-deficient neighborhoods (ns ≲ P), because float32 can't separate eigenvalues below ~3e-4 × max from noise while dann keeps them down to 1.5e-8 × max. Don't drop the step-7 re-rank either: it costs 1–5% and lifts rank-deficient agreement from 99.5% to 99.95%. Step 1 in float32 measured no agreement change and was 15–35% faster than float64.
- The DANN distance (step 6) is one GEMM: `svec(S) · z(x) − 2 (St)ᵀx`, where `Z` holds the products x_p·x_q for p ≤ q. Z is cached when it fits in half the budget, and otherwise rebuilt per batch in row chunks. `method = "delta"` (the (b, N, P) difference tensor) is kept only as a test reference. It was the old bottleneck: about 6× slower in float64 and 60× slower than the float32 GEMM.
- `batched_eigh()` is only reached for rescued rows: rank-deficient neighborhoods (ns ≲ P, constant or one-hot columns within a neighborhood). On CUDA with P > 32 it runs on the CPU, because cuSOLVER's batched solver stops at 32×32 and the fallback is ~10× slower. torch's CPU eigh is single-threaded (~90 µs per 50×50 matrix), so rank-deficient data with P > 32 is the slowest GPU case (N = 1e4, P = 50, ns = 50: 0.21 s per 2,000 points). Batched Cholesky is ~100× faster, which is why it is the main path.
- `sphere = "mcd"`/`"mve"` in `fpc::ncoord()` are random; set a seed before fitting when comparing with dann.
- `options(torchdann.memory_budget)` (bytes; default 4e9 on CUDA and 1e9 elsewhere) sizes batches in `auto_batch_size()` after accounting for the Z cache. Per test row, the estimate charges five length-N vectors. Large batches matter because each batch pays fixed launch and synchronization costs, while the kernel synchronizes only once at the end. On the CPU, Z for N = 1e5 and P = 50 is about 1 GB, so the 1e9 default rebuilds it in chunks (5.1 s), while a 3e9 budget caches it (2.0 s).
- The first `predict()` per batch shape loads GPU kernels (~0.07 s), a one-time cost per session. `bench/benchmark.R` warms up with a full call and reports the median of three runs.
- The kernel calls `gc(full = FALSE)` after each CUDA batch. Without it, dead batch tensors pile up until torch's CUDA allocator thresholds (`torch.cuda_allocator_*_rate`, global torch options this package must not set) trigger a full R `gc()` on nearly every call. That doubled predict time at N = 1e5, P = 10 (0.12 s vs 0.06 s). A full `gc()` in its place is far slower.
