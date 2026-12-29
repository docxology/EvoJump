# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Fixed
- Model comparison now gives the lower-BIC model more probability under equal
  prior odds and uses normalized weights proportional to `exp(-BIC / 2)` (#47).
- Simple exponential smoothing forecasts the level fitted to the full series
  with a smoothing coefficient of 0.3 (#48).
- Heritability estimates require at least four complete parent-offspring rows
  with variation in the paired parent measurements (#49).
- Removed the stale introduction link from the documentation index and added
  the relative link check to CI (#50).

## [0.6.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.
