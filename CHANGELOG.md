# Changelog

## [v1.0.4] - 2026-12-05
### Changed
- The default mappings of pixai-v1, camie-v2 and joytag drop the labels that describe the file rather than the picture, such as `lowres`, `absurdres`, `tall_image` or `animated`. ([#265](https://github.com/monbooru/monbooru/issues/265))
- The name (`MONWORKER_NAME`) takes letters, digits, `-` and `_`, 32 at most, as monbooru asks: a worker set to another name stops at start and says why, instead of monbooru refusing its offer.

### Fixed
- A monbooru address or an advertised address given without `http://` is read as http, instead of the pairing failing.

## [v1.0.3] - 2026-11-21
### Added
- Frames can come as PNG, smaller than raw pixels on a slow link, with the same scores.
- The token can come in `X-Monworker-Token`, for a worker behind a gateway that keeps `Authorization` for its own key.

## [v1.0.2] - 2026-11-20
### Fixed
- monbooru's Stats shows the models a worker has loaded during its first job after a start, instead of `not loaded`.
- A worker removed in monbooru while it was down offers itself again at its next start, and one moved to another port or machine is found at its new address.
- An offer monbooru refuses, such as a name another worker already has, stops with monbooru's reason in the log instead of being made again and again.
- The models folder is created at start when it is missing.
- The start warning no longer says no model will run when ONNX Runtime is not beside the worker but may still be on the system's library path.

## [v1.0.1] - 2026-11-18
### Changed
- The images are tagged with the version's `v`, like monbooru's and monloader's: `v1.0.1`, `v1.0.1-cuda`, `v1.0.1-openvino`.

## [v1.0.0] - 2026-11-18
### Added
- Initial release.
