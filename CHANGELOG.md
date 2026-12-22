# Changelog

## [v1.1.1] - 2026-12-22
### Fixed
- On an Intel GPU under Linux, a model too slow for the driver fails with the reason instead of giving wrong tags. ([#1](https://github.com/monbooru/monworker/issues/1), thanks @Mar2ck for the report)

## [v1.1.0] - 2026-12-17
### Added
- A `webgpu` provider runs the models on an AMD, Intel or NVIDIA card, through Vulkan on Linux and Direct3D 12 on Windows, with a `-webgpu` image. ([#1](https://github.com/monbooru/monworker/issues/1), thanks @Mar2ck for the suggestion)
- monbooru/monloader can install a tagger on the worker and remove it from the registry lists. (Requires monbooru>=2.0.0)
- The worker can run an upscaler for a monbooru plugin.

### Changed
- `webgpu` replaces `directml` and `openvino`: a worker set to either runs `webgpu`, and `-openvino` is now a second name of the `-webgpu` image. `MONWORKER_WEBGPU_DEVICE_ID` picks the card in place of `MONWORKER_DIRECTML_DEVICE_ID`, and numbers the cards.
- bumped ONNX Runtime to v1.32.0 (with telemetry turned off). A GPU runtime added by hand (`cuda` or `tensorrt` outside Docker) is now required to be 1.31 or newer.
- A `tagger.json` that does not parse keeps its model from running, with the reason, instead of being ignored.

### Fixed
- When the worker's inference process ends during a call, such as on a missing NVIDIA DLL, the error gives its exit status and last line instead of a socket error.
- Auto-tagging one image from monbooru no longer waits for a batch running on the same worker.
- A model that takes long to load, such as on a first TensorRT run, is no longer stopped halfway.
- A worker that cannot write its config folder says so and does not offer itself to monbooru, instead of being approved and offered again and again.
- On Windows, a missing Visual C++ package is named in the error, instead of `The specified module could not be found`.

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
