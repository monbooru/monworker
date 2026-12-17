#!/bin/sh
# Downloads ONNX Runtime and its WebGPU plugin from NuGet for one target into
# tools/; GOOS, GOARCH and the pins.env values come from the environment.
set -eu

case "${GOOS}/${GOARCH}" in
  linux/amd64)   rid=linux-x64 ;;
  linux/arm64)   rid=linux-arm64 ;;
  windows/amd64) rid=win-x64 ;;
  *) echo "no runtime published for ${GOOS}/${GOARCH}" >&2; exit 1 ;;
esac

verify() {
  echo "$2  $1" | sha256sum -c -
}

nuget=https://api.nuget.org/v3-flatcontainer
rm -rf tools /tmp/ort /tmp/webgpu && mkdir -p tools/licenses/onnxruntime tools/licenses/onnxruntime-webgpu
curl -fsSL -o /tmp/ort.zip "$nuget/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
verify /tmp/ort.zip "$ORT_SHA256"
unzip -q /tmp/ort.zip -d /tmp/ort
webgpu=microsoft.ml.onnxruntime.ep.webgpu
curl -fsSL -o /tmp/webgpu.zip "$nuget/$webgpu/$ORT_WEBGPU_VERSION/$webgpu.$ORT_WEBGPU_VERSION.nupkg"
verify /tmp/webgpu.zip "$ORT_WEBGPU_SHA256"
unzip -q /tmp/webgpu.zip -d /tmp/webgpu
plugin_dir=/tmp/webgpu/runtimes/$rid/native
ort_dir=/tmp/ort
if [ "$GOOS" = windows ]; then
  cp "$ort_dir/runtimes/$rid/native/onnxruntime.dll" tools/
  # Its telemetry provider and the Microsoft telemetry group it joins get
  # GUIDs no collector listens to; DisableTelemetryEvents alone is undone
  # whenever a trace session enables the provider.
  perl -0777 -pi -e '
    $p = s/\xff\xb1\x26\x3a\x84\x74\x84\x74\x74\x84\x15\x26\x1f\x42\x61\x4d/\x7d\xad\x43\x9e\xcd\x66\xe8\x42\xbe\x3a\xef\xcc\x91\x38\x54\x16/g;
    $g = s/\x1a\x73\x50\x4f\xcf\x89\x82\x47\xb3\xe0\xdc\xe8\xc9\x04\x76\xba/\x88\x4e\x1a\x79\x86\x12\x35\x46\x9e\x92\xac\x9d\x64\x43\x31\xfc/g;
    die "onnxruntime.dll: telemetry GUIDs not found once each\n" unless $p == 1 && $g == 1;
  ' tools/onnxruntime.dll
  verify tools/onnxruntime.dll "$ORT_DLL_SHA256"
  cp "$plugin_dir/onnxruntime_providers_webgpu.dll" "$plugin_dir/dxcompiler.dll" tools/
else
  cp "$ort_dir/runtimes/$rid/native/libonnxruntime.so" "$plugin_dir/libonnxruntime_providers_webgpu.so" tools/
fi
cp "$ort_dir/LICENSE" "$ort_dir/ThirdPartyNotices.txt" tools/licenses/onnxruntime/
cp /tmp/webgpu/LICENSE /tmp/webgpu/ThirdPartyNotices.txt tools/licenses/onnxruntime-webgpu/
ls -la tools
