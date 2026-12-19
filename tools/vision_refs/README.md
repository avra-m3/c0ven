# Generate encoder references

Run from the c0ven root on little-endian Linux with Git, CMake, Ninja, GCC with OpenMP, curl and uv.
Use a clean llama.cpp checkout and a fresh build directory outside both repositories. Keep the checkout
in place: the generator checks its revision and uses its private mtmd headers.

```sh
work=$(mktemp -d)
git init "$work/llama"
git -C "$work/llama" fetch --depth=1 https://github.com/ggml-org/llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d
git -C "$work/llama" checkout --detach FETCH_HEAD
cmake -S "$work/llama" -B "$work/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_SYCL=OFF -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=ON -DMTMD_VIDEO=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build "$work/build" --target mtmd -j4
curl -fLsS https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png \
  -o "$work/astronaut.png"
```

Set `projector` to `mmproj-Qwen3.8-Flash-Next-BF16.gguf` or Qwen4-35B-A3B's `mmproj-BF16.gguf`.
Use a new output directory per projector. The generator copies the GGUF into it. This is the only
model file used, so it appears under both `model_shards` and `projector` in each case.

```sh
out="$work/bundle"
uvx --from uv==0.12.22 uv run --locked python tools/vision_refs/generate.py \
  "$work/build" "$projector" "$work/astronaut.png" "$out"
uvx --from uv==0.12.22 uv run --locked python -m tools.fixtures verify \
  --manifest "$out/manifest.json" --root "$out"
```

`img8` is a colour ramp. `img64`, `img252` and `img4096` use seeded random bytes, as do the
two-frame pairs `vid64` and `vid252`. The synthetic inputs use the repository's [MIT licence](../../LICENSE).
`img192` is a 512 by 384 crop of NASA's public-domain photograph of Eileen Collins
([source and terms](https://github.com/scikit-image/scikit-image/blob/v0.22.0/skimage/data/_fetchers.py#L380-L391)).
The generator checks the original PNG's SHA-256 before cropping. These terms cover the inputs only.

Each `vision/*.grid` gives patch height and width, then frame count (default one). `*.u8` stores four
16 by 16 patches per token, in reading order within each 2 by 2 group. Within a patch the axes are
frame, RGB channel, row and column. `encode.cpp` reconstructs each frame, normalizes the bytes and
passes the batch to the CPU projector with flash attention disabled. A pair produces the same row count
as a single frame. `*.emb` starts with two little-endian int32 values, row count and projection width,
followed by float32 rows. The generator checks the width against the GGUF and the count against the grid.

Native CPU builds can differ in rounding. Compare regenerated answers for identical inputs with the
[encoder cosine gates](../../docs/TESTING.md), and keep the trusted manifest separate from the files
it verifies. A new manifest alone does not replace the runner's pinned hashes.
