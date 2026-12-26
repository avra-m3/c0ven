// Feed encoder-order bytes to llama.cpp's CPU vision projector. No language model or tokenizer.
#include "clip-impl.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void encode(clip_ctx *ctx, const std::string &name) {
  std::ifstream grid(name + ".grid");
  int h, w, frames = 1;
  if (!(grid >> h >> w)) throw std::runtime_error("missing grid");
  grid >> std::ws;
  if (!grid.eof() && !(grid >> frames)) throw std::runtime_error("invalid frame count");
  if (h <= 0 || w <= 0 || h % 2 || w % 2 || int64_t(h) * w > 4 * 4096 || (frames != 1 && frames != 2))
    throw std::runtime_error("invalid grid");

  std::vector<uint8_t> pixels(h * w * frames * 768);
  std::ifstream input(name + ".u8", std::ios::binary);
  if (!input.read(reinterpret_cast<char *>(pixels.data()), pixels.size()) || input.peek() != EOF)
    throw std::runtime_error("wrong pixel count");
  clip_image_f32_batch batch;
  for (int frame = 0; frame < frames; ++frame) {
    std::vector<float> rgb(h * w * 768);
    for (int y = 0; y < h * 16; ++y) {
      for (int x = 0; x < w * 16; ++x) {
        // Each merged token holds four patches. Within a patch come frames, then channel planes.
        const int patch = (y / 32 * (w / 2) + x / 32) * 4 + y / 16 % 2 * 2 + x / 16 % 2;
        for (int c = 0; c < 3; ++c) {
          const int offset = ((patch * frames + frame) * 3 + c) * 256 + y % 16 * 16 + x % 16;
          rgb[(y * w * 16 + x) * 3 + c] = pixels[offset] / 127.5f - 1.0f;
        }
      }
    }
    auto &image = batch.entries.emplace_back();
    image.set_size({w * 16, h * 16}, false, false);
    image.cpy_buf(rgb);
  }

  const int32_t shape[] = {clip_n_output_tokens(ctx, &batch.entries.front()), clip_n_mmproj_embd(ctx)};
  if (shape[0] != h * w / 4 || shape[1] <= 0) throw std::runtime_error("unexpected projector shape");
  const size_t count = size_t(shape[0]) * shape[1];
  std::vector<float> rows(count);
  if (!clip_image_batch_encode(ctx, 4, &batch, rows) || rows.size() != count)
    throw std::runtime_error("projector failed");
  for (float value : rows)
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite embedding");
  std::ofstream file(name + ".emb", std::ios::binary);
  file.write(reinterpret_cast<const char *>(shape), sizeof shape);
  file.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(float));
  file.close();
  if (!file) throw std::runtime_error("cannot write embedding");
  std::cout << name << ": " << shape[0] << " x " << shape[1] << std::endl;
}

int main(int argc, char **argv) {
  if (argc < 3) return 2;
  ggml_backend_load_all();
  clip_context_params params{};
  params.use_gpu = false;
  params.flash_attn_type = CLIP_FLASH_ATTN_TYPE_DISABLED;
  params.image_min_tokens = params.image_max_tokens = -1;
  auto *ctx = clip_init(argv[1], params).ctx_v;
  if (!ctx) return 1;
  for (int i = 2; i < argc; ++i) {
    try {
      encode(ctx, argv[i]);
    } catch (const std::exception &error) {
      std::cerr << argv[i] << ": " << error.what() << '\n';
      clip_free(ctx);
      return 1;
    }
  }
  clip_free(ctx);
}
