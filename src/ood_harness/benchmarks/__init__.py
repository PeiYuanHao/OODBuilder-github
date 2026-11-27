"""Benchmark builders and PyTorch dataset wrappers."""

from .builders import (
    BENCHMARK_NAMES,
    COLOR_PALETTE_5,
    FRAME_COLORS_4,
    TEXTURE_NAMES_4,
    build_all_benchmarks,
    build_benchmark,
    make_texture_tile,
    render_color_fmnist_image,
    render_frame_image,
    render_texture_bg_image,
)
from .dataset import ArrayImageDataset, load_benchmark_bundle

__all__ = [
    "BENCHMARK_NAMES",
    "COLOR_PALETTE_5",
    "FRAME_COLORS_4",
    "TEXTURE_NAMES_4",
    "ArrayImageDataset",
    "build_all_benchmarks",
    "build_benchmark",
    "load_benchmark_bundle",
    "make_texture_tile",
    "render_color_fmnist_image",
    "render_frame_image",
    "render_texture_bg_image",
]
