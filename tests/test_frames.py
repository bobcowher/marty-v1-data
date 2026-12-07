import numpy as np
import pytest

from marty_v1_data import frames


def random_frames(n=2, h=360, w=640):
    return np.random.default_rng(0).integers(0, 256, (n, h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize('size', frames.SUPPORTED_SIZES)
def test_each_supported_size_is_exact_block_average(size):
    src = random_frames()
    out = frames.resize(src, size)
    assert out.shape == (2, *size, 3) and out.dtype == np.uint8
    k = 360 // size[0]
    manual = src.reshape(2, size[0], k, size[1], k, 3).mean(axis=(2, 4))
    assert np.abs(out.astype(float) - manual).max() <= 1


def test_single_frame_keeps_its_shape():
    assert frames.resize(random_frames(1)[0], (90, 160)).shape == (90, 160, 3)


@pytest.mark.parametrize('size', [(100, 100), (720, 1280), (180, 160)])
def test_unsupported_size_raises(size):
    with pytest.raises(ValueError):
        frames.resize(random_frames(), size)


def test_wrong_source_raises():
    with pytest.raises(ValueError):
        frames.resize(random_frames(h=480), (180, 320))


def test_vlm_path_allows_fractional_but_not_upsampling():
    assert frames.resize_vlm(random_frames(), (288, 512)).shape == (2, 288, 512, 3)
    with pytest.raises(ValueError):
        frames.resize_vlm(random_frames(), (720, 1280))
