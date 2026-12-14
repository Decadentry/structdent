import numpy as np
import pytest

from structdent.io import downsample_case


def test_downsample_case():
    img = np.full((8, 8, 8), 1047.5, np.float32)
    mask = np.zeros((8, 8, 8), np.int16)
    mask[:4, :4, :4] = 1
    mask[:, :, 7] = 2  # artefact label ignored
    im, m, sp = downsample_case(img, mask, (0.15, 0.15, 0.15), 0.6)
    assert im.shape == (2, 2, 2) and m.shape == (2, 2, 2)
    assert sp == pytest.approx((0.6, 0.6, 0.6))
    assert im.max() == pytest.approx(0.5)
    assert m.sum() == 1 and m[0, 0, 0]
    with pytest.raises(ValueError):
        downsample_case(img, mask[:4], (0.15,) * 3, 0.6)


def test_full_slice_artefact_cleared():
    img = np.zeros((8, 8, 8), np.float32)
    mask = np.zeros((8, 8, 8), np.int16)
    mask[:, :, 0:4] = 1  # whole slices labelled tooth = artefact
    mask[:4, :4, 4:8] = 1  # genuine object (25% of each slice)
    _, m, _ = downsample_case(img, mask, (0.15, 0.15, 0.15), 0.6)
    assert not m[:, :, 0].any() and m[0, 0, 1]


def test_unet_shapes():
    torch = pytest.importorskip("torch")
    from structdent.model import build_unet, predict_volume, train_member

    net = build_unet(base=4, depth=2)
    assert net(torch.zeros(1, 1, 16, 16)).shape == (1, 1, 16, 16)
    rng = np.random.default_rng(0)
    imgs = [rng.random((12, 12, 6)).astype(np.float32), rng.random((8, 8, 6)).astype(np.float32)]
    masks = [i > 0.5 for i in imgs]
    net = train_member(imgs, masks, seed=0, base=4, depth=2, epochs=1, batch=4)
    p = predict_volume(net, imgs[0], depth=2)
    assert p.shape == imgs[0].shape and 0 <= p.min() and p.max() <= 1
