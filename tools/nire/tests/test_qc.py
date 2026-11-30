import struct
import zlib

import numpy as np
from PIL import Image

from nire.data import scan_sessions, split_sessions
from nire.qc import QcConfig, check_frames, phase_shift
from synth import frame, make_dataset


def checks(rep):
    return {(i.level, i.check) for i in rep.issues}


def run(root, **kw):
    s = scan_sessions(root)
    train, val = split_sessions(s, kw.pop("val", None))
    return check_frames(s, train, val, QcConfig(expected_hr=(384, 216), scale_multiple=3, **kw))


def test_clean_dataset(tmp_path):
    make_dataset(tmp_path)
    rep = run(tmp_path)
    assert not rep.errors, rep.errors


def test_detects_problems(tmp_path):
    make_dataset(tmp_path)
    s0 = tmp_path / "testgame" / "session_0"
    (s0 / "bad.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really")
    frame(400, 216, 1).save(s0 / "wrong_size.png")
    Image.fromarray(np.zeros((216, 384), dtype=np.uint16)).save(s0 / "sixteen.png")
    # validation frame copied from training -> leakage
    s2 = tmp_path / "testgame" / "session_2"
    Image.open(tmp_path / "testgame" / "session_0" / "000000.png").save(s2 / "leak.png")
    rep = run(tmp_path, val=["testgame/session_2"])
    found = checks(rep)
    assert ("error", "corrupt") in found
    assert ("error", "dimensions") in found
    assert ("error", "colour_format") in found
    assert ("error", "leakage") in found


def _png_with_cicp(path, transfer):
    Image.fromarray(np.full((216, 384, 3), 100, np.uint8)).save(path)
    data = path.read_bytes()
    body = bytes([9, transfer, 0, 1])
    chunk = struct.pack(">I", 4) + b"cICP" + body + struct.pack(">I", zlib.crc32(b"cICP" + body))
    path.write_bytes(data[:33] + chunk + data[33:])  # right after IHDR


def test_detects_hdr_png(tmp_path):
    make_dataset(tmp_path)
    _png_with_cicp(tmp_path / "testgame" / "session_1" / "hdr.png", 16)
    assert ("error", "hdr") in checks(run(tmp_path))


def test_limited_range_and_duplicates(tmp_path):
    make_dataset(tmp_path)
    s1 = tmp_path / "testgame" / "session_1"
    arr = np.asarray(frame(384, 216, 5)).astype(np.float32)
    lim = (16 + arr * 219 / 255).astype(np.uint8)
    Image.fromarray(lim).save(s1 / "zz_limited.png")
    Image.fromarray(lim).save(s1 / "zz_limited_copy.png")
    found = checks(run(tmp_path))
    assert ("warning", "range") in found
    assert ("warning", "duplicate") in found


def test_phase_shift_finds_offset():
    a = np.asarray(frame(128, 128, 3).convert("L"))
    b = np.roll(a, (3, -2), axis=(0, 1))
    dx, dy = phase_shift(b, a)
    assert abs(dx + 2) < 0.5 and abs(dy - 3) < 0.5


def test_misaligned_pair(tmp_path):
    sess = tmp_path / "g" / "s0"
    other = tmp_path / "g" / "s1"
    for d in (sess / "hr", sess / "lr", other):
        d.mkdir(parents=True)
    hr = frame(384, 216, 9)
    hr.save(sess / "hr" / "0.png")
    lr = np.asarray(hr.resize((256, 144), Image.BICUBIC))
    Image.fromarray(np.roll(lr, 3, axis=1)).save(sess / "lr" / "0.png")
    frame(384, 216, 10).save(other / "0.png")
    assert ("error", "misaligned") in checks(run(tmp_path))
