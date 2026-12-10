"""The cue sounds sweep example: a short MP4 with its count heard."""

import json
import runpy
import shutil
import subprocess
import wave
from pathlib import Path

import hwostyle
import hwostyle.core
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from eyepiece import _style

ROOT = Path(__file__).resolve().parents[1]
SWEEP = runpy.run_path(str(ROOT / "docs" / "narration" / "cues_sweep" / "sweep.py"))
DURATION_S = 5.0
# At 4 fps, 25 frames are enough for every span to survive rounding, including
# both one-second reads. Their 100 tick times are still interpolated separately.
CLIP_FPS = 4
CLIP_DURATION_S = 6.25
# macOS's Helvetica cannot load glyphs below about 7.5 pixels per em, and the
# eleven point tick labels reach that at 55 dpi.
SMALL_DPI = 60
RATE = 48000
STYLE_STATE = (
    "_current_mode",
    "_current_family",
    "_activated",
    "palette",
    "cmaps",
    "roles",
)


def _streams(path):
    done = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(done.stdout)["streams"]


def _samples(path):
    """The decoded audio as 16-bit mono samples at 48 kHz."""
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1",
         "-ar", str(RATE), "-"],
        capture_output=True, check=True,
    )  # fmt: skip
    return np.frombuffer(done.stdout, dtype="<i2").astype(float)


def _video_md5(path):
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-c", "copy",
         "-f", "md5", "-"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def _ticks(x):
    """Onsets of 2.4 kHz bursts: band-pass 1.8 to 3.2 kHz, then rising edges."""
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1.0 / RATE)
    spectrum[(freqs < 1800.0) | (freqs > 3200.0)] = 0.0
    band = np.abs(np.fft.irfft(spectrum, len(x)))
    n = round(0.001 * RATE)
    envelope = np.convolve(band, np.ones(n) / n, mode="same")
    above = envelope > 0.3 * envelope.max()
    edges = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    keep = [e for i, e in enumerate(edges) if i == 0 or e - edges[i - 1] > 0.003 * RATE]
    return np.array(keep)


def _style_state():
    return {
        "rc": matplotlib.rcParams.copy(),
        "hwostyle": {name: getattr(hwostyle.core, name) for name in STYLE_STATE},
        "mode": _style.mode(),
        "video": _style._VIDEO,
    }


@pytest.fixture(scope="module", autouse=True)
def sweep_style_guard():
    # Module fixtures run before the per-test restoration fixture snapshots state.
    # This finalizer runs after built's teardown and observes what later modules get.
    saved = _style_state()
    yield
    assert _style_state() == saved


@pytest.fixture(scope="module")
def built(tmp_path_factory, sweep_style_guard, style_context):
    """Encode the compact sweep once, keeping the same 100 pixel crossings."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("the example writes MP4s through ffmpeg, and ffprobe reads them")
    out = tmp_path_factory.mktemp("sweep")
    renders = []

    def capture_render(plan, path, dpi):
        renders.append((plan, dpi))
        return SWEEP["_render"](plan, path, dpi)

    with style_context(), pytest.MonkeyPatch.context() as patch:
        globals_ = SWEEP["build"].__globals__
        patch.setitem(globals_, "FPS", CLIP_FPS)
        patch.setitem(globals_, "_render", capture_render)
        video = SWEEP["build"](
            out / "cued.mp4", duration_s=CLIP_DURATION_S, dpi=SMALL_DPI
        )
    ((plan, dpi),) = renders
    return plan, video, dpi


@pytest.mark.parametrize("mode", [None, "light", "paper"])
def test_scene_preserves_the_callers_style(mode):
    """Fails if making a sweep scene overwrites the caller's style."""
    if mode is not None:
        hwostyle.use(mode)
    matplotlib.rcParams["axes.facecolor"] = "#abcdef"
    matplotlib.rcParams["font.size"] = 17.0
    _style.use_video(True)
    saved = _style_state()
    scene = SWEEP["Scene"](SWEEP["make_plan"](DURATION_S), dpi=SMALL_DPI)
    try:
        assert _style_state() == saved
        assert scene.fig.get_facecolor() == matplotlib.colors.to_rgba("black")
    finally:
        plt.close(scene.fig)


def test_scene_restores_style_if_figure_creation_fails(monkeypatch):
    """Fails if a figure creation error leaves the sweep style active."""

    def fail(**kwargs):
        raise RuntimeError("figure creation failed")

    monkeypatch.setattr(plt, "figure", fail)
    saved = _style_state()
    with pytest.raises(RuntimeError, match="figure creation failed"):
        SWEEP["Scene"](SWEEP["make_plan"](DURATION_S), dpi=SMALL_DPI)
    assert _style_state() == saved


def test_silent_audio_writes_pcm_under_a_new_nested_path(tmp_path):
    """Fails if a new nested output cannot receive the silent PCM track."""
    path = tmp_path / "new output" / "nested" / "track.wav"
    plan = SWEEP["make_plan"](DURATION_S)
    assert SWEEP["_audio"](plan, path, cues=False) == path
    placeholders = list((path.parent / "lines").glob("*.wav"))
    assert len(placeholders) == 1
    with wave.open(str(placeholders[0]), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == RATE
        assert handle.getcomptype() == "NONE"
        frames = handle.getnframes()
        assert 0 < frames < DURATION_S * RATE
        assert handle.readframes(frames) == bytes(2 * frames)
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == RATE
        assert handle.getnframes() == DURATION_S * RATE
        assert handle.readframes(handle.getnframes()) == bytes(2 * handle.getnframes())


def test_one_audio_and_one_video_stream_of_one_length(built):
    """Fails if the muxed sweep loses a stream or changes its duration."""
    _, cued, _ = built
    streams = _streams(cued)
    kinds = sorted(s["codec_type"] for s in streams)
    assert kinds == ["audio", "video"]
    video = next(s for s in streams if s["codec_type"] == "video")
    frame_s = 1.0 / SWEEP["FPS"]
    assert float(video["duration"]) == pytest.approx(CLIP_DURATION_S, abs=frame_s)
    audio_s = len(_samples(cued)) / RATE
    assert audio_s == pytest.approx(float(video["duration"]), abs=frame_s)


def test_two_builds_have_the_same_audio_samples(tmp_path):
    """Fails if synthesizing the same plan twice changes its audio samples."""
    plan = SWEEP["make_plan"](DURATION_S)
    first = SWEEP["_audio"](plan, tmp_path / "first" / "track.wav", cues=True)
    second = SWEEP["_audio"](plan, tmp_path / "second" / "track.wav", cues=True)
    with wave.open(str(first), "rb") as a, wave.open(str(second), "rb") as b:
        assert a.readframes(a.getnframes()) == b.readframes(b.getnframes())


def test_one_tick_per_rendered_pixel_read(built):
    """Fails if a rendered pixel lacks a matching tick at its crossing."""
    plan, cued, dpi = built
    flashes = sum(
        round(max(plan.value(k, f"read.{name}") for k in range(plan.n_frames)))
        for name in SWEEP["PIXELS"]
    )
    assert flashes == 100
    events = SWEEP["cue_events"](plan)
    assert len(events.tick_times) == flashes
    found = _ticks(_samples(cued))
    assert len(found) == flashes
    # Each tick lands within one video frame (plus the 1 ms jitter) of its flash.
    lag = found / RATE - np.array(events.tick_times)
    assert np.max(np.abs(lag)) < 1.0 / SWEEP["FPS"] + 0.001
    scene = SWEEP["Scene"](plan, dpi=dpi)
    try:
        for k in range(plan.n_frames):
            scene.draw(k)
            scene.fig.canvas.draw()
            pixels = np.asarray(scene.fig.canvas.buffer_rgba())
            for name, n in SWEEP["PIXELS"].items():
                image = scene.rows[name][0]
                # Read the rendered centers of every logical pixel, not
                # the image's data array, to catch missing artist updates.
                centers = (np.arange(n) + 0.5) * SWEEP["PIXELS"]["ifs"] / n
                xy = image.axes.transData.transform(
                    np.column_stack((centers, np.full(n, 0.5)))
                )
                x, y = np.rint(xy).astype(int).T
                rendered = pixels[pixels.shape[0] - 1 - y, x, :3].mean(axis=1)
                lit = rendered > 80.0
                expected = plan.value(k, f"read.{name}") + 1e-9 >= np.arange(1, n + 1)
                np.testing.assert_array_equal(
                    lit, expected, err_msg=f"{name} pixel crossings at frame {k}"
                )
    finally:
        plt.close(scene.fig)


def test_the_silent_variant_has_the_same_picture_and_no_ticks(
    built, tmp_path, monkeypatch
):
    """Fails if disabling cues changes the picture, length, or retains loud cues."""
    plan, cued, cued_dpi = built

    def reuse_picture(silent_plan, path, dpi):
        # Reuse the encoded picture only if the silent build would draw it.
        assert silent_plan.fps == plan.fps
        assert list(silent_plan.frames) == list(plan.frames)
        assert dpi == cued_dpi
        return cued

    globals_ = SWEEP["build"].__globals__
    monkeypatch.setitem(globals_, "FPS", plan.fps)
    monkeypatch.setitem(globals_, "_render", reuse_picture)
    uncued = SWEEP["build"](
        tmp_path / "silent.mp4", duration_s=CLIP_DURATION_S, dpi=SMALL_DPI, cues=False
    )
    assert _video_md5(uncued) == _video_md5(cued)
    silent = _samples(uncued)
    assert len(silent) == len(_samples(cued))
    assert np.max(np.abs(silent)) < 32767 * 10 ** (-40 / 20)
