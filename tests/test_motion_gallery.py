"""Continuity regressions for the moves demonstrated in the motion gallery."""

import ast
import re
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

import hwostyle
import matplotlib.pyplot as plt
import numpy as np
import pytest

import eyepiece as ep
import eyepiece.testing as ept


def _gallery_cell(catalog, marker):
    page = Path(__file__).resolve().parents[1] / f"docs/gallery/{catalog}.md"
    cells = re.findall(r"```\{code-cell\} python\n(.*?)```", page.read_text(), re.S)
    return next(code for code in cells if marker in code)


@pytest.fixture(scope="module")
def gallery_clip(style_context):
    """Build each gallery scene at clip size, before its notebook display."""

    @contextmanager
    def build(page, marker, *, before, data=None, face=None, layout_dpi=80):
        with style_context():
            hwostyle.use("dark")
            plt.rcParams["figure.dpi"] = layout_dpi
            if face is not None:
                plt.rcParams["font.sans-serif"] = [face]
            ns = {"np": np, "plt": plt, "ep": ep}
            if data is not None:
                ns.update(data)
            source = _gallery_cell(page, marker).split(before, 1)[0]
            exec(source, ns)
            try:
                yield ns
            finally:
                plt.close(ns["fig"])

    return build


def test_collapse_copy_is_continuous(gallery_clip):
    """Fails if the copy jumps while gathering, travelling, or fading into rest."""
    with gallery_clip(
        "motion-staging",
        "gather = ep.motion.collapse(",
        before="\nframes =",
        layout_dpi=72,
    ) as ns:
        ns["grab"](1.0, 1.0, 1.0, 0.6)
        gather = ns["gather"]
        times = np.linspace(0.0, 1.0, 13)
        ept.assert_motion(ns["fig"], gather.update, times)
        ept.assert_motion(ns["fig"], lambda t: gather.update(1, carry=t), times)
        without_landing = ep.motion.collapse(
            ns["left"],
            ns["cells"],
            ns["row"],
            ns["start"],
            ns["end"],
            fig=ns["fig"],
            colors="C3",
        )
        ept.assert_motion(ns["fig"], without_landing.update, times)


def test_morph_ghost_fades_continuously_at_both_ends():
    fig, ax = plt.subplots(figsize=(4, 2.6), dpi=80)
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.2, 1.2), xticks=[], yticks=[], aspect="equal")
    phi = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    ring = np.c_[np.cos(phi), np.sin(phi)]
    box = np.array([[0.9, 0.9], [-0.9, 0.9], [-0.9, -0.9], [0.9, -0.9]])
    move = ep.motion.morph(
        ring,
        box[::-1],
        ax=ax,
        closed=True,
        a_kw={"edgecolor": "C0", "facecolor": "none"},
        b_kw={"edgecolor": "C1", "facecolor": "C1", "alpha": 0.4},
    )
    ept.assert_motion(fig, lambda t: move.update(t / 2), ept.Window(0, 2))


def test_follow_zoom_halos_fade_continuously():
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    ax.imshow(np.zeros((20, 20)), extent=(-6, 6, -4, 4), vmin=-1, vmax=1)
    ax.set(xlim=(-6, 6), ylim=(-4, 4), xticks=[], yticks=[])
    move = ep.motion.follow_zoom(ax, (-2, -1), size=0.36)
    ept.assert_motion(fig, lambda t: move.update(t / 2), ept.Window(0, 2))


def test_gallery_emphasis_labels_stay_inside_frame(gallery_clip):
    """Fails if the gallery pulse clips a label or jumps between frames."""
    with gallery_clip(
        "motion-attention",
        "ring = ep.motion.circumscribe(orbiter",
        before="\nframes =",
    ) as ns:
        ns["grab"](0.0, 0.0, 0.5, 0.5)
        ept.assert_motion(ns["fig"], ns["pulse"].update, np.linspace(0.0, 1.0, 21))


def test_gallery_quad_image_unroll_settles_continuously():
    grid = np.array([-8.0, 0.0, 8.0])
    x, y = np.meshgrid(grid, grid)
    # A corner at the origin approached along the negative x axis keeps pi.
    x[x == 0] = -0.0
    corners = np.stack([x, y], axis=-1)
    quads = ep.motion.pixel_quads(corners)
    centers = quads.mean(axis=1)
    center_angle = np.arctan2(centers[:, 1], centers[:, 0])[:, None]
    qt = center_angle + np.angle(
        np.exp(1j * (np.arctan2(quads[..., 1], quads[..., 0]) - center_angle))
    )
    ns = {"np": np, "qr": np.hypot(quads[..., 0], quads[..., 1]), "qt": qt}
    tree = ast.parse(_gallery_cell("motion-equations", "def unroll(t):"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "gallery-unroll", "exec"),
        ns,
    )
    fig, ax = plt.subplots(figsize=(4, 3), dpi=80)
    ax.set(xlim=(-14, 14), ylim=(-14, 14), xticks=[], yticks=[])
    move = ep.motion.quad_image(np.arange(4).reshape(2, 2), corners, ax=ax)
    ept.assert_motion(
        fig, lambda t: move.update(quads=ns["unroll"](t / 2)), ept.Window(0, 2)
    )


@pytest.fixture(scope="module")
def orbit_gallery_data(precision):
    """Compute the gallery orbit arrays in the selected precision lane."""
    pytest.importorskip("orbix")
    jax = pytest.importorskip("jax")
    ns = {"np": np, "plt": plt, "ep": ep, "jnp": jax.numpy}
    source = _gallery_cell("motion-clock", "FrameOrbit.from_classical")
    # Let pytest select the lane when running the standalone gallery cell.
    definitions, calculations = source.split("\nnominal = ", 1)
    exec(definitions.replace('jax.config.update("jax_enable_x64", True)\n', ""), ns)
    # Batch the same orbital math into compiled calls. Each function only uses
    # NumPy to assemble its output, which can stay on the device until it returns.
    for name in ("at_epoch", "sky_orbits"):
        function = FunctionType(ns[name].__code__, {**ns, "np": jax.numpy})
        compiled = jax.jit(function)
        ns[name] = lambda elements, call=compiled: np.asarray(call(elements))
    exec("nominal = " + calculations, ns)
    assert jax.numpy.asarray(0.0).dtype == precision
    return ns


def test_gallery_orbit_draws_pass_check_clip(gallery_clip, orbit_gallery_data):
    """Fails if orbit draws go missing, clip their labels, or miscount the tally."""
    with gallery_clip(
        "motion-clock",
        "ep.plot.hop(",
        before="\nplan = tl.at_fps(30)",
        data=orbit_gallery_data,
        face="DejaVu Sans",
        layout_dpi=100,
    ) as ns:
        mark, page_plan = ns["mark"], ns["tl"].at_fps(30)
        draw_rate = mark.n / mark.duration
        draw_plan = ns["tl"].at_fps(draw_rate)
        values = [draw_plan.value(k, "u") for k in range(draw_plan.n_frames)]
        assert {mark.draw(u) for u in values} == set(range(1, mark.n + 1))
        assert len(mark.steps(values)) == mark.n - 1

        # Rasterize every fourth draw, including the middle and last review
        # states. Two frames per hold preserve its distinct middle and end.
        fps = draw_rate / 4
        timeline = ep.clock.Timeline({"u": 0.0})
        timeline.hold(2 / fps, name="open")
        timeline.run("hop", mark.duration, to={"u": 1.0})
        timeline.hold(2 / fps, name="rest")
        plan = timeline.at_fps(fps)
        assert [mark.draw(plan.value(k, "u")) for k in plan.review_frames()] == [
            mark.draw(page_plan.value(k, "u")) for k in page_plan.review_frames()
        ]
        # Review text at the page's encoding resolution.
        ns["fig"].set_dpi(200)
        steps = mark.steps([plan.value(k, "u") for k in range(plan.n_frames)])
        report = ept.check_clip(
            ns["fig"],
            lambda k: ns["draw_orbits"](k, plan),
            plan,
            moves=[mark],
            steps=steps,
        )
    assert report.ok, report.faults
    est, lo, hi = mark.tally()
    assert est == pytest.approx(23 / 40)
    assert lo <= ns["p_ref"] <= hi
