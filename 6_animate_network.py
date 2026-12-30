"""Animate a prediction using real activations from the trained recurrent neural network.

PyTorch computes the hidden states. Pillow draws the neurons and writes the GIF.
The animation follows one account through inference. It shows the layers, the same
network unrolled over 90 days, and the gates inside a GRU layer.
"""

import argparse
import csv
import json
import math
import os
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import time
from datetime import date, timedelta
from itertools import islice

import torch
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from evaluation import calibrate
from configuration import ROOT, DATA, CACHE, MODELS, RESULTS, WINDOW, MODEL_NAMES, GRU_DESCRIPTION
from data import summarize_window
from models import create_model, describe_model


def first_layer_gates(gru, sequence, states):
    """Recompute the first layer's reset and update gates, which nn.GRU does not return.

    PyTorch: h_t = z * h_(t-1) + (1 - z) * candidate. An update gate near 1 keeps the past.
    """
    previous = torch.cat([torch.zeros_like(states[:1]), states[:-1]])
    today = (sequence @ gru.weight_ih_l0.T + gru.bias_ih_l0).chunk(3, dim=1)
    past = (previous @ gru.weight_hh_l0.T + gru.bias_hh_l0).chunk(3, dim=1)
    reset, update = torch.sigmoid(today[0] + past[0]), torch.sigmoid(today[1] + past[1])
    candidate = torch.tanh(today[2] + reset * past[2])
    # The equations drawn in the animation must reproduce the actual hidden states.
    torch.testing.assert_close(update * previous + (1 - update) * candidate, states, atol=1e-5, rtol=1e-5)
    return {"reset": reset.mean(dim=1).tolist(), "update": update.mean(dim=1).tolist()}


@torch.inference_mode()
def observe_network():
    """Follow an account from the public sample through the trained model."""
    with (DATA / "customers.csv").open(encoding="utf-8", newline="") as file:
        sample_ids = {r["customer_id"] for r in islice(csv.DictReader(file), 20)}
    with (RESULTS / "current_predictions.csv").open(encoding="utf-8", newline="") as file:
        candidates = [r for r in csv.DictReader(file) if r["customer_id"] in sample_ids]
    selected = max(candidates, key=lambda r: float(r["neural_network_gru_risk"]))
    account = int(selected["customer_id"][1:]) - 1

    # Memory mapping reads just the pages needed for this account.
    base = torch.load(CACHE / "tensors.pt", weights_only=True, map_location="cpu", mmap=True)
    saved = torch.load(MODELS / "gru.pt", weights_only=True, map_location="cpu")
    if [saved["configuration"][k] for k in ("layers", "hidden_size", "inputs")] != [2, 128, 58]:
        raise ValueError("This diagram represents two 128-unit GRU layers and 58 indicators. Update the layout for a different architecture.")
    model = create_model("gru", **saved["configuration"]).eval()
    model.load_state_dict(saved["state"])
    cutoff = base["days"] - 1
    ids = torch.tensor([account])
    log_history = base["history"][account, cutoff - WINDOW + 1:cutoff + 1].clone()
    sequence = ((log_history - base["sequence_mean"]) / base["sequence_std"]).unsqueeze(0)
    summary = summarize_window(base["history"], base["profile"], base["tenures"], ids, cutoff)
    summary = (summary - base["summary_mean"]) / base["summary_std"]

    # Process one day at a time, reusing the same learned weights.
    memory = torch.zeros(model.memory.num_layers, 1, model.memory.hidden_size)
    states = []
    for day in range(WINDOW):
        input_step = sequence[:, day:day + 1]
        _, memory = model.memory(input_step, memory)
        states.append(memory[:, 0].clone())

    # The final step must agree with running all 90 days in a single forward pass.
    _, full_memory = model.memory(sequence)
    torch.testing.assert_close(memory, full_memory, atol=1e-5, rtol=1e-5)
    gates = first_layer_gates(model.memory, sequence[0], torch.stack(states)[:, 0])
    context = torch.cat([memory[-1], summary], dim=1)
    dense_activation = model.output[1](model.output[0](context))[0]
    logit = model.output(context)
    risk = float(calibrate(logit, saved["calibration"])[0])
    if abs(risk - float(selected["neural_network_gru_risk"])) > 0.0001:
        raise ValueError("The animated prediction differs from the CSV. Check the model, dataset and normalization.")
    start = date.fromisoformat(base["start"]) + timedelta(days=cutoff - WINDOW + 1)
    return {
        "customer_id": selected["customer_id"], "reference": selected["reference_date"],
        "window_start": start.isoformat(), "risk": risk, "logit": float(logit[0]),
        "states": torch.stack(states).clone(), "gates": gates,
        "usage": torch.expm1(log_history).round().long(), "dense": dense_activation.clone(),
        "architecture": describe_model(model), "configuration": saved["configuration"],
    }


# Draw at double resolution, then downsample to smooth the diagonal lines.
S, W, H = 2, 1200, 900
BG, PANEL, LINE = (11, 18, 34), (20, 31, 50), (48, 63, 88)
WHITE, GREY = (240, 245, 255), (160, 174, 198)
BLUE, GREEN, PURPLE = (92, 190, 250), (94, 226, 190), (172, 150, 250)
ORANGE, PINK = (250, 190, 115), (250, 140, 160)


@lru_cache(maxsize=None)
def font(size, bold=False):
    # Matplotlib ships these fonts across Windows, macOS and Linux.
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size * S)


def mix(c, a, bg=BG):
    """Blend a color into the background. The GIF has no partial transparency."""
    a = max(0, min(1, a))
    return tuple(round(b + (x - b) * a) for x, b in zip(c, bg))


# Column centers and node heights. Each column shows a fixed sample of its units.
XI, X1, X2, XC, XD, XO = 170, 360, 560, 745, 910, 1090
TOP, BOT = 190, 440
SPLIT = TOP + (BOT - TOP) * 128 / 186
ys = lambda n, a=214, b=416: [a + (b - a) * i / (n - 1) for i in range(n)]

# The next-to-last slot in every column becomes an ellipsis.
def col(n):
    y = ys(n); return y[:-2] + y[-1:], y[-2]
YI, EI = col(6); Y1, E1 = col(8); Y2, E2 = col(8); YD, ED = col(6)
YC = [TOP + 18 + i * (SPLIT - TOP - 36) / 6 for i in range(7)]
YCD = YC[::2] + [SPLIT + 20, BOT - 18]
INPUTS = ((0, "Active users"), (1, "Sessions"), (2, "Core actions"),
          (6, "Tickets opened"), (9, "Days since use"))


class Canvas:
    def __init__(s):
        s.im = Image.new("RGB", (W * S, H * S), BG); s.d = ImageDraw.Draw(s.im)
    def line(s, pts, c, w=1.):
        s.d.line([(x * S, y * S) for x, y in pts], fill=c, width=max(1, round(w * S)), joint="curve")
    def arrow(s, pts, c, w=1.6, h=7):
        s.line(pts, c, w); (x0, y0), (x1, y1) = pts[-2:]
        a = math.atan2(y1 - y0, x1 - x0)
        s.d.polygon([(x1 * S, y1 * S)] + [((x1 - h * math.cos(a + k)) * S, (y1 - h * math.sin(a + k)) * S) for k in (.5, -.5)], fill=c)
    def circ(s, x, y, r, fill, out, w=1.6):
        s.d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=fill, outline=out, width=round(w * S))
    def box(s, x0, y0, x1, y1, fill, out, w=1.4, r=10):
        s.d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], r * S, fill=fill, outline=out, width=round(w * S))
    def text(s, x, y, t, c=WHITE, size=13, bold=False, a="mm"):
        s.d.text((x * S, y * S), t, fill=c, font=font(size, bold), anchor=a)
    def dots(s, x, y, c):
        for k in (-6, 0, 6): s.circ(x, y + k, 1.6, c, c, .5)

def along(pts, u):
    seg = [math.dist(a, b) for a, b in zip(pts, pts[1:])]; d = u * sum(seg)
    for (a, b), l in zip(zip(pts, pts[1:]), seg):
        if d <= l: return a[0] + (b[0] - a[0]) * d / l, a[1] + (b[1] - a[1]) * d / l
        d -= l
    return pts[-1]

def edges(c, xa, ya, xb, yb, color, flow, one2one=False):
    """Draw connections. flow is None when idle, otherwise the pulse position from 0 to 1."""
    pairs = list(zip(ya, yb)) if one2one else [(a, b) for a in ya for b in yb]
    for a, b in pairs: c.line([(xa, a), (xb, b)], mix(color, .5 if flow is not None else .15), .8)
    if flow is not None:
        for i, (a, b) in enumerate(pairs):
            if one2one or i % 4 == 1:
                x, y = along([(xa, a), (xb, b)], flow); c.circ(x, y, 3, color, color, 1)

def layer(c, x, yy, ell, color, act):
    for y, a in zip(yy, act): c.circ(x, y, 10, mix(color, .08 + .8 * a), mix(color, .45 + .55 * min(1, a * 2)))
    c.dots(x, ell, mix(color, .7))

def frame(view, day, stage, title, l1, l2, f_in=None, f_12=None, loop=None, gate=0, f_cat=None, f_ind=None,
          f_dense=None, f_out=None, dense=0., out=0., g1_day=None, g2_day=None, prog=0.):
    c = Canvas()
    c.text(40, 40, MODEL_NAMES["gru"], size=28, bold=True, a="lm")
    c.text(40, 74, "Gated Recurrent Unit  ·  Reads 90 days in order, carrying a memory from one day to the next", GREY, 15, a="lm")
    c.text(1160, 40, f"{view['parameters']:,}", size=22, a="rm"); c.text(1160, 70, "trainable parameters", GREY, 13, a="rm")
    c.line([(40, 96), (1160, 96)], LINE)
    for x, n, sub, k in [(XI, "Input", "11 daily signals", BLUE), (X1, "GRU 1", "128 units", GREEN), (X2, "GRU 2", "128 units", PURPLE),
                         (XC, "Concat", "128 + 58 = 186", WHITE), (XD, "Dense", "128 neurons", ORANGE), (XO, "Output", "1 neuron", PINK)]:
        c.text(x, 122, n, k, 18, True); c.text(x, 146, sub, GREY, 13)
    edges(c, XI + 11, YI, X1 - 11, Y1, BLUE, f_in)
    edges(c, X1 + 11, Y1, X2 - 11, Y2, GREEN, f_12)
    edges(c, X2 + 11, Y2, XC - 17, YC, PURPLE, f_cat, True)
    edges(c, XC + 17, YCD, XD - 11, YD, ORANGE, f_dense)
    edges(c, XD + 11, YD, XO - 30, [315], PINK, f_out)
    # Daily signals in their original units.
    layer(c, XI, YI, EI, BLUE, view["inputs"][day - 1])
    for y, (_, n), value in zip(YI, INPUTS, view["usage"][day - 1]):
        c.text(XI - 38, y, n, GREY, 13, a="rm")
        c.text(XI - 18, y, str(value), WHITE, 13, a="rm")
    c.text(XI - 18, EI, "+ 6 more", mix(GREY, .7), 12, a="rm")
    # The loop wraps the whole layer: every unit reads the previous state of all units.
    for x, yy, e, k, A, d in [(X1, Y1, E1, GREEN, view["gru1"], g1_day), (X2, Y2, E2, PURPLE, view["gru2"], g2_day)]:
        d = day if d is None else d
        c.box(x - 26, TOP, x + 26, BOT, None, mix(k, .55), 1.4, 14)
        layer(c, x, yy, e, k, A[d - 1] if d else [0] * 7)
        p = [(x + 12, BOT), (x + 12, 456), (x + 44, 456), (x + 44, 172), (x, 172), (x, TOP - 1)]
        on = loop is not None
        c.arrow(p, mix(k, 1 if on else .45), 2.2 if on else 1.5)
        if on:
            for o in (0, .12, .24):
                if 0 <= loop - o: c.circ(*along(p, min(1, loop - o)), 4, WHITE, k, 1.4)
        c.text(x + 4, 474, "hₜ₋₁ feeds all units", mix(k, 1 if on else .7), 12)
    # The final memory and the account profile become one vector.
    lit = f_cat is not None or f_dense is not None or dense > 0
    c.box(XC - 16, TOP, XC + 16, SPLIT, mix(PURPLE, .45 if lit else .1), mix(PURPLE, .9 if lit else .45), r=5)
    c.box(XC - 16, SPLIT + 3, XC + 16, BOT, mix(ORANGE, .45 if lit else .1), mix(ORANGE, .9 if lit else .45), r=5)
    c.text(XC, (TOP + SPLIT) / 2, "128", WHITE if lit else GREY, 12, True); c.text(XC, (SPLIT + BOT) / 2, "58", WHITE if lit else GREY, 12, True)
    c.arrow([(XC, 465), (XC, BOT + 3)], mix(ORANGE, 1 if lit else .5))
    if f_ind is not None: c.circ(XC, 465 - 22 * f_ind, 4, WHITE, ORANGE)
    c.text(XC, 474, "58 account indicators", mix(ORANGE, 1 if lit else .65), 12)
    layer(c, XD, YD, ED, ORANGE, [dense * a for a in view["dense"]])
    c.circ(XO, 315, 29, mix(PINK, .1 + .55 * out), mix(PINK, .45 + .55 * out), 2)
    c.text(XO, 314, "p", mix(WHITE, .5 + .5 * out), 22, True)
    if out == 1:
        c.text(XO, 368, view["risk"], PINK, 25, True); c.text(XO, 395, "in the next 30 days", GREY, 13)
    else:
        c.text(XO, 364, "30-day churn risk", mix(PINK, .5 + .5 * out), 13, True)
    if day < 90: c.text((XD + XO) / 2, 474, "waiting for day 90", mix(GREY, .75), 12)

    # Left panel: the same network unrolled over time.
    c.box(40, 500, 610, 770, PANEL, LINE, 1, 14)
    c.text(60, 524, "The same network, unrolled over time", size=15, bold=True, a="lm")
    c.text(60, 548, "Same weights every day. Only the memory h changes.", GREY, 13, a="lm")
    bx = [95, 185, 275, 375, 475, 555]
    mid = 3 < day < 89
    lab = ["1", "2", "3", str(day) if mid else "···", "89", "90"]
    cur = {1: 0, 2: 1, 3: 2, 89: 4, 90: 5}.get(day, 3)
    pm = lambda k, a: mix(k, a, PANEL)
    for i, x in enumerate(bx):
        a = 1 if i == cur else .55 if i < cur else .2
        c.box(x - 27, 605, x + 27, 655, pm(GREEN, .4 if i == cur else .12 if i < cur else .03), pm(GREEN, a), 2.2 if i == cur else 1.3)
        c.text(x, 630, "GRU", pm(WHITE, max(a, .35)), 13, True)
        c.arrow([(x, 694), (x, 657)], pm(BLUE, a))
        c.text(x, 708, "day " + lab[i] if lab[i] != "···" else "···", pm(BLUE, max(a, .45)), 12, i == cur)
        if i < 5: c.arrow([(x + 28, 630), (bx[i + 1] - 28, 630)], pm(GREEN, 1 if i < cur else .25), 2)
    c.arrow([(555, 604), (555, 580)], pm(PURPLE, 1 if day == 90 else .3), 2)
    c.text(547, 588, "h₉₀ to concat", pm(PURPLE, 1 if day == 90 else .45), 12, a="rm")
    for i in range(90):
        x = 62 + i * 5.87
        c.line([(x, 738), (x, 750)], pm(GREEN, 1 if i < day else .2), 2.6)

    # Right panel: the gates inside one layer.
    c.box(630, 500, 1160, 770, PANEL, LINE, 1, 14)
    c.text(650, 524, "Inside a GRU layer, on each day", size=15, bold=True, a="lm")
    hi = lambda *g: 1 if gate in g else .4
    yl, yb, bus = 580, 678, 728
    zx, rx, cx, px = 775, 885, 1005, 1005
    c.text(662, yl, "hₜ₋₁", pm(GREEN, hi(1, 2, 4)), 15, True)
    c.arrow([(685, yl), (zx - 14, yl)], pm(GREEN, hi(4)), 2)
    c.arrow([(zx + 14, yl), (px - 14, yl)], pm(GREEN, hi(4)), 2)
    c.arrow([(px + 14, yl), (1095, yl)], pm(GREEN, hi(4)), 2)
    c.text(1118, yl, "hₜ", pm(GREEN, hi(4)), 15, True)
    c.text(890, yl - 14, "kept memory", pm(GREEN, hi(4)), 12); c.text(1058, yl - 14, "new", pm(GREEN, hi(4)), 12)
    c.line([(662, yl + 14), (662, bus), (cx, bus)], pm(GREY, hi(1, 2, 3)), 1.5)
    c.text(648, bus + 20, "today: xₜ", pm(BLUE, hi(1, 2, 3)), 13, True, "lm")
    c.arrow([(720, bus + 20), (740, bus + 20), (740, bus + 2)], pm(BLUE, hi(1, 2, 3)))
    for x, g in ((zx, 4), (rx, 2), (cx, 3)): c.arrow([(x, bus), (x, yb + 19)], pm(GREY, hi(g, 1)))
    c.arrow([(zx, yb - 18), (zx, yl + 13)], pm(ORANGE, hi(4)), 2)
    c.arrow([(zx, 628), (cx - 26, 628)], pm(ORANGE, hi(4)), 2)
    c.arrow([(rx + 43, yb), (cx - 47, yb)], pm(PINK, hi(2, 3)), 2)
    c.arrow([(cx, yb - 18), (cx, 641)], pm(PURPLE, hi(3, 4)), 2)
    c.arrow([(cx, 616), (cx, yl + 13)], pm(PURPLE, hi(4)), 2)
    c.box(cx - 25, 616, cx + 25, 640, PANEL, pm(ORANGE, hi(4)), r=11); c.text(cx, 628, "× 1−z", pm(WHITE, hi(4)), 12)
    for x, s_ in ((zx, "×"), (px, "+")):
        c.circ(x, yl, 12, PANEL, pm(GREEN, hi(4))); c.text(x, yl, s_, pm(WHITE, hi(4)), 15, True)
    for x, w, n, kk, g in ((zx, 45, "Update z", ORANGE, (4,)), (rx, 42, "Reset r", PINK, (2,)), (cx, 46, "Candidate", PURPLE, (3,))):
        on = gate in g
        c.box(x - w, yb - 17, x + w, yb + 17, pm(kk, .4 if on else .08), pm(kk, 1 if on else .45), 2.2 if on else 1.3, 8)
        c.text(x, yb, n, pm(WHITE, 1 if on else .6), 12, True)
    c.text(1140, bus + 20, "hₜ = z · hₜ₋₁ + (1−z) · candidate", pm(WHITE, hi(4)), 12, a="rm")

    # Narration.
    c.box(40, 784, 1160, 866, PANEL, LINE, 1, 14)
    c.text(60, 805, f"STAGE {stage} / 5", GREEN, 12, True, "lm"); c.text(1140, 805, f"DAY {day:02d} / {WINDOW}   ·   {view['dates'][day - 1]}", WHITE, 13, True, "rm")
    c.text(170, 805, title, size=16, bold=True, a="lm")
    c.text(60, 829, l1, size=14, a="lm"); c.text(60, 850, l2, GREY, 13, a="lm")
    c.line([(40, 872), (40 + 1120 * prog, 872)], GREEN, 2)
    c.text(40, 887, "Sampled units  ·  Brightness shows actual activation magnitude  ·  Pulses illustrate flow", GREY, 11, a="lm")
    c.text(1160, 887, view["customer_id"] + "  /  SYNTHETIC ACCOUNT", GREY, 11, a="rm")
    return c.im.resize((W, H), Image.LANCZOS)


def storyboard(view):
    """Return one (scene, progress) pair per frame. Progress runs from 0 to 1 inside each scene."""
    scenes = []

    def add(n, scene):
        scenes.extend((scene, i / max(1, n - 1)) for i in range(n))

    T1 = (1, "Read the first day", "Day 1 enters with no history: the memory starts at zero.", "The signals pass through GRU 1 and then GRU 2, and each layer stores its own memory.")
    add(14, lambda u: dict(day=1, cap=T1, f_in=u, g1_day=0, g2_day=0))
    add(12, lambda u: dict(day=1, cap=T1, f_12=u, g2_day=0))
    add(18, lambda u: dict(day=1, cap=T1, loop=u * 1.24))
    G = "What should the network remember?"
    add(20, lambda u: dict(day=2, cap=(2, G, "Day 2 meets the memory of day 1.", "Every unit receives today's signals plus the previous state of all 128 units in its layer."), f_in=u, loop=u * 1.24, gate=1, g1_day=1, g2_day=1))
    add(26, lambda u: dict(day=2, cap=(2, G, "Reset gate: how much of the past matters for reading today?", f"Near 0 it ignores the old memory. Near 1 it uses it fully. Average across GRU 1 on this day: {view['reset'][1]:.2f}."), gate=2, g1_day=1, g2_day=1))
    add(24, lambda u: dict(day=2, cap=(2, G, "Candidate: a proposed new memory.", "It combines today's signals with the part of the past that the reset gate let through."), gate=3, g1_day=1, g2_day=1))
    add(30, lambda u: dict(day=2, cap=(2, G, "Update gate: keep the old memory or accept the new one?", f"Near 1 it keeps the previous state. Near 0 it replaces it. Average across GRU 1 on this day: {view['update'][1]:.2f}."), gate=4, g2_day=1, f_12=u))
    add(58, lambda u: dict(day=3 + round(86 * u), cap=(3, "Repeat for every day", "The same weights are applied again and again, one day at a time.", "Dense and output stay idle: only the memory moves forward."), f_in=(u * 7) % 1, f_12=(u * 7 + .5) % 1, loop=(u * 5) % 1.24))
    T4 = (4, "Join the memory with the account profile", "After day 90, the final memory of GRU 2 summarizes the whole history.", "It is concatenated with 58 account indicators, and all 186 values reach every dense neuron.")
    add(24, lambda u: dict(day=90, cap=T4, f_cat=u, f_ind=u))
    add(18, lambda u: dict(day=90, cap=T4, f_dense=u, dense=max(0, u * 2 - 1)))
    T5 = (5, "Estimate the risk", "One neuron combines the dense responses into a score. Calibration turns the score into a probability.", f"For account {view['customer_id']}, the estimated chance of cancellation in the next 30 days is {view['risk']}.")
    add(14, lambda u: dict(day=90, cap=T5, f_out=u, dense=1, out=max(0, u * 2 - 1)))
    add(28, lambda u: dict(day=90, cap=T5, dense=1, out=1))
    return scenes


def palette():
    """Ramps of every color over both backgrounds, leaving one index free for transparency."""
    colors = [BG, PANEL, LINE]
    for bg in (BG, PANEL):
        for c in (WHITE, GREY, BLUE, GREEN, PURPLE, ORANGE, PINK):
            colors += [mix(c, i / 17, bg) for i in range(1, 18)]
    image = Image.new("P", (1, 1))
    image.putpalette([v for c in list(dict.fromkeys(colors))[:255] for v in c])
    return image


def render(view, index):
    scenes = storyboard(view)
    scene, progress = scenes[index]
    options = scene(progress)
    return frame(view, options.pop("day"), *options.pop("cap"), prog=(index + 1) / len(scenes), **options)


def render_indexed(task):
    return render(*task).quantize(palette=palette(), dither=Image.Dither.NONE)


def prepare_view(obs):
    """Select the displayed units and convert them to plain values for the worker processes."""
    states, dense, usage = obs["states"], obs["dense"], obs["usage"]
    columns = [k for k, _ in INPUTS]
    pick = lambda total, n: torch.linspace(0, total - 1, steps=n).round().long()
    units = pick(states.size(-1), len(Y1))
    # Scale brightness for display only. The prediction uses the original activations.
    shown = usage[:, columns]
    start = date.fromisoformat(obs["window_start"])
    return {
        "customer_id": obs["customer_id"], "risk": f"{obs['risk']:.1%}",
        "parameters": obs["architecture"]["trainable_parameters"],
        "dates": [(start + timedelta(days=i)).isoformat() for i in range(WINDOW)],
        "usage": shown.tolist(), "inputs": (shown / usage.amax(dim=0).clamp_min(1)[columns]).tolist(),
        "gru1": states[:, 0, units].abs().tolist(), "gru2": states[:, 1, units].abs().tolist(),
        "dense": (dense / dense.max().clamp_min(0.001))[pick(len(dense), len(YD))].tolist(),
        "reset": obs["gates"]["reset"], "update": obs["gates"]["update"],
    }


def draw_network(obs, fps=9):
    """Tell the story of one prediction in five stages."""
    if not 1 <= fps <= 50:
        raise ValueError("Use a frame rate from 1 to 50.")
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    view = prepare_view(obs)
    scenes = storyboard(view)
    frames = len(scenes)
    with Pool(min(4, os.cpu_count() or 1)) as pool:
        gif_frames = pool.map(render_indexed, [(view, i) for i in range(frames)], chunksize=8)
    render(view, frames - 1).save(assets / "gru-network.png", optimize=True)

    destination = assets / "gru-network-unrolled.gif"
    temporary = assets / "gru-network-unrolled.rendering.gif"
    gif_frames[0].save(temporary, save_all=True, append_images=gif_frames[1:], loop=0,
                       duration=round(100 / fps) * 10, optimize=True, disposal=1)
    with Image.open(temporary) as gif:
        saved_frames = gif.n_frames
        duration = sum(f.info["duration"] for f in ImageSequence.Iterator(gif))
    temporary.replace(destination)
    metadata = {k: obs[k] for k in ("customer_id", "reference", "window_start", "risk", "logit", "architecture")}
    metadata.update(model_name=MODEL_NAMES["gru"], description=GRU_DESCRIPTION,
                    rendered_frames=frames, gif_frames=saved_frames, requested_fps=fps,
                    duration_seconds=duration/1000, dimensions=[W, H],
                    stages=list(dict.fromkeys(scene(u)["cap"][1] for scene, u in scenes)),
                    visible_units=[len(YI), len(Y1), len(Y2), len(YD), 1],
                    day_2_gate_averages={k: obs["gates"][k][1] for k in ("reset", "update")},
                    activations="Brightness reflects hidden-state magnitude in the GRUs and ReLU output in the dense layer.",
                    scope="A prediction shown with sampled units. Schematic connections and pulses illustrate data flow.",
                    prediction_checked_against_csv=True)
    (assets / "gru-network.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GIF ready: {destination.stat().st_size / 1024**2:.2f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, default=9)
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.perf_counter()
    draw_network(observe_network(), args.fps)
    print(f"Animation rendering time: {time.perf_counter() - start:.1f}s", flush=True)
