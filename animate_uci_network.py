"""Animate one test customer's forward pass through the trained PyTorch MLP.

Run python animate_uci_network.py after the UCI experiment. The model supplies
the numbers. The pulses and gradual reveals slow down one prediction for study.
"""
import csv
import io
import json
import math
import zipfile
from itertools import accumulate

import torch
from PIL import Image, ImageSequence

from experiment_uci_churn import FEATURES, OUT, create_model
from network_canvas import (W, H, BG, PANEL, LINE, WHITE, GREY, BLUE, GREEN, PURPLE,
                            ORANGE, PINK, Canvas, mix, palette)


ASSETS = OUT.parents[1] / "assets"
# Keep the original feature order. Short labels leave room for the scaled values.
LABELS = ("Failed calls", "Complaint", "Months subscribed", "Charge level",
          "Seconds of use", "Call frequency", "SMS frequency", "Distinct numbers", "Tariff plan")
# Each frame lasts six GIF clock ticks. The last stage holds the decision for reading.
FRAME_MS = 60
INTRO = 44
LENGTHS = (37, 42, 55, 55, 64, 65)
ENDS = tuple(accumulate(LENGTHS))
TOTAL = INTRO + ENDS[-1]
XI, X1, X2, XS, XP = 332, 530, 723, 894, 1080
MID = 321
SHOWN = (10, 8)


def sample_units(values, count):
    """Mix strong activations with evenly spaced examples from the other units."""
    strongest = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:count // 2]
    others = [i for i in range(len(values)) if i not in strongest]
    slots = count - len(strongest)
    return sorted(strongest + [others[i * len(others) // slots] for i in range(slots)])


@torch.inference_mode()
def observe():
    """Reproduce a saved alert, retaining all intermediate values for the diagram."""
    saved = torch.load(OUT / "mlp.pt", weights_only=True, map_location="cpu")
    if saved["model"] != "mlp" or saved["features"] != FEATURES:
        raise ValueError("The saved model and feature order must match the UCI experiment.")
    model = create_model("mlp").eval()  # Dropout is disabled during prediction.
    model.load_state_dict(saved["state"])

    # Keep the original example selection. The outcome is never an input.
    with (OUT / "test_predictions_mlp.csv").open(encoding="utf-8", newline="") as file:
        alerts = [r for r in csv.DictReader(file) if r["actual_churn"] == "1" and r["alert"] == "1"]
    prediction = min(alerts, key=lambda r: abs(float(r["predicted_probability"]) - .8))
    row = int(prediction["source_row"])
    with zipfile.ZipFile(OUT / "source.zip") as archive, archive.open("Customer Churn.csv") as file:
        reader = csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig"))
        reader.fieldnames = [" ".join(name.split()) for name in reader.fieldnames]
        record = next(r for i, r in enumerate(reader, start=1) if i == row)

    raw = torch.tensor([[float(record[name]) for name in FEATURES]])
    x = (raw - saved["mean"]) / saved["std"]
    first = model[1](model[0](x))
    second = model[4](model[3](model[2](first)))
    logit = model[5](second)
    probability = float(logit.sigmoid())
    torch.testing.assert_close(logit, model(x))
    cutoff = float(saved["cutoff"])
    if (not math.isclose(probability, float(prediction["predicted_probability"]), abs_tol=1e-6)
            or int(record["Churn"]) != int(prediction["actual_churn"])
            or int(probability >= cutoff) != int(prediction["alert"])):
        raise ValueError("The illustrated probability, outcome or alert differs from the test CSV.")

    values = [a[0].tolist() for a in (x, first, second, logit)]
    widths = [len(v) for v in values]
    if widths != [9, 64, 32, 1]:
        raise ValueError("Update the diagram for the new MLP architecture.")
    samples = [sample_units(v, n) for v, n in zip(values[1:3], SHOWN)]
    active = [sum(a > 0 for a in layer) for layer in values[1:3]]
    evidence = {
        "source_row": row, "actual_churn": int(record["Churn"]), "probability": probability,
        "cutoff": cutoff, "flagged": probability >= cutoff, "architecture": widths,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "logit": float(logit), "displayed_hidden_units": list(SHOWN),
        "active_hidden_units": active, "hidden_unit_indices_zero_based": samples,
        "selection": "Correct alerts in the test set, choosing the probability closest to 80%.",
        "prediction_checked_against_csv": True,
    }
    return {
        "evidence": evidence, "raw": raw[0].tolist(), "values": values,
        "units": [list(range(9)), *samples, [0]],
        "weights": [model[i].weight.tolist() for i in (0, 3, 5)],
    }


def ramp(t, start=0., end=1.):
    """Interpolate only the graphics. The model values stay fixed."""
    u = min(1., max(0., (t - start) / (end - start)))
    return u * u * (3 - 2 * u)


def positions(n):
    return [MID] if n == 1 else [MID - 136 + 272 * i / (n - 1) for i in range(n)]


def pulse(c, start, end, t, color, intensity=1.):
    """A moving point with a fading tail along a connection."""
    if not 0 < t < 1:
        return
    x0, y0 = start
    x1, y1 = end

    def point(u):
        return x0 + (x1 - x0) * u, y0 + (y1 - y0) * u

    for i in range(4, 0, -1):
        c.line([point(max(0., t - .05 * i)), point(max(0., t - .05 * (i - 1)))],
               mix(color, intensity * (1 - i * .19)), 2)
    x, y = point(t)
    c.circ(x, y, 6, mix(color, intensity * .21))
    c.circ(x, y, 4.5, mix(color, intensity * .49))
    c.circ(x, y, 3.3, mix(color, intensity))
    c.circ(x, y, 1.9, mix(WHITE, intensity))


def draw_header(c, evidence):
    c.text(40, 40, "Artificial Neural Network (MLP)", WHITE, 28, True, "lm")
    c.text(40, 74, "Multilayer perceptron   ·   From nine months of customer activity to a churn prediction",
           GREY, 15, a="lm")
    c.text(1160, 40, f"{evidence['trainable_parameters']:,}", WHITE, 22, a="rm")
    c.text(1160, 70, "trainable parameters", GREY, 13, a="rm")
    c.line([(40, 96), (1160, 96)], LINE)
    for x, title, sub, color in [
        (127, "Customer data", "Months 1–9", WHITE),
        (XI - 15, "Input", "9 scaled values", BLUE),
        (X1, "Hidden 1", "64 neurons · ReLU", GREEN),
        (X2, "Hidden 2", "32 neurons · ReLU", PURPLE),
        (XS, "Score", "Weighted sum", ORANGE),
        (XP, "Churn risk", "Month 12", PINK),
    ]:
        c.text(x, 122, title, color, 18, True)
        c.text(x, 146, sub, GREY, 14)


def draw_inputs(c, view, time):
    # Follow the record down the rows, then reveal the nine z-scores in a wave.
    for i, (name, raw, value, y) in enumerate(zip(LABELS, view["raw"], view["values"][0], positions(9))):
        scan = time - .092 * i
        flash = math.exp(-((scan - .12) / .12) ** 2)
        ready = ramp(scan, -.06, .17)
        if flash > .01:
            c.box(32, y - 15, 225, y + 15, mix(BLUE, .15 * flash), r=6)
            c.box(32, y - 10, 35, y + 10, mix(BLUE, flash), r=1)
        c.text(42, y, name, mix(WHITE, .55 + .25 * ready + .2 * flash), 14, a="lm")
        c.text(215, y, f"{raw:,.0f}", mix(WHITE, .6 + .4 * ready), 15, True, "rm")
        progress = (time - 1 - .074 * i) / .30
        lit = ramp(progress, .44, 1.)
        c.arrow([(229, y), (251, y)], mix(BLUE, .3 + .5 * lit), 1.3, 6)
        pulse(c, (229, y), (254, y), progress, BLUE)
        text = f"{value:+.2f}" if lit > .1 else "—"
        c.text(307, y, text, mix(BLUE, .48 + .52 * lit), 14, True, "rm")
        brightness = lit * (.3 + .65 * min(1, abs(value)))
        c.circ(XI, y, 10, mix(BLUE, .09 + brightness), mix(BLUE, .6 + lit))
    c.text(126, 495, "Recorded values", GREY, 13)
    c.text(XI - 15, 495, "Standardized", BLUE, 13)


def draw_edges(c, view, layer, time, overview):
    """Connect the sampled units and animate the largest weighted inputs per destination."""
    xa, xb = (XI, X1, X2, XS)[layer:layer + 2]
    sources, targets = view["units"][layer:layer + 2]
    color = (BLUE, GREEN, PURPLE)[layer]
    values, weights = view["values"][layer], view["weights"][layer]
    # The pulse is a schematic of propagation. The magnitudes come from |input * weight|.
    phase = time - (2 + layer)
    strength = 1. if overview is not None else ramp(phase, -.08, .06) * (1 - ramp(phase, .80, 1.05))
    packets = []
    for j, (target, y2) in enumerate(zip(targets, positions(len(targets)))):
        magnitudes = [abs(values[s] * weights[target][s]) for s in sources]
        maximum = max(max(magnitudes), 1e-8)
        strongest = sorted(range(len(sources)), key=magnitudes.__getitem__, reverse=True)
        paths = strongest[:2 if layer < 2 else 6]
        for i, y1 in enumerate(positions(len(sources))):
            relative = magnitudes[i] / maximum
            a, b = (xa, y1), (xb, y2)
            alpha = .10 + relative * (.09 + .15 * ramp(phase, 0, .5))
            c.line([a, b], mix(color, alpha), .75 if relative < .7 else 1.2)
            if i in paths and relative > 0 and strength > 0:
                # Stagger arrivals so each destination lights as its first packet arrives.
                delay = .36 * j / max(1, len(targets) - 1) + .05 * paths.index(i)
                u = (phase - delay) / (.36 if layer < 2 else .27)
                if overview is not None:
                    # Open with the whole path in motion, including in the GitHub thumbnail.
                    u = (1.85 * overview + .78 - layer * .21 - 2.3 * delay) % 1
                packets.append((a, b, u, strength * (.68 + .32 * relative)))
    for a, b, u, intensity in packets:
        pulse(c, a, b, u, color, intensity)
        if layer < 2 and overview is None:
            pulse(c, a, b, u - .55, color, intensity * .76)


def draw_hidden(c, view, layer, time):
    x, color = [(X1, GREEN), (X2, PURPLE)][layer - 1]
    units, values = view["units"][layer], view["values"][layer]
    phase = time - 1 - layer
    peak = max(max(values), 1e-8)
    c.box(x - 22, 163, x + 22, 479, None, mix(color, .35 + .38 * ramp(phase, 0, .5)), 1.4, 21)
    for i, (unit, y) in enumerate(zip(units, positions(len(units)))):
        arrival = phase - .36 * i / (len(units) - 1)
        on = ramp(arrival, .31, .45)
        flash = math.exp(-((arrival - .39) / .075) ** 2)
        brightness = math.sqrt(values[unit] / peak)
        if flash > .02:
            c.circ(x, y, 11 + flash * 5, None, mix(color, .75 * flash))
        c.circ(x, y, 10 + 1.5 * flash, mix(color, .08 + .85 * on * brightness),
               mix(color, .42 + .55 * on + .32 * flash), 1.5)
        if brightness * on > 0:
            c.circ(x, y, 3.5 * brightness * on, mix(WHITE, .86 * brightness * on, color))
    c.text(x, 495, f"{len(units)} of {len(values)} shown", color, 13)


def curve_position(evidence, time):
    """Keep the moving dot on the sigmoid and the dial synchronized."""
    limit = max(4, math.ceil(abs(evidence["logit"])))
    z = -limit + (limit + evidence["logit"]) * ramp(time, 4.49, 4.94)
    return limit, z, 1 / (1 + math.exp(-z))


def draw_output(c, evidence, time):
    """The amber score is an unrestricted logit. Only the sigmoid produces a risk."""
    arrive = ramp(time, 4.23, 4.48)
    c.circ(XS, MID, 34, BG, mix(ORANGE, .24 + .36 * arrive), 1)
    c.circ(XS, MID, 28, mix(ORANGE, .10 + .25 * arrive), mix(ORANGE, .6 + .4 * arrive), 2)
    c.text(XS, MID, "Σ", mix(ORANGE, .7 + .3 * arrive), 26, True)
    score = f"{evidence['logit']:+.3f}" if arrive > .1 else "—"
    c.text(XS, MID + 58, score, mix(ORANGE, .5 + .5 * arrive), 21, True)
    c.text(XS, MID + 83, "Logit", GREY, 14)
    c.arrow([(XS + 36, MID), (XP - 82, MID)], mix(ORANGE, .4 + .6 * arrive))
    pulse(c, (XS + 36, MID), (XP - 82, MID), (time - 4.31) / .18, ORANGE)

    # A 270-degree dial fills up to the prediction. The pointer marks the fixed cutoff.
    risk = evidence["probability"]
    tip = curve_position(evidence, time)[2] if time > 4.49 else 0.
    y = MID
    c.arc(XP, y, 69, 135, 405, LINE, 8)
    for i in range(21):
        a = math.radians(135 + 270 * i / 20)
        length = 7 if i % 5 == 0 else 4
        mark = [(XP + r * math.cos(a), y + r * math.sin(a)) for r in (73, 73 + length)]
        c.line(mark, PINK if i / 20 < tip else mix(GREY, .65), 1.5)
    if tip > .001:
        angle = 135 + 270 * tip
        c.arc(XP, y, 72, 135, angle, mix(PINK, .19), 14)
        c.arc(XP, y, 69, 135, angle, PINK, 8)
        a = math.radians(angle)
        c.circ(XP + 65 * math.cos(a), y + 65 * math.sin(a), 5, WHITE, PINK)
    if time >= 4.94:
        c.text(XP, y - 4, f"{risk:.2%}", PINK, 23, True)
    else:
        c.text(XP, y - 5, "p", mix(PINK, .72), 30, True)
    c.text(XP, y + 22, "Probability", GREY, 13)
    c.text(XP - 54, y + 63, "0%", GREY, 12)
    c.text(XP + 54, y + 63, "100%", GREY, 12)
    if time >= 5:
        a = math.radians(135 + 270 * evidence["cutoff"])
        c.line([(XP + r * math.cos(a), y + r * math.sin(a)) for r in (58, 79)], ORANGE, 3)
    if time >= 5.26:
        glow = math.exp(-((time - 5.36) / .12) ** 2)
        c.box(XP - 67, 418, XP + 67, 454, mix(PINK, .13 + glow * .18), PINK, 1.5, 18)
        c.text(XP, 436, "Churn alert", PINK, 16, True)
    else:
        c.text(XP, 436, "Awaiting decision", GREY, 14)


def draw_activations(c, view, time):
    """The main drawing samples neurons. These grids show every ReLU output."""
    c.box(40, 518, 600, 750, PANEL, LINE, 1, 14)
    c.text(61, 545, "Inside the hidden layers", WHITE, 18, True, "lm")
    c.text(61, 573, "ReLU keeps positive values and sets all others to zero.", GREY, 15, a="lm")
    for layer, left, cols, color in [(1, 62, 16, GREEN), (2, 418, 8, PURPLE)]:
        values = view["values"][layer]
        peak = max(max(values), 1e-8)
        phase = time - 1 - layer
        c.text(left, 612, f"Layer {layer}", color, 15, True, "lm")
        count = view["evidence"]["active_hidden_units"][layer - 1]
        label = f"{count} / {len(values)}" if phase >= .87 else f"– / {len(values)}"
        c.text(left + cols * 20 - 4, 612, label, WHITE, 14, True, "rm")
        for i, value in enumerate(values):
            row, col = divmod(i, cols)
            x, y = left + col * 20, 632 + row * 20
            t = phase - .40 * col / (cols - 1) - .026 * row
            reveal = ramp(t, .31, .40)
            glow = math.exp(-((t - .37) / .06) ** 2)
            magnitude = math.sqrt(value / peak)
            fill = mix(color, reveal * (.22 + .78 * magnitude) if value > 0 else 0, PANEL)
            outline = mix(color, .62 * glow + reveal * (.23 + .45 * magnitude), LINE)
            c.box(x, y, x + 15, y + 15, fill, outline, 1.2, 3)
    c.line([(396, 603), (396, 710)], LINE)
    c.text(61, 729, "Filled squares show active neurons. Brighter means stronger.", GREY, 14, a="lm")


def draw_sigmoid(c, evidence, time):
    """Plot the actual sigmoid, with a guide for the cutoff chosen on validation."""
    c.box(620, 518, 1160, 750, PANEL, LINE, 1, 14)
    c.text(641, 545, "From score to probability", WHITE, 18, True, "lm")
    c.text(641, 573, "The sigmoid maps any score to a value between 0 and 1.", GREY, 15, a="lm")
    left, right, top, bottom = 687, 1010, 603, 709
    limit, until, current = curve_position(evidence, time)
    cutoff, risk = evidence["cutoff"], evidence["probability"]

    def px(score):
        return left + (right - left) * (.5 + score / (2 * limit))

    def py(probability):
        return bottom - (bottom - top) * probability

    for p in (0, 1):
        c.text(left - 9, py(p), f"{p:.0%}", GREY, 12, a="rm")
        c.line([(left, py(p)), (right, py(p))], LINE)
    for z in (-limit, 0, limit):
        c.line([(px(z), top), (px(z), bottom)], LINE)
        if z != 0 or time < 4.94:
            c.text(px(z), 729, str(z), GREY, 13)
    if time >= 4.94:
        c.text(px(0), 729, f"Score {evidence['logit']:+.3f}", ORANGE, 14, True)

    # Trace the curve to the actual score, then reveal its horizontal probability guide.
    scores = [limit * (i / 100 - 1) for i in range(201)]
    points = [(px(z), py(1 / (1 + math.exp(-z)))) for z in scores]
    c.line(points, mix(PINK, .50, PANEL), 2.5)
    cutoff_y = py(cutoff)
    for x0 in range(left, right, 10):
        c.line([(x0, cutoff_y), (x0 + 5, cutoff_y)], mix(ORANGE, .55 + .45 * ramp(time, 5, 5.2), PANEL), 1.5)
    if time > 4.49:
        x, y = px(until), py(current)
        trace = [p for p in points if p[0] < x] + [(x, y)]
        if len(trace) > 1:
            c.line(trace, PINK, 3.3)
        c.line([(x, bottom), (x, y)], mix(ORANGE, .8, PANEL), 1.5)
        c.circ(x, y, 9, mix(PINK, .35, PANEL))
        c.circ(x, y, 5.5, WHITE, PINK, 2)
    if time >= 4.94:
        c.line([(x + 7, py(risk)), (right, py(risk))], PINK, 1.5)
    for y, name, text, color in [(609, "Prediction", f"{risk:.2%}" if time >= 4.94 else "—", PINK),
                                 (675, "Alert cutoff", f"{cutoff:.2%}", ORANGE)]:
        c.text(1036, y, name, GREY, 14, a="lm")
        c.text(1036, y + 25, text, color, 21, True, "lm")


def draw_caption(c, evidence, stage, t, frame):
    """Explain each step and reveal the observed outcome only after the decision."""
    captions = [
        ("Read one customer record",
         "Nine measurements summarize the first nine months. The model cannot see the outcome at month 12."),
        ("Put the inputs on the same scale",
         "For each value, subtract the training mean and divide by the training standard deviation."),
        ("Detect patterns in the nine inputs",
         "Each of the 64 neurons adds up its weighted inputs and a bias. ReLU passes positive results onward."),
        ("Combine those patterns",
         "Each of the 32 neurons receives all 64 outputs from the first layer and applies its own weights and bias."),
        ("Estimate the chance of churn",
         "The output neuron combines 32 values into one score. Follow the pink curve to read the probability."),
        ("Compare the prediction with the alert cutoff",
         f"The predicted risk of {evidence['probability']:.2%} exceeds the {evidence['cutoff']:.2%} cutoff chosen on validation data."),
    ]
    if stage is None:
        label, color = "OVERVIEW", GREEN
        title = "How does the network predict churn?"
        detail = "Follow one customer through the network, from nine measurements to a single probability."
    else:
        title, detail = captions[stage]
        label = f"STEP {stage + 1} / 6"
        color = (BLUE, BLUE, GREEN, PURPLE, ORANGE, PINK)[stage]
    c.box(40, 765, 1160, 854, PANEL, LINE, 1, 14)
    c.text(61, 792, label, color, 14, True, "lm")
    c.text(173, 792, title, WHITE, 18, True, "lm")
    c.text(61, 828, detail, WHITE, 16, a="lm")
    if stage == 5 and t >= .49:
        c.text(1138, 792, "✓   Customer cancelled", GREEN, 16, True, "rm")
    else:
        c.text(1138, 792, f"UCI IRANIAN CHURN   /   ROW {evidence['source_row']}", GREY, 13, True, "rm")
    for i, end in enumerate(ENDS):
        start = end - LENGTHS[i]
        x = 40 + i * 188
        c.line([(x, 865), (x + 180, 865)], LINE, 3)
        progress = min(1, max(0, (frame + 1 - start) / LENGTHS[i]))
        if progress:
            c.line([(x, 865), (x + 180 * progress, 865)], color if i == stage else GREEN, 3)
    c.text(40, 885, "Pulses illustrate data flow. The values come from the trained network.", GREY, 13, a="lm")
    c.text(1160, 885, "PYTORCH   /   TEST PREDICTION", GREY, 12, True, "rm")


def draw_frame(view, frame):
    """A single time coordinate keeps the pulses, panels and captions synchronized."""
    frame -= INTRO
    if frame < 0:
        stage, t, time = None, (frame + INTRO) / INTRO, 6.
    else:
        stage = next(i for i, end in enumerate(ENDS) if frame < end)
        t = (frame - ENDS[stage] + LENGTHS[stage]) / (LENGTHS[stage] - 1)
        time = stage + t
    c = Canvas()
    evidence = view["evidence"]
    draw_header(c, evidence)
    for layer in range(3):
        draw_edges(c, view, layer, time, t if stage is None else None)
    draw_inputs(c, view, time)
    for layer in (1, 2):
        draw_hidden(c, view, layer, time)
    draw_output(c, evidence, time)
    draw_activations(c, view, time)
    draw_sigmoid(c, evidence, time)
    draw_caption(c, evidence, stage, t, frame)
    return c.im.resize((W, H), Image.Resampling.LANCZOS)


def render():
    """Build the README assets, checking the GIF before replacing the previous one."""
    view = observe()
    ASSETS.mkdir(exist_ok=True)
    temporary = ASSETS / "uci-network.rendering.gif"

    def frames():
        for index in range(TOTAL):
            yield draw_frame(view, index).quantize(palette=palette(), dither=Image.Dither.NONE)

    sequence = frames()
    next(sequence).save(temporary, save_all=True, append_images=sequence, loop=0,
                        duration=FRAME_MS, optimize=True, disposal=1)
    with Image.open(temporary) as gif:
        duration = sum(f.info["duration"] for f in ImageSequence.Iterator(gif))
        if gif.size != (W, H) or gif.n_frames != TOTAL or duration != TOTAL * FRAME_MS:
            raise ValueError("Unexpected GIF dimensions or timing.")
    temporary.replace(ASSETS / "uci-network.gif")
    draw_frame(view, TOTAL - 1).save(ASSETS / "uci-network.png", optimize=True)
    evidence = dict(view["evidence"], gif_frames=TOTAL, duration_seconds=duration / 1000,
                    dimensions=[W, H])
    (ASSETS / "uci-network.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"MLP animation ready. {TOTAL} frames, {duration / 1000:.2f} seconds.")


if __name__ == "__main__":
    render()
