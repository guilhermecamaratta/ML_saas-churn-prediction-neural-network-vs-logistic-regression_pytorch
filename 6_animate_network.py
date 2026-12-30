"""Animate a prediction using real activations from the trained recurrent neural network.

PyTorch computes the hidden states. Pillow draws the neurons and writes the GIF.
The animation follows one account through inference.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
import time
from datetime import date, timedelta
from itertools import islice

import torch
from matplotlib import get_data_path
from PIL import Image, ImageColor, ImageDraw, ImageFont, ImageSequence

from evaluation import calibrate
from configuration import ROOT, DATA, CACHE, MODELS, RESULTS, WINDOW, MODEL_NAMES, GRU_DESCRIPTION
from data import summarize_window
from models import create_model, describe_model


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
    if saved["configuration"]["layers"] != 2:
        raise ValueError("This diagram represents two GRU layers. Update the layout for a different architecture.")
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
        "states": torch.stack(states).clone(),
        "usage": torch.expm1(log_history).round().long(), "dense": dense_activation.clone(),
        "architecture": describe_model(model), "configuration": saved["configuration"],
    }


# Show a fixed sample of the units so readers can follow individual connections
# while the network is processing each day.
COLORS = ("#62CAFF", "#65E5CA", "#B6A1FF", "#FFC67A", "#FF93AA")
BACKGROUND = "#0B1222"
LIGHT = "#F2F6FF"
TEXT = "#B5C5DB"
X = (219, 471, 723, 975, 1245)
WIDTH, HEIGHT = 1440, 830
INPUTS = ((0, "Active users"), (1, "Sessions"), (2, "Core actions"),
            (6, "Tickets opened"), (9, "Days since use"))


def blend(start, end, fraction):
    a, b = ImageColor.getrgb(start), ImageColor.getrgb(end)
    return tuple(round(x + (y - x) * fraction) for x, y in zip(a, b))


@lru_cache(maxsize=None)
def font(size, style="normal"):
    # Matplotlib ships these fonts across Windows, macOS and Linux.
    files = {"normal": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf",
                "mono": "DejaVuSansMono.ttf"}
    path = Path(get_data_path()) / "fonts" / "ttf" / files[style]
    return ImageFont.truetype(str(path), size)


def write_text(d, x, y, phrase, size=20, color=LIGHT, style="normal", anchor="lm"):
    d.text((x, y), phrase, fill=color, font=font(size, style), anchor=anchor)


def circle(d, x, y, radius, **options):
    d.ellipse((x - radius, y - radius, x + radius, y + radius), **options)


def positions(quantity, x, step):
    return [(x, int(374 + (i - (quantity - 1) / 2) * step)) for i in range(quantity)]


def network_background(obs, columns):
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    d = ImageDraw.Draw(image)
    for y in range(HEIGHT):
        d.line((0, y, WIDTH, y), fill=blend("#101D32", "#080E1C", y / HEIGHT))
    write_text(d, 50, 32, "SAAS CHURN LAB   /   PYTORCH", 16, COLORS[0], "mono")
    write_text(d, 48, 87, MODEL_NAMES["gru"], 43, style="bold")
    write_text(d, 51, 132, "Gated Recurrent Unit  ·  A recurrent neural network", 21, TEXT)
    total = obs["architecture"]["trainable_parameters"]
    write_text(d, 1388, 73, f"{total:,}", 32, LIGHT, "mono", "rm")
    write_text(d, 1388, 116, "trainable parameters", 18, TEXT, anchor="rm")
    d.line((50, 156, 1390, 156), fill="#304059")
    # A continuous mesh shows that a unit receives multiple inputs.
    for x in range(65, 1390, 26):
        for y in range(245, 545, 26):
            d.point((x, y), fill="#33415B")
    for i, (name, detail) in enumerate(zip(
        ("Input", "GRU 1", "GRU 2", "Dense layer", "Output"),
        ("11 daily signals", *[f"{p['units']} units" for p in obs["architecture"]["parts"][:2]],
         f"{len(obs['dense'])} neurons", "1 neuron"))):
        write_text(d, X[i], 187, name, 26, COLORS[i], "bold", "mm")
        write_text(d, X[i], 216, detail, 18, TEXT, anchor="mm")
    # Render connections at double resolution to smooth the diagonal lines.
    wires = Image.new("RGBA", (WIDTH * 2, HEIGHT * 2))
    f = ImageDraw.Draw(wires)
    for i, (source, destination) in enumerate(zip(columns, columns[1:])):
        for j, (x, y) in enumerate(source):
            for k, (u, v) in enumerate(destination):
                color = blend(COLORS[i], COLORS[i + 1], 0.6)
                f.line((2*x, 2*y, 2*u, 2*v), fill=(*color, 166 if (j + k) % 3 == 0 else 90), width=2)
    # The returning arrows carry today's memory into tomorrow.
    for i in (1, 2):
        x, y = columns[i][0]
        f.arc((2*(x-36), 2*(y-27), 2*(x+1), 2*(y+4)), 50, 331,
              fill=COLORS[i], width=3)
        f.polygon([(2*(x-1), 2*(y-10)), (2*(x-10), 2*(y-14)),
                   (2*(x-4), 2*(y-19))], fill=COLORS[i])
    image = Image.alpha_composite(image.convert("RGBA"), wires.resize(image.size, Image.Resampling.LANCZOS)).convert("RGB")
    d = ImageDraw.Draw(image)
    # The account summary enters the dense layer on a separate path.
    dense_y = columns[3][-1][1]
    d.line((808, 548, X[3], 548, X[3], dense_y + 18), fill=COLORS[3], width=2)
    d.polygon([(X[3], dense_y + 12), (X[3]-5, dense_y + 22), (X[3]+5, dense_y + 22)], fill=COLORS[3])
    write_text(d, 793, 548, "+ 58 account indicators", 19, COLORS[3], anchor="rm")
    d.rounded_rectangle((42, 583, 1398, 783), radius=20, fill="#142235", outline="#364961", width=1)
    write_text(d, 51, 807, "Sampled units  ·  Brightness shows activation magnitude  ·  Pulses illustrate flow", 17, TEXT)
    write_text(d, 1390, 807, obs["customer_id"] + "  /  SYNTHETIC ACCOUNT", 16, TEXT, "mono", "rm")
    return image


def draw_network(obs, frames=300, fps=10):
    """Tell the story of one prediction in five scenes."""
    if frames < 5 or not 1 <= fps <= 100:
        raise ValueError("Use at least five frames and a frame rate from 1 to 100.")
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    states, dense = obs["states"], obs["dense"]
    quantities = [5, min(7, states.size(-1)), min(7, states.size(-1)), min(5, len(dense)), 1]
    columns = [positions(n, x, step) for n, x, step in zip(quantities, X, (54, 39, 39, 54, 0))]
    indices = [torch.linspace(0, total-1, steps=n).round().long()
               for total, n in zip((states.size(-1), states.size(-1), len(dense)), quantities[1:4])]
    background = network_background(obs, columns)
    risk = f"{obs['risk']:.1%}"
    scenes = [
        ("What happened today?",
         "The account produces 11 daily signals. Five are shown on the left in their original units.",
         "The network receives normalized signals starting on the first day of the window."),
        ("What should the network remember?",
         "The first GRU combines today's signals with yesterday's memory.",
         "The update gate controls how much of the previous state carries over."),
        ("How does the network summarize 90 days?",
         "The second GRU reads the first layer's state and updates its own memory each day.",
         "After day 90, its 128 hidden values summarize the account's activity sequence."),
        ("Where does the account profile come in?",
         "The network joins the 128 final memory values with 58 indicators, including plan and usage trends.",
         "The dense layer reads all 186 values. ReLU passes positive responses and sets negative ones to zero."),
        ("How likely is cancellation?",
         "One neuron combines the dense responses into a score. Calibration turns the score into a probability.",
         f"For account {obs['customer_id']}, the estimated chance of cancellation in the next 30 days is {risk}."),
    ]
    start = date.fromisoformat(obs["window_start"])
    # Scale brightness for display only. The prediction uses the original activations.
    usage = obs["usage"]
    scale = usage.amax(dim=0).clamp_min(1)
    dense_intensity = dense / dense.max().clamp_min(0.001)
    gif_frames = []
    for q in range(frames):
        pos = 5 * q / frames
        stage = int(pos)
        # Both GRU layers run every day. The spotlight moves between layers midway
        # through the history while the network follows a single chronological sequence.
        day = round(min(1., max(0., (pos-1) / 2)) * (WINDOW-1))
        image = background.copy()
        d = ImageDraw.Draw(image)
        accent = COLORS[stage]
        for i, points in enumerate(columns[:-1]):
            if (i < 2 and stage in (1, 2)) or (i == 2 and stage == 3) or (i == 3 and stage == 4):
                destination = columns[i+1]
                for j, (x, y) in enumerate(points):
                    u, v = destination[(2*j + q//16) % len(destination)]
                    t = ((q % 16) / 16 + j / len(points)) % 1
                    px, py = x + (u-x)*t, y + (v-y)*t
                    tail = max(0., t-0.09)
                    d.line((x + (u-x)*tail, y + (v-y)*tail, px, py),
                           fill=blend(BACKGROUND, COLORS[i+1], 0.75), width=2)
                    circle(d, px, py, 3, fill=COLORS[i+1])
        for i, points in enumerate(columns):
            for j, (x, y) in enumerate(points):
                if i == 0:
                    k, label = INPUTS[j]
                    value = int(usage[day, k])
                    intensity = float(usage[day, k] / scale[k])
                    write_text(d, x-22, y, f"{label}  {value}", 17, TEXT, anchor="rm")
                elif i < 3:
                    intensity = float(states[day, i-1, indices[i-1][j]].abs()) if stage >= 1 else 0.
                elif i == 3:
                    intensity = float(dense_intensity[indices[2][j]]) if stage >= 3 else 0.
                else:
                    intensity = float(stage == 4)
                radius = 33 if i == 4 else 12
                color = COLORS[i]
                circle(d, x, y, radius+6, fill=blend(BACKGROUND, color, 0.17 if i == stage else 0.08))
                circle(d, x, y, radius, fill=blend(BACKGROUND, color, 0.19 + 0.77 * intensity), outline=color, width=2)
                if i == 4:
                    write_text(d, x, y, "p", 30, BACKGROUND if stage == 4 else color, "bold", "mm")
        write_text(d, X[-1], 444, risk if stage == 4 else "30-day risk",
                 39 if stage == 4 else 19, COLORS[-1], "bold", "mm")
        if stage == 4:
            write_text(d, X[-1], 486, "in the next 30 days", 18, TEXT, anchor="mm")
        title, first_line, second_line = scenes[stage]
        write_text(d, 72, 612, f"STAGE 0{stage+1} / 05", 17, accent, "mono")
        date_label = (start + timedelta(days=day)).strftime("%Y-%m-%d")
        write_text(d, 1362, 612, f"DAY {day+1:02d} / {WINDOW}   ·   {date_label}", 18, TEXT, "mono", "rm")
        write_text(d, 71, 658, title, 33, LIGHT, "bold")
        write_text(d, 72, 708, first_line, 21, LIGHT)
        write_text(d, 72, 743, second_line, 21, TEXT)
        for i in range(5):
            x = 73 + 260*i
            d.line((x, 767, x+245, 767), fill=COLORS[i] if i <= stage else "#304158", width=3)
        if q == frames-1:
            image.save(assets / "gru-network.png")
        # Use one palette to keep colors stable across frames.
        if q == 0:
            palette = image.quantize(colors=240)
        gif_frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))

    destination = assets / "gru-network.gif"
    temporary = assets / "gru-network.rendering.gif"
    gif_frames[0].save(temporary, save_all=True, append_images=gif_frames[1:], loop=0,
                      duration=round(100 / fps) * 10, optimize=True, disposal=1)
    with Image.open(temporary) as gif:
        saved_frames = gif.n_frames
        duration = sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))
    temporary.replace(destination)
    metadata = {k: obs[k] for k in ("customer_id", "reference", "window_start", "risk", "logit", "architecture")}
    metadata.update(model_name=MODEL_NAMES["gru"], description=GRU_DESCRIPTION,
                    rendered_frames=frames, gif_frames=saved_frames, requested_fps=fps,
                    duration_seconds=duration/1000, dimensions=[WIDTH, HEIGHT],
                    stages=[scene[0] for scene in scenes], visible_units=quantities,
                    activations="Brightness reflects hidden-state magnitude in the GRUs and ReLU output in the dense layer.",
                    scope="A prediction shown with sampled units. Schematic connections and pulses illustrate data flow.",
                    prediction_checked_against_csv=True)
    (assets / "gru-network.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GIF ready: {destination.stat().st_size / 1024**2:.2f} MiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    start = time.perf_counter()
    draw_network(observe_network(), args.frames, args.fps)
    print(f"Animation rendering time: {time.perf_counter() - start:.1f}s", flush=True)
