"""Animate a saved MLP forward pass, displaying a sample of its real hidden units."""
import csv
import io
import json
import zipfile

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from experiment_uci_churn import FEATURES, OUT, create_model


def render():
    checkpoint = torch.load(OUT/"mlp.pt", weights_only=True, map_location="cpu")
    model = create_model("mlp").eval()
    model.load_state_dict(checkpoint["state"])
    # A correctly flagged test customer near 80% risk gives a readable example.
    # This choice changes only the displayed example, never evaluation metrics.
    with (OUT/"test_predictions_mlp.csv").open(encoding="utf-8", newline="") as file:
        candidates = [r for r in csv.DictReader(file) if r["actual_churn"] == "1" and r["alert"] == "1"]
    prediction = min(candidates, key=lambda r: abs(float(r["predicted_probability"])-.8))
    row = int(prediction["source_row"])
    with zipfile.ZipFile(OUT/"source.zip") as archive, archive.open("Customer Churn.csv") as file:
        reader = csv.DictReader(io.TextIOWrapper(file,encoding="utf-8-sig"))
        reader.fieldnames = [" ".join(name.split()) for name in reader.fieldnames]
        record = next(r for i,r in enumerate(reader,start=1) if i == row)
    raw = torch.tensor([[float(record[name]) for name in FEATURES]])
    x = (raw-checkpoint["mean"])/checkpoint["std"]
    with torch.inference_mode():
        first = model[1](model[0](x))
        second = model[4](model[3](first))
        logit = model[5](second)
        probability = float(logit.sigmoid())
        actual = float(model(x).sigmoid())
    if abs(probability-actual)>1e-7 or abs(actual-float(prediction["predicted_probability"]))>1e-6:
        raise ValueError("Animated forward pass differs from the saved test prediction.")
    sampled = [np.arange(9),np.linspace(0,63,12,dtype=int),np.linspace(0,31,10,dtype=int),np.array([0])]
    values = [x.numpy()[0],first.numpy()[0],second.numpy()[0],np.array([probability])]
    weights = [model[i].weight.detach().numpy() for i in (0,3,5)]
    layers = ["Input","Hidden layer 1","Hidden layer 2","Output"]
    subtitles = ["9 observed indicators","64 neurons · ReLU","32 neurons · ReLU","1 neuron · sigmoid"]
    colors = ["#61c4ff","#45dcc0","#b59bff","#ffb66c"]
    xs = [.34,.51,.69,.88]
    ys = [np.linspace(.72,.27,len(idx)) for idx in sampled]
    bg, fg = "#101929","#e5ecf8"
    fig,ax = plt.subplots(figsize=(12,7.6),facecolor=bg)
    stages = [
        ("Read observed customer activity","Use the first nine months of measurements to estimate churn by month 12."),
        ("Standardize the inputs","Subtract the training mean and divide by the training standard deviation."),
        ("Hidden layer 1 · 64 neurons","Multiply by learned weights, add biases, then apply ReLU."),
        ("Hidden layer 2 · 32 neurons","Combine the first layer's signals using another learned transformation."),
        ("Output · cancellation probability","Apply sigmoid to the final logit to obtain a probability between 0 and 1."),
        ("Apply the validation-selected cutoff","A probability above the chosen cutoff produces an alert for review."),
    ]

    def draw(frame):
        stage = frame//5
        ax.clear()
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.axis("off")
        ax.text(.035,.95,"Inside the trained churn neural network",color=fg,fontsize=19,weight="bold")
        ax.text(.035,.90,"Multilayer perceptron · 9 → 64 → 32 → 1 · 2,753 trainable parameters",
                color="#9baec7",fontsize=11)
        for layer in range(3):
            block = weights[layer][np.ix_(sampled[layer+1],sampled[layer])]
            scale = max(float(np.abs(block).max()),1e-6)
            active = stage>=layer+2
            for j,y2 in enumerate(ys[layer+1]):
                for i,y1 in enumerate(ys[layer]):
                    weight = block[j,i]
                    ax.plot([xs[layer],xs[layer+1]],[y1,y2],
                            color=colors[layer] if weight>=0 else "#e1889c",
                            alpha=(.04+.22*abs(weight)/scale) if active else .025,
                            linewidth=.45+abs(weight)/scale*.7,zorder=1)
        for layer,(idx,ypos) in enumerate(zip(sampled,ys)):
            visible = stage>=layer+1 if layer<3 else stage>=4
            for i,(unit,y) in enumerate(zip(idx,ypos)):
                value = values[layer][unit]
                strength = min(abs(value)/max(float(np.abs(values[layer]).max()),1e-6),1)
                ax.add_patch(Circle((xs[layer],y),.0105,edgecolor=colors[layer] if visible else "#405068",
                                    facecolor=colors[layer] if visible else bg,alpha=.35+.65*strength if visible else .6,zorder=3))
                if layer in (1,2) and visible:
                    ax.text(xs[layer]+.015,y,f"{value:.2f}",fontsize=7,color="#b9c7dc",va="center")
            ax.text(xs[layer],.81,layers[layer],color=colors[layer],fontsize=12,ha="center",weight="bold")
            ax.text(xs[layer],.775,subtitles[layer],color="#a4b3c9",fontsize=9,ha="center")
        for name,value,y in zip(FEATURES,raw[0],ys[0]):
            ax.text(.025,y,name,color="#c4d0e1",fontsize=9,va="center")
            ax.text(.315,y,f"{float(value):g}",color=fg,fontsize=9,ha="right",va="center")
        if stage>=4:
            ax.text(.88,.54,f"{100*probability:.1f}%",fontsize=22,ha="center",color=colors[-1],weight="bold")
            ax.text(.88,.49,"churn probability",fontsize=9,ha="center",color="#bac7db")
        if stage>=5:
            ax.text(.88,.41,"ALERT",fontsize=15,ha="center",color="#ffb66c",weight="bold")
            ax.text(.88,.36,f"cutoff {100*checkpoint['cutoff']:.2f}%",fontsize=9,ha="center",color="#bac7db")
        ax.text(.035,.17,stages[stage][0],color=fg,fontsize=13,weight="bold")
        ax.text(.035,.12,stages[stage][1],color="#bac7db",fontsize=10)
        ax.text(.035,.065,"Hidden nodes are sampled for display. The full network computes every prediction.",
                color="#97a9c3",fontsize=9)
        ax.text(.035,.025,f"UCI Iranian Churn · source row {row} · observed outcome: cancellation · saved test prediction",
                color="#97a9c3",fontsize=9)
        fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
    assets = OUT.parents[1]/"assets"
    animation = FuncAnimation(fig,draw,frames=30)
    animation.save(assets/"uci-network.gif",writer=PillowWriter(fps=4))
    draw(25)
    fig.savefig(assets/"uci-network.png",facecolor=bg,dpi=120)
    plt.close(fig)
    evidence = {"source_row":row,"actual_churn":1,"probability":probability,
                "cutoff":checkpoint["cutoff"],"flagged":probability>=checkpoint["cutoff"],
                "architecture":[9,64,32,1],"displayed_hidden_units":[12,10]}
    (assets/"uci-network.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")


if __name__ == "__main__":
    render()
