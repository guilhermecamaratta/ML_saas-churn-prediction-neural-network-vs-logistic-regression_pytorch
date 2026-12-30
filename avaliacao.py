"""Métricas em tensores PyTorch. Acurácia sozinha esconde os cancelamentos raros."""

import torch
from torch.nn import functional as F


def metricas(y, probabilidades, limiar=0.5):
    y, p = y.float().cpu(), probabilidades.float().cpu().clamp(1e-6, 1 - 1e-6)
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Esperava rótulos 0 ou 1.")
    ordem = torch.argsort(p, descending=True)
    ys, ps = y[ordem], p[ordem]
    positivos, negativos = y.sum(), (1 - y).sum()
    tp_acumulado = ys.cumsum(0)
    fp_acumulado = (1 - ys).cumsum(0)
    # Empates pertencem ao mesmo ponto da curva; sua ordem não pode alterar a métrica.
    fim_grupo = torch.cat([ps[:-1] != ps[1:], torch.tensor([True])])
    tp, fp = tp_acumulado[fim_grupo], fp_acumulado[fim_grupo]
    recall = tp / positivos.clamp_min(1)
    precisao = tp / (tp + fp).clamp_min(1)
    ap = ((recall - torch.cat([torch.zeros(1), recall[:-1]])) * precisao).sum()
    tpr = torch.cat([torch.zeros(1), recall])
    fpr = torch.cat([torch.zeros(1), fp / negativos.clamp_min(1)])
    auc = torch.trapezoid(tpr, fpr) if positivos > 0 and negativos > 0 else None
    pred = p >= limiar
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall_num = tp / max(tp + fn, 1)
    return {
        "amostras": len(y), "taxa_churn": float(y.mean()),
        "pr_auc_ap": float(ap), "roc_auc": float(auc) if auc is not None else None,
        "brier": float((p - y).square().mean()), "log_loss": float(F.binary_cross_entropy(p, y)),
        "precisao": precision, "recall": recall_num,
        "f1": 2 * precision * recall_num / max(precision + recall_num, 1e-12),
        "acuracia": (tp + tn) / len(y), "limiar": float(limiar),
        "matriz_confusao": {"verdadeiro_positivo": tp, "falso_positivo": fp,
                             "falso_negativo": fn, "verdadeiro_negativo": tn},
    }


def escolher_limiar(y, p):
    candidatos = torch.linspace(0.01, 0.8, 100)
    pred = p[:, None] >= candidatos[None, :]
    positivos = y[:, None] == 1
    tp = (pred & positivos).sum(0)
    fp = (pred & ~positivos).sum(0)
    fn = (~pred & positivos).sum(0)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    return float(candidatos[f1.argmax()])


def ajustar_calibracao(logits, y):
    # A validação ajusta a escala das probabilidades. O teste fica fechado.
    # A avaliação usa inference_mode. clone cria tensores normais para que
    # o autograd consiga ajustar os dois parâmetros da calibração.
    logits, y = logits.float().cpu().detach().clone(), y.float().cpu().clone()
    escala = torch.nn.Parameter(torch.tensor(0.))
    vies = torch.nn.Parameter(torch.tensor(0.))
    otimizador = torch.optim.Adam([escala, vies], lr=0.04)
    for _ in range(160):
        erro = F.binary_cross_entropy_with_logits(logits * escala.exp() + vies, y)
        otimizador.zero_grad()
        erro.backward()
        otimizador.step()
        with torch.no_grad():
            escala.clamp_(-3, 3)
    return {"escala": float(escala.detach().exp()), "vies": float(vies.detach())}


def calibrar(logits, ajuste):
    return torch.sigmoid(logits.float() * ajuste["escala"] + ajuste["vies"])


def top_por_data(y, p, cortes, capacidade=100):
    resultado = []
    for corte in cortes.unique(sorted=True):
        mascara = cortes == corte
        alvo, risco = y[mascara], p[mascara]
        k = min(capacidade, len(alvo))
        encontrados = float(alvo[risco.topk(k).indices].sum())
        taxa = float(alvo.float().mean())
        resultado.append({"dia_referencia": int(corte), "contatos": k,
                          "cancelamentos_encontrados": int(encontrados), "precisao_top100": encontrados / k,
                          "lift_top100": encontrados / k / taxa if taxa else None})
    return resultado
