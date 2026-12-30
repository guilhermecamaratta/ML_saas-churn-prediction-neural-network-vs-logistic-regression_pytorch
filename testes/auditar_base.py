"""Confere regras temporais na base completa e a recência em uma amostra de contas."""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configuracao import CACHE, DADOS, RESULTADOS, HORIZONTE


if __name__ == "__main__":
    base = torch.load(CACHE / "tensores.pt", weights_only=True, map_location="cpu")
    exemplos = base["exemplos"]
    contas, datas, y = exemplos.unbind(1)
    eventos = base["cancelamentos"][contas]
    assert (eventos > datas).all(), "Há cliente já cancelado no momento da previsão."
    esperado = ((eventos > datas) & (eventos <= datas + HORIZONTE)).long()
    assert torch.equal(y, esperado), "O rótulo não corresponde aos 30 dias seguintes."
    treino, val, teste = [exemplos[base["divisao"][g], 1] for g in ("treino", "validacao", "teste")]
    assert treino.max() + HORIZONTE < val.min()
    assert val.max() + HORIZONTE < teste.min()
    assert (datas + HORIZONTE < base["dias"]).all(), "Há rótulo sem horizonte completo."
    assert base["resumos"].shape[1] == 58
    assert torch.isfinite(base["resumos"]).all()

    # A recência precisa zerar em um dia com uso e avançar um dia após uma ausência.
    indices = torch.randperm(base["clientes"], generator=torch.Generator().manual_seed(42))[:2000]
    historico = torch.expm1(base["historico"][indices]).round().long()
    ativos = historico[:, :, 0] > 0
    recencia = historico[:, :, 9]
    validos = torch.arange(base["dias"])[None, :] <= base["cancelamentos"][indices, None]
    assert (recencia[ativos & validos] == 0).all()
    ausente = ~ativos[:, 1:] & validos[:, 1:]
    assert (recencia[:, 1:][ausente] == (recencia[:, :-1] + 1)[ausente]).all()
    manifesto = json.loads((DADOS / "manifesto.json").read_text(encoding="utf-8"))
    resultado = {"status": "PASSOU", "clientes_distintos": base["clientes"],
                 "linhas_uso_csv": manifesto["linhas_uso"], "amostras_supervisionadas": len(exemplos),
                 "contas_auditadas_para_recencia": len(indices),
                 "regras": ["rótulo futuro de 30 dias", "contas ativas na referência", "horizonte completo",
                            "separação temporal com intervalo", "58 indicadores finitos", "recência coerente com uso"]}
    (RESULTADOS / "validacao_dados.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
