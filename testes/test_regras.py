"""Testes pequenos para os pontos que poderiam tornar um resultado enganoso."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avaliacao import metricas, calibrar, ajustar_calibracao
from dados import resumo_da_janela, nomes_resumo, JanelasChurn
from modelos import criar_modelo, descrever_modelo


class RegrasDoExperimento(unittest.TestCase):
    def test_previsao_perfeita(self):
        resultado = metricas(torch.tensor([0, 1, 0, 1]), torch.tensor([0.1, 0.9, 0.2, 0.8]))
        self.assertAlmostEqual(resultado["pr_auc_ap"], 1.)
        self.assertAlmostEqual(resultado["roc_auc"], 1.)

    def test_empates_nao_criam_desempenho(self):
        resultado = metricas(torch.tensor([1, 0, 1, 0]), torch.full((4,), 0.5))
        self.assertAlmostEqual(resultado["pr_auc_ap"], 0.5)
        self.assertAlmostEqual(resultado["roc_auc"], 0.5)

    def test_modelo_invertido(self):
        resultado = metricas(torch.tensor([0, 0, 1, 1]), torch.tensor([0.9, 0.8, 0.2, 0.1]))
        self.assertAlmostEqual(resultado["roc_auc"], 0.)
        self.assertEqual(resultado["matriz_confusao"]["falso_negativo"], 2)

    def test_futuro_nao_altera_entradas(self):
        historico = torch.rand(2, 120, 11)
        cadastro = torch.rand(2, 9)
        idades = torch.tensor([10, 20])
        contas = torch.arange(2)
        antes = resumo_da_janela(historico, cadastro, idades, contas, 89)
        historico[:, 90:] = 10000
        depois = resumo_da_janela(historico, cadastro, idades, contas, 89)
        torch.testing.assert_close(antes, depois)
        self.assertEqual(antes.shape[1], len(nomes_resumo()))
        self.assertEqual(antes.shape[1], 58)

    def test_janela_termina_na_data_de_referencia(self):
        historico = torch.arange(120).float()[None, :, None].expand(1, 120, 11)
        base = {"historico": historico, "exemplos": torch.tensor([[0, 99, 1]]),
                "resumos": torch.zeros(1, 58), "media_serie": torch.zeros(11), "desvio_serie": torch.ones(11)}
        sequencia, _, y = JanelasChurn(base, torch.tensor([0])).__getitems__([0])
        self.assertEqual(float(sequencia[0, 0, 0]), 10.)
        self.assertEqual(float(sequencia[0, -1, 0]), 99.)
        self.assertEqual(float(y[0]), 1.)

    def test_os_dois_modelos_aprendem_com_gradientes(self):
        for nome in ("logistica", "gru"):
            modelo = criar_modelo(nome, 58, 11, neuronios=16, camadas=1)
            logits = modelo(torch.rand(4, 90, 11), torch.rand(4, 58))
            erro = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0., 1., 0., 1.]))
            erro.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in modelo.parameters()))

    def test_calibracao_preserva_ordem(self):
        p = calibrar(torch.tensor([-2., 0., 2.]), {"escala": 1.7, "vies": -0.8})
        self.assertTrue((p[1:] > p[:-1]).all())

    def test_calibracao_aceita_resultados_de_inferencia(self):
        with torch.inference_mode():
            logits = torch.tensor([-2., 0., 1., 3.])
            y = torch.tensor([0., 0., 1., 1.])
        ajuste = ajustar_calibracao(logits, y)
        self.assertGreater(ajuste["escala"], 0)
        self.assertTrue(torch.isfinite(calibrar(logits, ajuste)).all())

    def test_contagem_da_arquitetura_padrao(self):
        descricao = descrever_modelo(criar_modelo("gru", 58, 11))
        self.assertEqual(descricao["parametros_treinaveis"], 177281)
        self.assertEqual([p["parametros"] for p in descricao["partes"]], [54144, 99072, 23936, 129])


if __name__ == "__main__":
    unittest.main()
