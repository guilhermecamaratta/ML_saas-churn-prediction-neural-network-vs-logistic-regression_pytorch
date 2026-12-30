"""Amostras reais do driver, sem mudar energia, clocks ou configurações da placa."""

import csv
import subprocess
import threading


class MonitorGPU:
    def __init__(self, caminho, nome_modelo=""):
        self.caminho = caminho
        self.nome_modelo = nome_modelo
        self.parar = threading.Event()
        self.erro = None
        self.linhas = []

    def __enter__(self):
        self.thread = threading.Thread(target=self._coletar, daemon=True)
        self.thread.start()
        return self

    def _coletar(self):
        campos = "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw"
        while not self.parar.is_set():
            try:
                processo = subprocess.run(
                    ["nvidia-smi", f"--query-gpu={campos}", "--format=csv,noheader,nounits", "--id=0"],
                    capture_output=True, text=True, timeout=8, creationflags=0x08000000,
                )
                if processo.returncode != 0:
                    self.erro = processo.stderr.strip()
                    break
                self.linhas.append(next(csv.reader([processo.stdout.strip()])))
            except (OSError, subprocess.TimeoutExpired) as erro:
                self.erro = str(erro)
                break
            self.parar.wait(1)

    def __exit__(self, *_):
        self.parar.set()
        self.thread.join(timeout=10)
        with self.caminho.open("w", encoding="utf-8", newline="") as arquivo:
            escritor = csv.writer(arquivo)
            escritor.writerow(["data_hora", "utilizacao_gpu_pct", "memoria_mib", "temperatura_c", "potencia_w", "modelo"])
            escritor.writerows([*linha, self.nome_modelo] for linha in self.linhas)

    def resumo(self):
        utilizacoes = []
        temperaturas = []
        for linha in self.linhas:
            try:
                utilizacoes.append(float(linha[1]))
                temperaturas.append(float(linha[3]))
            except ValueError:
                pass
        return {"amostras": len(self.linhas), "erro_monitoramento": self.erro,
                "utilizacao_max_pct": max(utilizacoes, default=None),
                "utilizacao_media_pct": sum(utilizacoes) / len(utilizacoes) if utilizacoes else None,
                "temperatura_max_c": max(temperaturas, default=None)}
