"""Execute o experimento inteiro. Cada etapa também pode ser rodada separadamente."""

import argparse
import os
import subprocess
import sys

from configuracao import CLIENTES, PASTA


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clientes", type=int, default=CLIENTES)
    parser.add_argument("--lote", type=int, default=4096)
    parser.add_argument("--epocas-gru", type=int, default=6)
    parser.add_argument("--dispositivo", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    ambiente = dict(os.environ, PYTHONIOENCODING="utf-8")
    etapas = [
        ["1_gerar_dados.py", "--clientes", str(args.clientes)],
        ["2_preparar_dados.py"],
        ["3_treinar_modelos.py", "--lote", str(args.lote), "--epocas-gru", str(args.epocas_gru), "--dispositivo", args.dispositivo],
        ["4_prever_churn.py", "--dispositivo", args.dispositivo, "--lote", str(args.lote)],
        ["6_animar_rede.py"],
        ["exportar_portfolio.py"],
    ]
    for etapa in etapas:
        print(f"\n--- {etapa[0]} ---", flush=True)
        subprocess.run([sys.executable, "-u", *etapa], cwd=PASTA, env=ambiente, check=True)
    print("\nConcluído. Abra resultados/dashboard.html para explorar o experimento.")
