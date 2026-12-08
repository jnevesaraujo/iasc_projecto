###################################################################################
## Teste: Traçador de raios e problema acústico
###################################################################################
# Testes curtos:
# 1. O traçador de raios dá o T60 certo numa sala com absorção igual em todos os
#    troços. Numa sala rectangular com reflexão especular, um raio com ângulo a
#    reflecte-se |cos a|/largura + |sen a|/altura vezes por metro, o que permite
#    calcular a curva de decaimento esperada raio a raio, sem simular. O T60 simulado
#    tem de ficar a menos de 6% desse valor.
# 2. Referência grosseira: o percurso livre médio em 2D, pi x área / perímetro, dá um
#    T60 de Eyring. Como a sala especular não é um campo difuso, o simulado fica
#    acima (cerca de 10 a 17%), por isso só se exige que fique entre 0% e 25% acima.
# 3. O resultado é sempre o mesmo para a mesma sala, e mais absorção dá menos T60.
# 4. O problema: tantos sucessores como troços, cada um com um bit trocado, e a cache
#    evita simular duas vezes o mesmo estado.
###################################################################################
# Fontes:
#   SCHROEDER, M. R.; New Method of Measuring Reverberation Time, JASA 37(3), 1965
#   SMITH, Julius O.; Physical Audio Signal Processing, W3K Publishing, 2010
#   Claude: Debugging
###################################################################################

import math
from random import Random

import numpy as np

from app.sala import Sala
from app.tracador_raios import TracadorRaios
from problemas.problema_acustica import ProblemaAcustica

LARGURA, ALTURA, C = 8.0, 6.0, 343.0
sala = Sala(LARGURA, ALTURA, 1.0, fonte=(1.5, 3.0), ouvintes=[(5.5, 2.0), (6.0, 4.5), (4.0, 1.0)])
tracador = TracadorRaios(sala)
n = tracador.num_raios
angulos = (np.arange(n) + 0.5) * 2 * np.pi / n
reflexoes_por_metro = np.abs(np.cos(angulos)) / LARGURA + np.abs(np.sin(angulos)) / ALTURA
percurso_livre_medio = math.pi * sala.area() / sala.perimetro()
instantes = np.arange(0, tracador.tempo_max, 0.001)

# --- 1 e 2. T60 com absorção igual em todos os troços ------------------------------
for alfa in (0.1, 0.2, 0.3, 0.5, 0.8):
    # Referência raio a raio: energia de cada raio = exp(-taxa * t), curva = energia que falta
    taxa = -C * reflexoes_por_metro * math.log(1 - alfa)
    curva = np.sum(np.exp(-np.outer(instantes, taxa)) / taxa, axis=1)
    curva_db = 10 * np.log10(curva / curva[0])
    zona = (curva_db <= -5) & (curva_db >= -35)
    referencia = -60 / np.polyfit(instantes[zona], curva_db[zona], 1)[0]

    eyring = -6 * math.log(10) / math.log(1 - alfa) * percurso_livre_medio / C

    for t60 in tracador.tempo_reverberacao([alfa] * len(sala.trocos)):
        assert abs(t60 - referencia) / referencia < 0.06
        assert 0.0 < (t60 - eyring) / eyring < 0.25
print("Traçador de raios: ok")

# --- 3. Determinismo e efeito da absorção ------------------------------------------
absorcoes = [0.1] * len(sala.trocos)
assert tracador.tempo_reverberacao(absorcoes) == tracador.tempo_reverberacao(absorcoes)
t60_nua = tracador.tempo_reverberacao([0.1] * len(sala.trocos))
t60_tratada = tracador.tempo_reverberacao([0.1] * 14 + [0.8] * 14)
assert all(tratada < nua for tratada, nua in zip(t60_tratada, t60_nua))
print("Determinismo e efeito da absorção: ok")

# --- 4. Problema -------------------------------------------------------------------
problema = ProblemaAcustica(tracador, t60_alvo=0.8, max_paineis=8, rng=Random(3))
estado = problema.estado_inicial
vizinhos = problema.sucessores(estado)
assert len(vizinhos) == problema.n_trocos
assert all(sum(a != b for a, b in zip(estado, v)) == 1 for v in vizinhos)

problema.reiniciar()
problema.avaliar(estado)
problema.avaliar(estado)
assert problema.avaliacoes == 1
assert problema.avaliar((1,) * problema.n_trocos) < problema.avaliar((0,) * 6 + (1,) * 8 + (0,) * 14)
print("Problema: ok")
