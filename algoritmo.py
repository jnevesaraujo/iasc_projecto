###################################################################################
## Algoritmo, AlgoritmoSarsa, AlgoritmoQLearning
###################################################################################
# Ciclos de treino (controlo de aprendizagem). Em cada episódio o agente interage
# com o ambiente passo a passo (s -> a -> r -> s'), escolhendo as acções com a
# estratégia de seleção (por exemplo, ε-greedy) e chamando aprender() com a
# experiência observada, até o ambiente indicar um estado terminal.
# A forma do ciclo depende do tipo de aprendizagem: o SARSA precisa de conhecer a
# acção seguinte antes de aprender e o Q-Learning não.
#
###################################################################################
# Algoritmo (base)
# - seleccao_accao: escolhe a acção em cada estado a partir dos valores Q atuais.
# - memoria_aprendizagem: guarda e consulta os valores Q(s, a).
# - aprendizagem: aplica a regra de atualização por diferença temporal.
# - Q(s, a): devolve o valor estimado, pedindo-o à memória de aprendizagem.
# - treinar(ambiente, n_episodios): definido em cada subclasse.
# - executar_politica(ambiente, max_passos): acrescentado na aplicação do labirinto,
#   não faz parte do pseudocódigo dos slides. Percorre o ambiente a partir do estado
#   inicial seguindo sempre a acção sôfrega, sem exploração e sem aprender, até
#   chegar ao estado terminal ou ao limite de passos. Devolve a lista de passos
#   (s, a, r) e se chegou ao fim. Evita repetir este ciclo em cada aplicação que
#   queira mostrar a política aprendida.
#
# AlgoritmoSarsa  (On-Policy)
# - A mesma política escolhe a acção a executar e a acção seguinte a' usada em
#   aprender(), por isso Q aprende o comportamento real, exploração incluída.
# - A primeira acção é escolhida antes do ciclo. Em cada passo: executa a, observa
#   r, s' e final; seleciona a' para s'; chama aprender(s, a, r, s', a', final);
#   avança com s = s' e a = a'.
#
# AlgoritmoQLearning  (Off-Policy)
# - A execução usa a estratégia com exploração e a atualização de valor usa a
#   estratégia sôfrega, dentro de aprender(), por isso não é preciso escolher a'.
# - Em cada passo: seleciona a para s; executa a, observa r, s' e final; chama
#   aprender(s, a, r, s'); avança com s = s'.
# - Os valores de Q convergem no limite se cada par (s, a) for visitado um número
#   ilimitado de vezes e alpha tender para 0. Para isso deve reduzir-se a
#   exploração ao longo do tempo, ou seja, ε a diminuir: estratégia sôfrega no
#   limite da exploração.
#
###################################################################################
# Fontes:
#   MORGADO, Luis; Aprendizagem por reforço - Parte 1.pdf, ISEL 2026
#   MORGADO, Luis; Aprendizagem por reforço - Parte 3.pdf, ISEL 2026
#   Claude: Debugging
###################################################################################

class Algoritmo:
    def __init__(self, seleccao_accao, memoria_aprendizagem, aprendizagem):
        self.sel_accao = seleccao_accao
        self.mem_aprendizagem = memoria_aprendizagem
        self.aprendizagem = aprendizagem

    def Q(self, s, a):
        return self.mem_aprendizagem.Q(s, a)
    
    def executar_politica(self, ambiente, max_passos=100):
        """
        Adicionado na última entrega para a aplicação labirinto.
        (não faz parte do pseudocódigo dos slides).
        """
        passos = []
        s = ambiente.iniciar()
        final = False
        while not final and len(passos) < max_passos:
            a = self.sel_accao.accao_sofrega(s)
            s_seguinte, r, final = ambiente.executar(a)
            passos.append((s, a, r))
            s = s_seguinte
        return passos, final
        

class AlgoritmoSarsa(Algoritmo):
    """
    Controlo de aprendizagem com política de selecção de acção única (“On-Policy”)
    
    1. Iniciar Q(s, a)
    2. Repetir (por cada episódio)
        3. Iniciar s
        4. Seleccionar acção a para o estado s
        5. Repetir (por cada passo)
        6. Executar acção a, observar r e s’
        7. Seleccionar acção a’ para o estado s’
        8. aprender(s, a, r, s’, a’)
        9. Actualizar s  s’, a  a’
        10. Até s ser um estado terminal
    """
        
    def treinar(self, ambiente, n_episodios):
        for _ in range(n_episodios):                          
            s = ambiente.iniciar()                            
            a = self.sel_accao.seleccionar_accao(s)                    
            final = False
            while not final:                                  
                s_seguinte, r, final = ambiente.executar(a)       
                a_seguinte = self.sel_accao.seleccionar_accao(s_seguinte)     
                self.aprendizagem.aprender(s, a, r, s_seguinte, a_seguinte, final)   
                s, a = s_seguinte, a_seguinte
  
class AlgoritmoQLearning(Algoritmo):
    """
    1. Iniciar Q(s,a)
    2. Repetir (por cada episódio)
        3. Iniciar s
        4. Repetir (por cada passo)
            5. Seleccionar acção a para o estado s
            6. Executar a acção a, observar r e s’
            7. aprender(s, a, r, s’)
            8. Actualizar s  s’
        9. Até s ser um estado terminal
    """
     
    def treinar(self, ambiente, n_episodios):
        for _ in range(n_episodios):
            s = ambiente.iniciar()
            final = False
            while not final:
                a = self.sel_accao.seleccionar_accao(s)
                s_seguinte, r, final = ambiente.executar(a)
                self.aprendizagem.aprender(s, a, r, s_seguinte)
                s = s_seguinte
 

