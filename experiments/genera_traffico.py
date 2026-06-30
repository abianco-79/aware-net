"""
Aware-Net — Generatore traffico Mininet con pattern temporali realistici
==========================================================================
Versione 2: invece di bande fisse per categoria (normale/picco), genera
un profilo continuo che varia minuto per minuto seguendo un pattern
orario + rumore, cosi' l'LSTM ha pattern reali da imparare.
"""
import random
import time
import math

# Profilo orario normalizzato (0-1), stesso usato nel generatore Sogei
PROFILO_ORARIO = {
    0:0.05, 1:0.03, 2:0.02, 3:0.02, 4:0.02, 5:0.04,
    6:0.10, 7:0.20, 8:0.35, 9:0.55, 10:0.70, 11:0.65,
    12:0.40, 13:0.45, 14:0.60, 15:0.55, 16:0.40, 17:0.25,
    18:0.15, 19:0.10, 20:0.08, 21:0.06, 22:0.05, 23:0.05
}

BW_MIN  = 3    # Mbps banda minima (notte)
BW_MAX  = 95   # Mbps banda massima (picco assoluto)

def banda_corrente(minuto_simulato, fattore_picco=1.0):
    """
    Calcola la banda target per il minuto corrente della simulazione,
    combinando il profilo orario con rumore gaussiano e una componente
    di trend a bassa frequenza (cosi' i valori non sono indipendenti
    minuto per minuto, ma correlati nel tempo come il traffico reale).
    """
    import random as _r
    ora_simulata = (minuto_simulato // 60) % 24
    peso = PROFILO_ORARIO[int(ora_simulata)]

    # Componente di trend lento (oscillazione su scala di ~20 minuti)
    trend = 0.15 * math.sin(minuto_simulato / 20.0)

    # Rumore ad alta frequenza (variabilita' minuto per minuto)
    rumore = _r.gauss(0, 0.08)

    bw_norm = max(0.02, min(1.0, peso * fattore_picco + trend + rumore))
    bw_mbps = BW_MIN + bw_norm * (BW_MAX - BW_MIN)
    return bw_mbps


def traffico_normale(net, durata_sec=3600):
    """
    Traffico con pattern orario realistico, fattore_picco=1.0 (baseline).
    La banda varia minuto per minuto seguendo il profilo orario simulato,
    NON l'orario reale del sistema - cosi' una sessione di poche ore
    puo' comunque attraversare un intero ciclo giornaliero compresso.
    """
    import random, time
    print(f"[TRAFFICO NORMALE] durata {durata_sec}s, pattern orario realistico")
    hosts  = [net.get(h) for h in
              ['app_730','cassetto','hr_system','api_gw',
               'web_prec','fatture','pagamenti']]
    server = net.get('db_fiscale')
    server.cmd('iperf3 -s -D')

    fine = time.time() + durata_sec
    minuto_sim = 0
    # Comprimi 24 ore simulate nell'intera durata della sessione
    minuti_totali = durata_sec / 60
    minuto_step = (24 * 60) / max(minuti_totali, 1)

    while time.time() < fine:
        bw = banda_corrente(minuto_sim, fattore_picco=1.0)
        n_host_attivi = max(1, int(bw / 15))  # piu' banda = piu' host attivi
        for h in random.sample(hosts, min(n_host_attivi, len(hosts))):
            bw_host = bw / n_host_attivi * random.uniform(0.8, 1.2)
            h.cmd(f'iperf3 -c {server.IP()} -t 8 -b {bw_host:.1f}M &')
        minuto_sim += minuto_step
        time.sleep(random.uniform(4, 7))
    print("[TRAFFICO NORMALE] completato")


def traffico_picco_scadenza(net, durata_sec=1800):
    """
    Picco da scadenza fiscale: stesso profilo orario ma con fattore_picco
    elevato (calibrato sul 12.6x Sogei), piu' host coinvolti.
    """
    import random, time
    print(f"[PICCO SCADENZA] durata {durata_sec}s, fattore picco ~3x-5x")
    hosts  = [net.get(h) for h in
              ['app_730','app_iva','app_cu','cassetto',
               'web_prec','fatture','pagamenti','api_gw']]
    server = net.get('db_fiscale')
    server.cmd('iperf3 -s -D')

    fine = time.time() + durata_sec
    minuto_sim = 0
    minuti_totali = durata_sec / 60
    minuto_step = (24 * 60) / max(minuti_totali, 1)

    while time.time() < fine:
        # Fattore di picco crescente verso il centro della finestra
        # (simula l'avvicinarsi/allontanarsi dalla scadenza)
        progresso = minuto_sim / (24 * 60)
        intensita = 1.0 + 3.5 * math.sin(progresso * math.pi)  # curva a campana
        bw = banda_corrente(minuto_sim, fattore_picco=intensita)

        n_host_attivi = max(2, int(bw / 12))
        for h in random.sample(hosts, min(n_host_attivi, len(hosts))):
            bw_host = bw / n_host_attivi * random.uniform(0.8, 1.2)
            h.cmd(f'iperf3 -c {server.IP()} -t 5 -b {bw_host:.1f}M &')
        minuto_sim += minuto_step
        time.sleep(random.uniform(3, 5))
    print("[PICCO SCADENZA] completato")


def traffico_anomalo(net, durata_sec=120):
    """Simula flooding da host compromesso verso db_fiscale."""
    import time
    print(f"[TRAFFICO ANOMALO] durata {durata_sec}s")
    attacker = net.get('api_gw')
    target   = net.get('db_fiscale')
    attacker.cmd(f'iperf3 -c {target.IP()} -t {durata_sec} -b 500M &')
    print("[TRAFFICO ANOMALO] avviato in background")
