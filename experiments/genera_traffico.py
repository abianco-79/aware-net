# experiments/genera_traffico.py
import random
import time

def traffico_normale(net, durata_sec=300):
    """Traffico infrasettimanale: iperf3 leggero tra host casuali."""
    import random, time
    print(f"[TRAFFICO NORMALE] durata {durata_sec}s")
    hosts = [net.get(h) for h in ['app_730','cassetto','hr_system','api_gw']]
    server = net.get('db_fiscale')
    server.cmd('iperf3 -s -D')
    fine = time.time() + durata_sec
    while time.time() < fine:
        src = random.choice(hosts)
        bw  = random.randint(5, 20)
        src.cmd(f'iperf3 -c {server.IP()} -t 10 -b {bw}M &')
        time.sleep(random.uniform(2, 8))
    print("[TRAFFICO NORMALE] completato")

def traffico_picco_scadenza(net, durata_sec=300):
    """Picco da scadenza 730: molti client, alta banda verso db_fiscale."""
    import random, time
    print(f"[PICCO SCADENZA] durata {durata_sec}s")
    hosts = [net.get(h) for h in
             ['app_730','app_iva','app_cu','cassetto',
              'web_prec','fatture','pagamenti','api_gw']]
    server = net.get('db_fiscale')
    server.cmd('iperf3 -s -D')
    fine = time.time() + durata_sec
    while time.time() < fine:
        for h in hosts:
            bw = random.randint(40, 90)
            h.cmd(f'iperf3 -c {server.IP()} -t 5 -b {bw}M &')
        time.sleep(5)
    print("[PICCO SCADENZA] completato")

def traffico_anomalo(net, durata_sec=120):
    """Simula flooding da host compromesso verso db_fiscale."""
    import time
    print(f"[TRAFFICO ANOMALO] durata {durata_sec}s")
    attacker = net.get('api_gw')
    target   = net.get('db_fiscale')
    attacker.cmd(f'iperf3 -c {target.IP()} -t {durata_sec} -b 500M &')
    print("[TRAFFICO ANOMALO] avviato in background")
