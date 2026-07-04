"""
Aware-Net — Topologia VDC AdE
==============================
Topologia a 3 livelli che rappresenta il Virtual Data Center
dell'Agenzia delle Entrate.
- 2 switch core
- 4 switch aggregazione (uno per segmento funzionale)
- 16 host (4 per segmento)
Il link di db_fiscale e' limitato a 30Mbps per simulare
il collo di bottiglia del server database fiscale sotto carico.
"""
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel
from mininet.link import TCLink

def crea_topologia_ade():
    net = Mininet(
        controller=RemoteController,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=True
    )

    print("=== Aware-Net: creazione topologia VDC AdE ===")

    c0 = net.addController('c0', ip='127.0.0.1', port=6633)

    # ── Switch core ──────────────────────────────────────────────────
    s_core = [net.addSwitch(f's{i}', protocols='OpenFlow13') for i in range(1, 3)]

    # ── Switch aggregazione ──────────────────────────────────────────
    segmenti = {
        's3': 'Controllo Fiscale',
        's4': 'Servizi Cittadino',
        's5': 'Sistemi Interni',
        's6': 'DMZ',
    }
    s_agg = {name: net.addSwitch(name, protocols='OpenFlow13')
             for name in segmenti}

    # ── Host ─────────────────────────────────────────────────────────
    host_config = {
        's3': [('db_fiscale',  '10.0.1.1'), ('app_730',   '10.0.1.2'),
               ('app_iva',     '10.0.1.3'), ('app_cu',    '10.0.1.4')],
        's4': [('web_prec',    '10.0.2.1'), ('cassetto',  '10.0.2.2'),
               ('fatture',     '10.0.2.3'), ('pagamenti', '10.0.2.4')],
        's5': [('hr_system',   '10.0.3.1'), ('contab',    '10.0.3.2'),
               ('doc_mgr',     '10.0.3.3'), ('monitoring','10.0.3.4')],
        's6': [('api_gw',      '10.0.4.1'), ('proxy',     '10.0.4.2'),
               ('vpn_gw',      '10.0.4.3'), ('honeypot',  '10.0.4.4')],
    }

    hosts = {}
    for sw_name, host_list in host_config.items():
        for h_name, h_ip in host_list:
            hosts[h_name] = net.addHost(h_name, ip=h_ip)

    # ── Link core-core ───────────────────────────────────────────────
    net.addLink(s_core[0], s_core[1],
                bw=10000, delay='0.1ms', loss=0)

    # ── Link core-aggregazione ───────────────────────────────────────
    for sw in s_agg.values():
        net.addLink(s_core[0], sw, bw=1000, delay='0.5ms', loss=0)

    # ── Link aggregazione-host ────────────────────────────────────────
    # db_fiscale limitato a 30Mbps: collo di bottiglia intenzionale
    # per rendere misurabile la congestione negli esperimenti
    for sw_name, host_list in host_config.items():
        for h_name, _ in host_list:
            bw = 30 if h_name == 'db_fiscale' else 100
            net.addLink(s_agg[sw_name], hosts[h_name],
                        bw=bw, delay='0.5ms', loss=0)

    net.start()
    print("Topologia avviata. Host connessi:")
    for name, h in hosts.items():
        bw_note = " [30Mbps - collo di bottiglia]" if name == 'db_fiscale' else ""
        print(f"  {name}: {h.IP()}{bw_note}")

    return net, hosts

if __name__ == '__main__':
    setLogLevel('info')
    net, hosts = crea_topologia_ade()
    CLI(net)
    net.stop()
