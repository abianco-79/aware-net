# ryu_apps/aware_monitor.py
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib import hub
import csv, os, time
from datetime import datetime

OUTPUT_FILE = os.path.expanduser('~/aware_net/data/raw/metriche_rete.csv')
POLL_INTERVAL = 5  # secondi

class AwareMonitor(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.monitor_thread = hub.spawn(self._monitor_loop)
        self._init_csv()

def _init_csv(self):
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    # Scrivi l'header SOLO se il file non esiste già
    # (evita di sovrascrivere dati raccolti in sessioni precedenti)
    if not os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'datapath_id', 'port_no',
                'rx_bytes', 'tx_bytes', 'rx_packets', 'tx_packets',
                'rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped'
            ])
        self.logger.info(f"CSV creato: {OUTPUT_FILE}")
    else:
        n_righe = sum(1 for _ in open(OUTPUT_FILE)) - 1
        self.logger.info(f"CSV esistente trovato: {OUTPUT_FILE} "
                         f"({n_righe} righe esistenti, modalità append)")

    @set_ev_cls(ofp_event.EventOFPStateChange,
                [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def _state_change_handler(self, ev):
        dp = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            self.datapaths[dp.id] = dp
            self.logger.info(f"Switch connesso: {dp.id}")
        elif ev.state == DEAD_DISPATCHER:
            self.datapaths.pop(dp.id, None)

    def _monitor_loop(self):
        while True:
            for dp in list(self.datapaths.values()):
                self._request_port_stats(dp)
            hub.sleep(POLL_INTERVAL)

    def _request_port_stats(self, dp):
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        req = parser.OFPPortStatsRequest(dp, 0, ofp.OFPP_ANY)
        dp.send_msg(req)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats_reply_handler(self, ev):
        ts = datetime.now().isoformat()
        dp_id = ev.msg.datapath.id
        rows = []
        for stat in ev.msg.body:
            if stat.port_no > 100:   # salta porte interne OVS
                continue
            rows.append([
                ts, dp_id, stat.port_no,
                stat.rx_bytes, stat.tx_bytes,
                stat.rx_packets, stat.tx_packets,
                stat.rx_errors, stat.tx_errors,
                stat.rx_dropped, stat.tx_dropped
            ])
        with open(OUTPUT_FILE, 'a', newline='') as f:
            csv.writer(f).writerows(rows)
