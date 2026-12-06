from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.app.wsgi import ControllerBase, WSGIApplication, route
import json
import logging
import os
import csv
import time
from datetime import datetime
from ryu.lib import hub
from ryu.lib.packet import packet, arp, ipv4

LOG_PATH = os.path.expanduser('~/aware_net/results/audit_trail.csv')
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

aware_enforcer_instance_name = 'aware_enforcer_api'

# rate-limit via OpenFlow meter (OF 1.3): una regola per sorgente
RL_PRIORITY = 200      # sopra le regole di simple_switch_13 (priorita' 1)
RL_METER_ID = 1
RL_BURST_KBIT = 1000   # ~125 KB: circa 100 ms alla velocita' limite di 10 Mbps

# auto-rilevamento della congestione (soglia sul rate della porta protetta)
DET_PROTECTED = (3, 2, 30e6)   # (dpid, porta OpenFlow, capacita' bit/s): s3-eth2 verso db_fiscale
DET_THRESHOLD = 0.8            # congestione se il tx della porta supera l'80% della capacita'
DET_CONSECUTIVE = 2            # campioni consecutivi sopra soglia prima di agire
DET_POLL_S = 0.5               # periodo di polling dei contatori di porta
DET_SOURCE_MIN_BPS = 5e6       # la sorgente da limitare deve generare almeno 5 Mbps in ingresso
DET_LIMIT_KBPS = 10000         # limite imposto alla sorgente (meter)
DET_RELEASE_BPS = 2e6          # rilascio se il suo traffico in ingresso scende sotto 2 Mbps
DET_RELEASE_HOLD = 6           # ... per 6 campioni consecutivi (3 s)

# rilevatore appreso (modello esportato in JSON da ml/train_port_detector.py)
ML_MODEL_PATH = os.path.expanduser('~/aware_net/ml/port_detector.json')
ML_P_THRESHOLD = 0.5           # probabilita' minima di "flood" per contare un campione
ML_CONSECUTIVE = 2             # campioni consecutivi sopra soglia prima di agire
# regola scritta a mano (modalita' 'rule'): stesso criterio dell'albero con numeri tondi
RULE_RX_MBPS = 40.0            # alto volume in ingresso
RULE_TX_MBPS = 0.1             # e quasi niente di ritorno
FEATURES = ['rx_mbps', 'tx_mbps', 'rx_kpps', 'ack_ratio', 'avg_pkt_b', 'd_rx_mbps']

class AwareEnforcer(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.rate_limits = {}   # (dpid, src_ip) -> rate_kbps
        self.det_enabled = False
        self.det_consec = 0
        self.det_events = []    # eventi di rilevamento / rilascio (ultimi 50)
        self.mitigations = {}   # src_ip -> {dpid, port, below}
        self._seen = {}         # (dpid, porta) -> insieme di IP sorgente osservati (packet-in)
        self._pstats = {}       # (dpid, porta) -> (t, rx_bytes, tx_bytes)
        self._prate = {}        # (dpid, porta) -> (rx_bps, tx_bps, t, rx_pps, tx_pps)
        self._rx_prev = {}      # (dpid, porta) -> rx_bps del campione precedente
        self.poll_enabled = False   # polling dei contatori anche senza rilevamento (raccolta dati)
        self.det_mode = 'threshold'  # 'threshold' | 'ml'
        self.ml = None          # modello caricato
        self.ml_consec = {}     # (dpid, porta) -> campioni consecutivi sopra soglia
        self._meter_ids = {}    # src_ip -> id del meter (uno per sorgente)
        wsgi = kwargs['wsgi']
        wsgi.register(AwareEnforcerAPI,
                      {aware_enforcer_instance_name: self})
        self._init_audit_log()
        hub.spawn(self._detector_loop)
        self.logger.info("AwareEnforcer avviato — API REST su porta 8080")

    def _init_audit_log(self):
        if not os.path.exists(LOG_PATH):
            with open(LOG_PATH, 'w', newline='') as f:
                csv.writer(f).writerow([
                    'timestamp', 'action_type', 'target',
                    'reason', 'confidence', 'dpid', 'esito'
                ])

    def _audit(self, action_type, target, reason, confidence, dpid, esito):
        with open(LOG_PATH, 'a', newline='') as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(), action_type, target,
                reason, confidence, dpid, esito
            ])

    @set_ev_cls(ofp_event.EventOFPStateChange,
                [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def _state_change_handler(self, ev):
        dp = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            self.datapaths[dp.id] = dp
            self.logger.info(f"Switch connesso: {dp.id}")
        elif ev.state == DEAD_DISPATCHER:
            self.datapaths.pop(dp.id, None)
            self.logger.info(f"Switch disconnesso: {dp.id}")

    def set_qos_priority(self, priority=50, confidence=1.0, reason="forecast_peak"):
        targets = list(self.datapaths.values())
        for dp in targets:
            parser = dp.ofproto_parser
            ofp    = dp.ofproto
            match  = parser.OFPMatch()
            actions = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
            inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
            mod = parser.OFPFlowMod(
                datapath=dp, priority=priority,
                match=match, instructions=inst,
                hard_timeout=600
            )
            dp.send_msg(mod)
            self._audit('QOS_PRIORITY', 'ALL', reason, confidence, dp.id, 'OK')
            self.logger.info(f"QoS priority={priority} su switch {dp.id}")
        return len(targets)

    # ------------------------------------------------------------------
    # Auto-rilevamento: monitoraggio -> decisione -> azione, tutto nel controller
    # ------------------------------------------------------------------
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_tracker(self, ev):
        """Impara dove sono i host: una porta con UN SOLO IP sorgente osservato e' una porta di accesso."""
        msg = ev.msg
        try:
            pkt = packet.Packet(msg.data)
            a, ip4 = pkt.get_protocol(arp.arp), pkt.get_protocol(ipv4.ipv4)
            src = a.src_ip if a else (ip4.src if ip4 else None)
            if src and src != '0.0.0.0':
                self._seen.setdefault((msg.datapath.id, msg.match['in_port']), set()).add(src)
        except Exception:
            pass

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats_reply(self, ev):
        dpid, now = ev.msg.datapath.id, time.time()
        for st in ev.msg.body:
            if st.port_no >= 0xffffff00:        # porta LOCAL
                continue
            key = (dpid, st.port_no)
            prev = self._pstats.get(key)
            self._pstats[key] = (now, st.rx_bytes, st.tx_bytes, st.rx_packets, st.tx_packets)
            if prev and now - prev[0] > 0.05:
                dt = now - prev[0]
                old = self._prate.get(key)
                self._rx_prev[key] = old[0] if old else 0.0
                self._prate[key] = (8.0 * max(0, st.rx_bytes - prev[1]) / dt,
                                    8.0 * max(0, st.tx_bytes - prev[2]) / dt, now,
                                    max(0, st.rx_packets - prev[3]) / dt,
                                    max(0, st.tx_packets - prev[4]) / dt)

    def port_features(self, key):
        """Feature di una porta dal campione piu' recente: le STESSE per raccolta dati e inferenza."""
        r = self._prate.get(key)
        if not r:
            return None
        rx, tx, _t, rpps, tpps = r
        return {'rx_mbps': rx / 1e6,
                'tx_mbps': tx / 1e6,
                'rx_kpps': rpps / 1e3,
                'ack_ratio': tpps / (rpps + 1.0),
                'avg_pkt_b': (rx / 8.0 / rpps) if rpps > 1 else 0.0,
                'd_rx_mbps': (rx - self._rx_prev.get(key, 0.0)) / 1e6}

    def ports_snapshot(self):
        out = []
        for key, ip in self._edge_ports().items():
            r = self._prate.get(key)
            if not r:
                continue
            f = self.port_features(key)
            d = {'ip': ip, 'dpid': key[0], 'port': key[1], 't': r[2]}
            d.update(f)
            out.append(d)
        return {'t': time.time(), 'features': FEATURES, 'ports': out}

    def _edge_ports(self):
        return {k: next(iter(v)) for k, v in self._seen.items() if len(v) == 1}

    # --- modello appreso: inferenza in puro Python (nessuna dipendenza) ---
    def load_model(self, path=ML_MODEL_PATH):
        with open(path) as f:
            m = json.load(f)
        unknown = [f for f in m['features'] if f not in FEATURES]
        if unknown:
            raise ValueError("il modello usa feature che il controller non calcola: %s" % unknown)
        self.ml = m
        self.logger.info("Modello caricato: %s (%d alberi)", m.get('model'), len(m['trees']))

    def ml_predict(self, feats):
        x = [feats[f] for f in self.ml['features']]
        acc = 0.0
        for t in self.ml['trees']:
            n = 0
            while t['left'][n] != -1:
                n = t['left'][n] if x[t['feature'][n]] <= t['threshold'][n] else t['right'][n]
            acc += t['p1'][n]
        return acc / len(self.ml['trees'])

    def _detector_loop(self):
        while True:
            hub.sleep(DET_POLL_S)
            if not (self.det_enabled or self.poll_enabled):
                continue
            for dp in list(self.datapaths.values()):
                dp.send_msg(dp.ofproto_parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))
            hub.sleep(0.1)                      # attesa delle risposte
            if not self.det_enabled:
                continue
            try:
                self._release_check()
                if self.det_mode == 'ml':
                    self._evaluate_ml()
                elif self.det_mode == 'rule':
                    self._evaluate_rule()
                else:
                    self._evaluate_threshold()
            except Exception:
                self.logger.exception("errore nel detector")

    def _protected_tx(self):
        pd, pp, cap = DET_PROTECTED
        r = self._prate.get((pd, pp))
        return r[1] if r else 0.0

    def _release_check(self):
        """Rilascio: il traffico offerto dalla sorgente limitata (contato PRIMA del meter) e' finito."""
        for ip, m in list(self.mitigations.items()):
            rr = self._prate.get((m['dpid'], m['port']))
            if rr and rr[0] < DET_RELEASE_BPS:
                m['below'] += 1
                if m['below'] >= DET_RELEASE_HOLD:
                    self.clear_rate_limit(ip, dpid=m['dpid'], reason="fine_congestione")
                    self._event('release', ip, m['dpid'], m['port'], self._protected_tx(), rr[0], None)
            else:
                m['below'] = 0

    def _evaluate_threshold(self):
        now = time.time()
        pd, pp, cap = DET_PROTECTED
        r = self._prate.get((pd, pp))
        if not r or now - r[2] > 4 * DET_POLL_S:
            return
        tx = r[1]
        self.det_consec = self.det_consec + 1 if tx >= DET_THRESHOLD * cap else 0
        if self.det_consec < DET_CONSECUTIVE:
            return
        edge = self._edge_ports()
        cands = []
        for key, ip in edge.items():
            rr = self._prate.get(key)
            if key != (pd, pp) and ip not in self.mitigations and rr:
                cands.append((rr[0], ip, key))
        if not cands:
            return
        rx, ip, (d, p) = max(cands)
        if rx < DET_SOURCE_MIN_BPS:
            return
        self.rate_limit_ip(ip, DET_LIMIT_KBPS, dpid=d,
                           confidence=min(1.0, tx / cap),
                           reason="auto-soglia: tx s%d:%d=%.1f Mbps, sorgente rx=%.1f Mbps"
                                  % (pd, pp, tx / 1e6, rx / 1e6))
        self.mitigations[ip] = {'dpid': d, 'port': p, 'below': 0}
        self._event('detect', ip, d, p, tx, rx, now)
        self.det_consec = 0

    def _evaluate_ml(self):
        if not self.ml:
            return
        self._evaluate_ports(lambda f: self.ml_predict(f), "auto-ml: p(flood)=%.2f, rx=%.1f Mbps")

    def _evaluate_rule(self):
        """Regola scritta a mano: rx >= RULE_RX_MBPS e tx < RULE_TX_MBPS (punteggio 1.0 o 0.0)."""
        self._evaluate_ports(
            lambda f: 1.0 if (f['rx_mbps'] >= RULE_RX_MBPS and f['tx_mbps'] < RULE_TX_MBPS) else 0.0,
            "auto-regola: punteggio=%.2f, rx=%.1f Mbps")

    def _evaluate_ports(self, score_fn, reason_fmt):
        now = time.time()
        for key, ip in self._edge_ports().items():
            r = self._prate.get(key)
            if not r or now - r[2] > 4 * DET_POLL_S or ip in self.mitigations:
                self.ml_consec.pop(key, None)
                continue
            p = score_fn(self.port_features(key))
            self.ml_consec[key] = self.ml_consec.get(key, 0) + 1 if p >= ML_P_THRESHOLD else 0
            if self.ml_consec[key] >= ML_CONSECUTIVE:
                tx = self._protected_tx()
                self.rate_limit_ip(ip, DET_LIMIT_KBPS, dpid=key[0], confidence=p,
                                   reason=reason_fmt % (p, r[0] / 1e6))
                self.mitigations[ip] = {'dpid': key[0], 'port': key[1], 'below': 0}
                self._event('detect', ip, key[0], key[1], tx, r[0], now, p=p)
                self.ml_consec[key] = 0

    def _event(self, kind, ip, dpid, port, tx, rx, t_detect, p=None):
        self.det_events.append({'kind': kind, 'ip': ip, 'dpid': dpid, 'port': port,
                                'tx_bps': tx, 'src_rx_bps': rx, 'p': p, 'mode': self.det_mode,
                                't_detect': t_detect, 't_action': time.time()})
        self.det_events = self.det_events[-50:]

    def set_autodetect(self, enabled, reset=False, mode=None, poll=None):
        if mode is not None:
            if mode not in ('threshold', 'ml', 'rule'):
                raise ValueError("mode deve essere 'threshold', 'ml' o 'rule'")
            if mode == 'ml':
                self.load_model()
            self.det_mode = mode
        if poll is not None:
            self.poll_enabled = bool(poll)
        if reset:
            for ip, m in list(self.mitigations.items()):
                self.clear_rate_limit(ip, dpid=m['dpid'], reason="reset")
            self.mitigations.clear()
            self.det_events = []
            self.det_consec = 0
            self.ml_consec.clear()
            self._pstats.clear()
            self._prate.clear()
            self._rx_prev.clear()
        self.det_enabled = bool(enabled)
        self.logger.info("Auto-rilevamento %s (modo %s, polling %s)",
                         "ATTIVO" if self.det_enabled else "disattivato",
                         self.det_mode, self.poll_enabled)

    def detector_state(self):
        pd, pp, cap = DET_PROTECTED
        r = self._prate.get((pd, pp))
        return {
            'enabled': self.det_enabled,
            'mode': self.det_mode,
            'ml_loaded': bool(self.ml),
            'polling': self.poll_enabled,
            'protected': {'dpid': pd, 'port': pp, 'capacity_bps': cap,
                          'threshold': DET_THRESHOLD, 'tx_bps': r[1] if r else None},
            'hosts': {ip: [k[0], k[1]] for k, ip in self._edge_ports().items()},
            'mitigations': self.mitigations,
            'events': self.det_events,
        }

    @set_ev_cls(ofp_event.EventOFPErrorMsg, MAIN_DISPATCHER)
    def _error_handler(self, ev):
        msg = ev.msg
        self.logger.error("OFPErrorMsg dpid=%s type=%s code=%s",
                          msg.datapath.id, msg.type, msg.code)
        self._audit('OF_ERROR', 'type=%s code=%s' % (msg.type, msg.code),
                    'errore dallo switch', 0, msg.datapath.id, 'ERRORE')

    def _select_dps(self, dpid=None):
        if dpid is None:
            return list(self.datapaths.values())
        dp = self.datapaths.get(int(dpid))
        return [dp] if dp else []

    def _meter_id(self, src_ip):
        if src_ip not in self._meter_ids:
            self._meter_ids[src_ip] = RL_METER_ID + len(self._meter_ids)
        return self._meter_ids[src_ip]

    def rate_limit_ip(self, src_ip, rate_kbps, dpid=None, confidence=1.0,
                      reason="congestion"):
        """Limita a rate_kbps il traffico con ipv4_src=src_ip: meter OpenFlow 1.3
        (banda 'drop') + flow che applica il meter e inoltra con NORMAL."""
        rate_kbps = int(rate_kbps)
        targets = self._select_dps(dpid)
        mid = self._meter_id(src_ip)
        for dp in targets:
            parser, ofp = dp.ofproto_parser, dp.ofproto
            # il meter va (ri)creato: prima DELETE (ignorato se assente), poi ADD
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_DELETE,
                flags=ofp.OFPMF_KBPS, meter_id=mid, bands=[]))
            band = parser.OFPMeterBandDrop(rate=rate_kbps, burst_size=RL_BURST_KBIT)
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_ADD,
                flags=ofp.OFPMF_KBPS | ofp.OFPMF_BURST | ofp.OFPMF_STATS,
                meter_id=mid, bands=[band]))
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            inst = [parser.OFPInstructionMeter(mid),
                    parser.OFPInstructionActions(
                        ofp.OFPIT_APPLY_ACTIONS,
                        [parser.OFPActionOutput(ofp.OFPP_NORMAL)])]
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, priority=RL_PRIORITY, match=match,
                instructions=inst, hard_timeout=600))
            self.rate_limits[(dp.id, src_ip)] = rate_kbps
            self._audit('RATE_LIMIT', src_ip,
                        '%s (%d kbit/s)' % (reason, rate_kbps),
                        confidence, dp.id, 'INVIATO')
            self.logger.warning("RATE LIMIT %s a %d kbit/s su switch %s",
                                src_ip, rate_kbps, dp.id)
        return len(targets)

    def clear_rate_limit(self, src_ip, dpid=None, reason="end_of_mitigation"):
        """Rimuove la regola di rate-limit e il meter."""
        targets = self._select_dps(dpid)
        mid = self._meter_id(src_ip)
        for dp in targets:
            parser, ofp = dp.ofproto_parser, dp.ofproto
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofp.OFPFC_DELETE_STRICT,
                priority=RL_PRIORITY, match=match,
                out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY))
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_DELETE,
                flags=ofp.OFPMF_KBPS, meter_id=mid, bands=[]))
            self.rate_limits.pop((dp.id, src_ip), None)
            self.mitigations.pop(src_ip, None)
            self._audit('RATE_LIMIT_CLEAR', src_ip, reason, 1.0, dp.id, 'INVIATO')
        return len(targets)

    def block_ip(self, src_ip, confidence=1.0, reason="anomaly"):
        targets = list(self.datapaths.values())
        for dp in targets:
            parser = dp.ofproto_parser
            ofp    = dp.ofproto
            match  = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            inst   = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, [])]
            mod = parser.OFPFlowMod(
                datapath=dp, priority=100,
                match=match, instructions=inst,
                hard_timeout=300
            )
            dp.send_msg(mod)
            self._audit('BLOCK_IP', src_ip, reason, confidence, dp.id, 'OK')
            self.logger.warning(f"BLOCCO IP {src_ip} su switch {dp.id}")
        return len(targets)


class AwareEnforcerAPI(ControllerBase):
    def __init__(self, req, link, data, **config):
        super().__init__(req, link, data, **config)
        self.enforcer = data[aware_enforcer_instance_name]

    @route('aware', '/aware/status', methods=['GET'])
    def status(self, req, **kwargs):
        body = json.dumps({
            'status': 'ok',
            'switches': list(self.enforcer.datapaths.keys()),
            'n_switches': len(self.enforcer.datapaths)
        })
        return self._response(body)

    @route('aware', '/aware/qos', methods=['POST'])
    def qos(self, req, **kwargs):
        try:
            data       = json.loads(req.body)
            priority   = int(data.get('priority', 50))
            reason     = data.get('reason', 'forecast_peak')
            confidence = float(data.get('confidence', 1.0))
            n = self.enforcer.set_qos_priority(
                priority=priority, confidence=confidence, reason=reason)
            body = json.dumps({
                'action': 'QOS_PRIORITY',
                'priority': priority,
                'switches_updated': n,
                'status': 'ok'
            })
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/block', methods=['POST'])
    def block(self, req, **kwargs):
        try:
            data       = json.loads(req.body)
            src_ip     = data['src_ip']
            confidence = float(data.get('confidence', 1.0))
            reason     = data.get('reason', 'anomaly_detected')
            n = self.enforcer.block_ip(
                src_ip=src_ip, confidence=confidence, reason=reason)
            body = json.dumps({
                'action': 'BLOCK_IP',
                'src_ip': src_ip,
                'switches_updated': n,
                'status': 'ok'
            })
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/ratelimit', methods=['POST'])
    def ratelimit(self, req, **kwargs):
        try:
            data       = json.loads(req.body)
            src_ip     = data['src_ip']
            rate_kbps  = int(data['rate_kbps'])
            dpid       = data.get('dpid')
            confidence = float(data.get('confidence', 1.0))
            reason     = data.get('reason', 'congestion')
            n = self.enforcer.rate_limit_ip(
                src_ip=src_ip, rate_kbps=rate_kbps, dpid=dpid,
                confidence=confidence, reason=reason)
            body = json.dumps({
                'action': 'RATE_LIMIT', 'src_ip': src_ip,
                'rate_kbps': rate_kbps, 'switches_updated': n,
                'status': 'ok' if n else 'nessuno switch'})
            return self._response(body, status=200 if n else 404)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/ratelimit', methods=['DELETE'])
    def ratelimit_clear(self, req, **kwargs):
        try:
            data   = json.loads(req.body)
            n = self.enforcer.clear_rate_limit(
                src_ip=data['src_ip'], dpid=data.get('dpid'))
            body = json.dumps({'action': 'RATE_LIMIT_CLEAR',
                               'switches_updated': n, 'status': 'ok'})
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/autodetect', methods=['POST'])
    def autodetect(self, req, **kwargs):
        try:
            data = json.loads(req.body or b'{}')
            self.enforcer.set_autodetect(data.get('enabled', True), data.get('reset', False),
                                         mode=data.get('mode'), poll=data.get('poll'))
            return self._response(json.dumps({'enabled': self.enforcer.det_enabled,
                                              'mode': self.enforcer.det_mode, 'status': 'ok'}))
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/ports', methods=['GET'])
    def ports(self, req, **kwargs):
        try:
            return self._response(json.dumps(self.enforcer.ports_snapshot()))
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=500)

    @route('aware', '/aware/detector', methods=['GET'])
    def detector(self, req, **kwargs):
        try:
            return self._response(json.dumps(self.enforcer.detector_state()))
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=500)

    @route('aware', '/aware/audit', methods=['GET'])
    def audit(self, req, **kwargs):
        try:
            with open(LOG_PATH, 'r') as f:
                rows = list(csv.DictReader(f))
            body = json.dumps({'audit_trail': rows[-20:], 'total': len(rows)})
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=500)

    def _response(self, body, status=200):
        from webob import Response
        res = Response(content_type='application/json',
                       body=body.encode('utf-8'), status=status)
        return res
