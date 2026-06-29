"""
Aware-Net — Enforcer
====================
Applicazione Ryu che espone API REST per ricevere azioni dal modulo ML
e tradurle in regole OpenFlow sugli switch del VDC.
"""

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ipv4
from ryu.app.wsgi import ControllerBase, WSGIApplication, route
from ryu.lib import dpid as dpid_lib
import json
import logging
import os
import csv
from datetime import datetime

LOG_PATH = os.path.expanduser('~/aware_net/results/audit_trail.csv')
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

aware_enforcer_instance_name = 'aware_enforcer_api'

class AwareEnforcer(app_manager.RyuApp):
    """
    Controller Ryu con API REST per il policy enforcement.
    Riceve Action Events dal Resource Forecaster e dall'Anomaly Detector
    e li traduce in modifiche alle flow table degli switch OpenFlow.
    """
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.mac_to_port = {}
        wsgi = kwargs['wsgi']
        wsgi.register(AwareEnforcerAPI,
                      {aware_enforcer_instance_name: self})
        self._init_audit_log()
        self.logger.info("AwareEnforcer avviato — API REST su porta 8080")

    def _init_audit_log(self):
        if not os.path.exists(LOG_PATH):
            with open(LOG_PATH, 'w', newline='') as f:
                csv.writer(f).writerow([
                    'timestamp', 'action_type', 'target_ip',
                    'reason', 'confidence', 'dpid', 'priority', 'esito'
                ])

    def _audit(self, action_type, target_ip, reason, confidence, dpid, priority, esito):
        with open(LOG_PATH, 'a', newline='') as f:
            csv.writer(f).writerow([
                datetime.now().isoformat(), action_type, target_ip,
                reason, confidence, dpid, priority, esito
            ])

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, MAIN_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        self.datapaths[dp.id] = dp
        self.logger.info(f"Switch connesso: {dp.id}")
        # Installa regola default: invia pacchetti sconosciuti al controller
        ofp  = dp.ofproto
        parser = dp.ofproto_parser
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER,
                                          ofp.OFPCML_NO_BUFFER)]
        self._add_flow(dp, 0, match, actions)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        dp  = msg.datapath
        ofp = dp.ofproto
        parser = dp.ofproto_parser
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]

        dst = eth.dst
        src = eth.src
        dpid = dp.id
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src] = in_port

        out_port = self.mac_to_port[dpid].get(dst, ofp.OFPP_FLOOD)
        actions  = [parser.OFPActionOutput(out_port)]

        if out_port != ofp.OFPP_FLOOD:
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst, eth_src=src)
            self._add_flow(dp, 1, match, actions)

        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        out  = parser.OFPPacketOut(
            datapath=dp, buffer_id=msg.buffer_id,
            in_port=in_port, actions=actions, data=data
        )
        dp.send_msg(out)

    def _add_flow(self, dp, priority, match, actions,
                  hard_timeout=0, idle_timeout=0):
        ofp    = dp.ofproto
        parser = dp.ofproto_parser
        inst   = [parser.OFPInstructionActions(
            ofp.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=dp, priority=priority, match=match,
            instructions=inst, hard_timeout=hard_timeout,
            idle_timeout=idle_timeout
        )
        dp.send_msg(mod)

    def block_ip(self, src_ip, dpid=None, confidence=1.0, reason="anomaly"):
        """
        Blocca tutto il traffico da un IP sorgente.
        Chiamato dall'API REST quando il modello rileva un'anomalia.
        """
        targets = ([self.datapaths[dpid]] if dpid and dpid in self.datapaths
                   else list(self.datapaths.values()))
        for dp in targets:
            parser = dp.ofproto_parser
            match  = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            # Nessuna azione = drop
            self._add_flow(dp, priority=100, match=match, actions=[],
                           hard_timeout=300, idle_timeout=60)
            self._audit('BLOCK_IP', src_ip, reason, confidence,
                        dp.id, 100, 'OK')
            self.logger.warning(
                f"BLOCCO IP {src_ip} su switch {dp.id} "
                f"(confidence={confidence:.2f}, reason={reason})"
            )
        return len(targets)

    def set_qos_priority(self, src_ip=None, dpid=None,
                         priority=50, confidence=1.0, reason="forecast_peak"):
        """
        Imposta priorità QoS per un flusso.
        Chiamato quando l'LSTM prevede un picco di carico.
        """
        targets = ([self.datapaths[dpid]] if dpid and dpid in self.datapaths
                   else list(self.datapaths.values()))
        for dp in targets:
            parser = dp.ofproto_parser
            ofp    = dp.ofproto
            if src_ip:
                match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            else:
                match = parser.OFPMatch()
            actions = [parser.OFPActionOutput(ofp.OFPP_NORMAL)]
            self._add_flow(dp, priority=priority, match=match,
                           actions=actions, hard_timeout=600)
            self._audit('QOS_PRIORITY', src_ip or 'ALL', reason,
                        confidence, dp.id, priority, 'OK')
            self.logger.info(
                f"QoS priority={priority} su switch {dp.id} "
                f"(reason={reason})"
            )
        return len(targets)

    def remove_block(self, src_ip, dpid=None):
        """Rimuove il blocco su un IP (undo action)."""
        targets = ([self.datapaths[dpid]] if dpid and dpid in self.datapaths
                   else list(self.datapaths.values()))
        for dp in targets:
            parser = dp.ofproto_parser
            ofp    = dp.ofproto
            match  = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            mod = parser.OFPFlowMod(
                datapath=dp,
                command=ofp.OFPFC_DELETE,
                out_port=ofp.OFPP_ANY,
                out_group=ofp.OFPG_ANY,
                match=match
            )
            dp.send_msg(mod)
            self._audit('UNBLOCK_IP', src_ip, 'manual_undo', 1.0,
                        dp.id, 100, 'OK')
            self.logger.info(f"Rimosso blocco IP {src_ip} su switch {dp.id}")
        return len(targets)


class AwareEnforcerAPI(ControllerBase):
    """
    API REST esposta da AwareEnforcer.
    Base URL: http://localhost:8080/aware
    """

    def __init__(self, req, link, data, **config):
        super().__init__(req, link, data, **config)
        self.enforcer = data[aware_enforcer_instance_name]

    @route('aware', '/aware/status', methods=['GET'])
    def status(self, req, **kwargs):
        """GET /aware/status — stato del controller"""
        body = json.dumps({
            'status': 'ok',
            'switches': list(self.enforcer.datapaths.keys()),
            'n_switches': len(self.enforcer.datapaths)
        })
        return self._response(body)

    @route('aware', '/aware/block', methods=['POST'])
    def block(self, req, **kwargs):
        """
        POST /aware/block
        Body: {"src_ip": "10.0.1.1", "confidence": 0.95, "reason": "anomaly"}
        """
        try:
            data = json.loads(req.body)
            src_ip     = data['src_ip']
            confidence = float(data.get('confidence', 1.0))
            reason     = data.get('reason', 'anomaly_detected')
            n = self.enforcer.block_ip(src_ip, confidence=confidence,
                                        reason=reason)
            body = json.dumps({
                'action': 'BLOCK_IP',
                'src_ip': src_ip,
                'switches_updated': n,
                'status': 'ok'
            })
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/qos', methods=['POST'])
    def qos(self, req, **kwargs):
        """
        POST /aware/qos
        Body: {"priority": 50, "reason": "forecast_peak", "confidence": 0.88}
        """
        try:
            data = json.loads(req.body)
            priority   = int(data.get('priority', 50))
            reason     = data.get('reason', 'forecast_peak')
            confidence = float(data.get('confidence', 1.0))
            src_ip     = data.get('src_ip', None)
            n = self.enforcer.set_qos_priority(
                src_ip=src_ip, priority=priority,
                confidence=confidence, reason=reason
            )
            body = json.dumps({
                'action': 'QOS_PRIORITY',
                'priority': priority,
                'switches_updated': n,
                'status': 'ok'
            })
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/unblock', methods=['POST'])
    def unblock(self, req, **kwargs):
        """
        POST /aware/unblock
        Body: {"src_ip": "10.0.1.1"}
        """
        try:
            data   = json.loads(req.body)
            src_ip = data['src_ip']
            n = self.enforcer.remove_block(src_ip)
            body = json.dumps({
                'action': 'UNBLOCK_IP',
                'src_ip': src_ip,
                'switches_updated': n,
                'status': 'ok'
            })
            return self._response(body)
        except Exception as e:
            return self._response(json.dumps({'error': str(e)}), status=400)

    @route('aware', '/aware/audit', methods=['GET'])
    def audit(self, req, **kwargs):
        """GET /aware/audit — ultime 20 azioni nel log"""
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
