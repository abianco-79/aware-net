from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.app.wsgi import ControllerBase, WSGIApplication, route
import json
import logging
import os
import csv
from datetime import datetime

LOG_PATH = os.path.expanduser('~/aware_net/results/audit_trail.csv')
os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

aware_enforcer_instance_name = 'aware_enforcer_api'

# rate-limit via OpenFlow meter (OF 1.3): una regola per sorgente
RL_PRIORITY = 200      # sopra le regole di simple_switch_13 (priorita' 1)
RL_METER_ID = 1
RL_BURST_KBIT = 1000   # ~125 KB: circa 100 ms alla velocita' limite di 10 Mbps

class AwareEnforcer(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.rate_limits = {}   # (dpid, src_ip) -> rate_kbps
        wsgi = kwargs['wsgi']
        wsgi.register(AwareEnforcerAPI,
                      {aware_enforcer_instance_name: self})
        self._init_audit_log()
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

    def rate_limit_ip(self, src_ip, rate_kbps, dpid=None, confidence=1.0,
                      reason="congestion"):
        """Limita a rate_kbps il traffico con ipv4_src=src_ip: meter OpenFlow 1.3
        (banda 'drop') + flow che applica il meter e inoltra con NORMAL."""
        rate_kbps = int(rate_kbps)
        targets = self._select_dps(dpid)
        for dp in targets:
            parser, ofp = dp.ofproto_parser, dp.ofproto
            # il meter va (ri)creato: prima DELETE (ignorato se assente), poi ADD
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_DELETE,
                flags=ofp.OFPMF_KBPS, meter_id=RL_METER_ID, bands=[]))
            band = parser.OFPMeterBandDrop(rate=rate_kbps, burst_size=RL_BURST_KBIT)
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_ADD,
                flags=ofp.OFPMF_KBPS | ofp.OFPMF_BURST | ofp.OFPMF_STATS,
                meter_id=RL_METER_ID, bands=[band]))
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            inst = [parser.OFPInstructionMeter(RL_METER_ID),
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
        for dp in targets:
            parser, ofp = dp.ofproto_parser, dp.ofproto
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=src_ip)
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofp.OFPFC_DELETE_STRICT,
                priority=RL_PRIORITY, match=match,
                out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY))
            dp.send_msg(parser.OFPMeterMod(
                datapath=dp, command=ofp.OFPMC_DELETE,
                flags=ofp.OFPMF_KBPS, meter_id=RL_METER_ID, bands=[]))
            self.rate_limits.pop((dp.id, src_ip), None)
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
