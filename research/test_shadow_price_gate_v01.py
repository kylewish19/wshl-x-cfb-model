import copy
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from shadow_price_gate_v01 import gate,sha,decimal,REGISTRY,EARLIEST_FREEZE

class GateTests(unittest.TestCase):
    def setUp(self):
        self.reg=json.loads(REGISTRY.read_text())
        t=max(datetime.now(timezone.utc)-timedelta(seconds=10),EARLIEST_FREEZE+timedelta(seconds=1))
        self.a={"registry_version":self.reg["version"],"frozen_at":t.isoformat(),"predictions":[{"event_id":"TEST","entity_id":"GAME","market":"total_points","threshold":52.5,"model_id":"totals_direct_logistic_v01","p_over":.60,"kickoff":(t+timedelta(hours=1)).isoformat()}]}
        self.b={"stage_a_sha256":sha(self.a),"priced_at":(t+timedelta(seconds=2)).isoformat(),"sportsbook":"FanDuel","quotes":[{"event_id":"TEST","entity_id":"GAME","market":"total_points","threshold":52.5,"side":"over","american_odds":-110,"sportsbook":"FanDuel","evidence_id":"synthetic-test-only","captured_at":(t+timedelta(seconds=1)).isoformat()}]}
    def refresh(self):self.b["stage_a_sha256"]=sha(self.a)
    def test_positive_ev(self):
        r=gate(self.a,self.b,self.reg)
        self.assertEqual(r["status"],"shadow_only")
        self.assertEqual(r["rows"][0]["status"],"eligible_shadow")
        self.assertAlmostEqual(r["rows"][0]["ev"],.60*(1+100/110)-1)
    def test_price_gate(self):
        self.b["quotes"][0]["american_odds"]=-180
        self.assertEqual(gate(self.a,self.b,self.reg)["rows"][0]["status"],"pass")
    def test_probability_gate(self):
        self.a["predictions"][0]["p_over"]=.54; self.refresh()
        self.b["quotes"][0]["american_odds"]=150
        self.assertEqual(gate(self.a,self.b,self.reg)["rows"][0]["status"],"pass")
    def test_mutation(self):
        self.a["predictions"][0]["p_over"]=.9
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_wrong_book(self):
        self.b["quotes"][0]["sportsbook"]="Other"
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_post_kickoff(self):
        self.a["predictions"][0]["kickoff"]=self.b["priced_at"];self.refresh()
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_unsupported_line(self):
        self.a["predictions"][0]["threshold"]=53.5;self.refresh()
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_duplicate_prediction(self):
        self.a["predictions"].append(copy.deepcopy(self.a["predictions"][0]));self.refresh()
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_correlation(self):
        r=copy.deepcopy(self.a["predictions"][0]);r["threshold"]=49.5;r["p_over"]=.7
        self.a["predictions"].append(r);self.refresh()
        q=copy.deepcopy(self.b["quotes"][0]);q["threshold"]=49.5;self.b["quotes"].append(q)
        rows=gate(self.a,self.b,self.reg)["rows"]
        self.assertEqual([r["status"] for r in rows],["correlated_pass","eligible_shadow"])
    def test_stale(self):
        t=datetime.fromisoformat(self.a["frozen_at"])-timedelta(hours=2)
        self.b["quotes"][0]["captured_at"]=t.isoformat()
        with self.assertRaises(ValueError):gate(self.a,self.b,self.reg)
    def test_odds(self):
        self.assertEqual(decimal(150),2.5)
        self.assertEqual(decimal(-200),1.5)
        with self.assertRaises(ValueError):decimal(-90)
if __name__=="__main__":unittest.main()
