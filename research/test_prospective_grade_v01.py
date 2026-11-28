import copy,json,unittest
from prospective_grade_v01 import extract,grade,REGISTRY,sha
class GradeTests(unittest.TestCase):
    def setUp(self):
        self.r=json.loads(REGISTRY.read_text())
        self.a={"registry_version":self.r["version"],"frozen_at":"2026-11-28T18:00:00Z","predictions":[{"event_id":"123","market":"total_points","entity_id":"GAME","threshold":52.5,"model_id":"totals_direct_logistic_v01","p_over":.6,"kickoff":"2026-11-28T19:00:00Z"},{"event_id":"123","market":"team_total_offense_yards","entity_id":"10","threshold":349.5,"model_id":"yardage_hybrid_v01","p_over":.7,"kickoff":"2026-11-28T19:00:00Z"}]}
        self.m={"stage_a_sha256":sha(self.a),"supported_games":[{"event_id":123,"kickoff":"2026-11-28T19:00:00Z","home_id":10,"away_id":20}]}
        self.p={"header":{"id":"123","competitions":[{"date":"2026-11-28T19:00:00Z","status":{"type":{"completed":True,"state":"post","name":"STATUS_FINAL"}},"competitors":[{"id":"10","homeAway":"home","score":"31"},{"id":"20","homeAway":"away","score":"24"}]}]},"boxscore":{"teams":[{"team":{"id":"10"},"statistics":[{"name":"totalYards","displayValue":"400"},{"name":"rushingYards","displayValue":"150"},{"name":"netPassingYards","displayValue":"250"}]}]}}
    def run_grade(self):return grade(self.a,self.m,self.r,{"123":extract(self.p,"123")})
    def test_final(self):
        g=self.run_grade()
        self.assertEqual(g["graded_rows"],2)
        self.assertEqual([r["actual"] for r in g["rows"]],[55,400])
        self.assertEqual([r["correct"] for r in g["rows"]],[1,1])
    def test_in_progress(self):
        self.p["header"]["competitions"][0]["status"]["type"]["completed"]=False
        self.assertEqual(self.run_grade()["pending_rows"],2)
    def test_yardage_disagreement(self):
        self.p["boxscore"]["teams"][0]["statistics"][0]["displayValue"]="390"
        g=self.run_grade()
        self.assertEqual(g["review_rows"],1)
        self.assertEqual(g["graded_rows"],1)
    def test_hash(self):
        self.a["predictions"][0]["p_over"]=.9
        with self.assertRaises(ValueError):self.run_grade()
    def test_wrong_game(self):
        self.p["header"]["id"]="124"
        with self.assertRaises(ValueError):self.run_grade()
    def test_changed_kickoff(self):
        self.p["header"]["competitions"][0]["date"]="2026-11-28T20:00:00Z"
        self.assertEqual(self.run_grade()["review_rows"],2)
    def test_missing_boxscore(self):
        del self.p["boxscore"]
        self.assertEqual(self.run_grade()["review_rows"],1)
    def test_invalid_team(self):
        self.a["predictions"][1]["entity_id"]="99";self.m["stage_a_sha256"]=sha(self.a)
        with self.assertRaises(ValueError):self.run_grade()
    def test_duplicate_forecast(self):
        self.a["predictions"].append(copy.deepcopy(self.a["predictions"][0]));self.m["stage_a_sha256"]=sha(self.a)
        with self.assertRaises(ValueError):self.run_grade()
if __name__=="__main__":unittest.main()
