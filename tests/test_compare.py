"""Compare offers page (/?view=compare). Stub S3 / SES only."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_deal_gate as dg  # noqa: E402

lf, B = dg.lf, dg.B
SELL, FUND, DIRECT = 5011675, 5077906, 6250090


def deal(i, structure=FUND, stage=111800, company=10, people=(900,), side=SELL, **cf):
    fields = {"custom_label_1958": side, "custom_label_3064360": [structure], "custom_label_4012491": time.strftime("%Y/%m/%d")}
    fields.update({"custom_label_" + k[1:]: v for k, v in cf.items()})
    return {"id": i, "name": "SELLERSECRET deal", "company_id": company, "deal_stage": {"id": stage}, "value": 77777,
            "people": [{"id": p} for p in people], "primary_contact_id": (people or [None])[0], "custom_fields": fields}


DEALS = [
    deal(1, _4009563=2.0, _3940560=4, _3940558=0, _3940559=0, _3938743=7000228, _3064330=5077834),
    deal(2, _4009563=2.0, _3940560=7, _3940558=0, _3940559=15, _3938743=7000229, _3064645=913000),
    deal(3, DIRECT, _3064339=43.31, _3064330=5077831),
    deal(4, DIRECT, _4013323=7223458, _3064339=11.11),               # Private
    deal(5, stage=2094373, _3940560=1.23),                           # Hold
    deal(6, people=(901,), _3940560=1.23),                           # broker's deal
    deal(7, 5077903, _3064339=11.11),                                # forward
    deal(8, company=20, _3940560=1.23), deal(9, company=20),         # restricted company
    deal(10, company=30),
]
COMPANIES = [
    {"id": 10, "name": "Acme", "custom_fields": {"custom_label_3064363": 20.0, "custom_label_3790429": 1.0}},
    {"id": 20, "name": "BadCo", "custom_fields": {lf.RS_FIELD: [lf.RS_OPTION]}},
    {"id": 30, "name": "Solo", "custom_fields": {}},
]
PEOPLE = dg.PEOPLE + [
    {"id": 900, "first_name": "Sel", "last_name": "SELLERSECRET", "email": "sel@s.com", "custom_fields": {}},
    {"id": 901, "first_name": "Bro", "email": "bro@s.com", "custom_fields": {"custom_label_3759163": 6577160}},
    {"id": 106, "first_name": "Col", "email": "col@y.com", "company": {"name": "Ann Co"}, "custom_fields": {}},
]


def reset():
    lf._FEED_RAW_CACHE.update(ts=0.0, deals=None, companies=None)
    lf._RS_CACHE.update(ts=0.0, val=None)
    lf._RS_LIVE["val"] = {}
    lf._VIS_OVERRIDES_CACHE.update(ts=0.0, val=None)
    lf._TR_UNAVAILABLE_CACHE.update(ts=0.0, val=None)
    lf._TR_COMPANIES_CACHE.update(ts=0.0, val=None)
    lf._PIPELINE_UPDATED_CACHE.update(ts=0.0, map={})


class Base(unittest.TestCase):
    def setUp(self):
        self.s3 = dg.reset(lf, switch=True)
        reset()
        self.addCleanup(reset)
        self.put(deals=DEALS)

    def put(self, deals, people=PEOPLE):
        for key, val in (("deals.json", {"deals": deals}), ("companies.json", {"companies": COMPANIES}),
                         (dg.SLIM, {"people": people})):
            dg.S3.objects[(B, key)] = json.dumps(val).encode()

    def get(self, email=None, admin=False, **qp):
        cookies = {"admin_key": dg.ADMIN} if admin else {}
        if email:
            cookies["gg_id"] = dg.gg_id(email)
        return dg.run(lf, qp=dict({"view": "compare"}, **qp), cookies=cookies)

    def rows(self, r):
        return json.loads(re.search(r'id="cmp-data">(.*?)</script>', r["body"]).group(1))


class Page(Base):
    def test_not_cleared_gets_no_terms_and_no_count(self):
        for email in (None, "hal@x.com", "ned@x.com", "stranger@z.com"):
            r = self.get(email, company="10", deal="1")
            self.assertEqual(r["statusCode"], 200)
            self.assertIn("gate-box", r["body"])
            self.assertIn("Compare Acme offers", r["body"])
            for leak in ("cmp-data", "43.31", "SPV 1", "Direct 1", "913000", "SELLERSECRET", "/deal/1"):
                self.assertNotIn(leak, r["body"], (email, leak))
            self.assertIn("no-store", r["headers"]["Cache-Control"])
            self.assertNotIn("cmp-index", re.sub(r"<style>.*?</style>", "", self.get(email)["body"], flags=re.S))

    def test_cleared_viewer_sees_only_what_a_buyer_may(self):
        r = self.get("ann@x.com", company="10", deal="3")
        d = self.rows(r)
        self.assertEqual([x["id"] for x in d["rows"]], ["1", "2", "3"])
        self.assertEqual([x["label"] for x in d["rows"]], ["SPV 1", "SPV 2", "Direct 1"])
        self.assertEqual(d["deal"], "3")
        self.assertEqual(d["ref"], 2.0)
        self.assertAlmostEqual(d["rows"][2]["val"], 43.31 / 20)
        self.assertEqual([x["comm"] for x in d["rows"]], [True, True, False])   # gross already includes it
        for leak in ("SELLERSECRET", "77777", "11.11", "1.23", "sel@s.com"):
            self.assertNotIn(leak, r["body"])
        self.assertIn("noindex", r["body"])
        self.assertIn("DISCLOSURE: Chad Gracia", r["body"])

    def test_disclosures_sit_above_the_results(self):
        b = self.get("ann@x.com", company="10")["body"]
        self.assertLess(b.index("For educational and informational purposes only"), b.index('id="cmp-list"'))
        for t in ("mathematical estimates", "not guarantees of future results", "do not reflect actual investment results",
                  "Results will vary with each use and over time", "may have similar or better characteristics",
                  "not a recommendation", "We receive a commission"):
            self.assertIn(t, b)
        self.assertNotRegex(lf.CMP_JS, r"comes out best|Best for")

    def test_by_name_index_restricted_unknown(self):
        self.assertEqual(len(self.rows(self.get("ann@x.com", company="acme"))["rows"]), 3)
        idx = self.get("ann@x.com")["body"]
        self.assertIn("2 SPVs · 1 direct", idx)
        for n in ("BadCo", "Solo"):
            self.assertNotIn(n, idx)
        for kw in ({"email": "ann@x.com"}, {"admin": True}, {}):
            b = self.get(company="20", **kw)["body"]
            self.assertIn("This company is restricted", b)
            self.assertNotIn("cmp-data", b)
        self.assertEqual(self.get("ann@x.com", company="999")["statusCode"], 404)
        self.assertNotIn("<script>x", self.get("ann@x.com", company="<script>x")["body"])

    def test_fails_closed(self):
        for key in (dg.SLIM, "deals.json", "companies.json"):
            self.setUp()
            lf._people_slim_cache.update(etag=None, checked_at=0.0, by_id=None, by_email=None, dg_by_id=None)
            lf._people_slim_cache.pop("intermediary_ids", None)
            del dg.S3.objects[(B, key)]
            r = self.get("ann@x.com", company="10")
            self.assertEqual(r["statusCode"], 503, key)
            self.assertNotIn("43.31", r["body"])

    def test_live_intro_hides_other_offers(self):
        for buyer, viewer in ((101, "ann@x.com"), (106, "ann@x.com")):     # herself, or a colleague
            self.setUp()
            self.put(DEALS + [deal(50, side=5077819, people=(buyer, 900), _4008329=7207579)])
            r = self.get(viewer, company="10")
            self.assertIn("already in a deal on Acme", r["body"])
            self.assertNotIn("cmp-data", r["body"])
        self.setUp()
        self.put(DEALS + [deal(50, side=5077819, people=(101, 900), _4008329=7207585)])   # Passed
        self.assertIn("cmp-data", self.get("ann@x.com", company="10")["body"])

    def test_direct_only_without_last_round_price(self):
        self.put([deal(1, DIRECT, company=30, _3064339=50), deal(2, DIRECT, company=30, _3064339=45), deal(3, DIRECT, company=30)])
        d = self.rows(self.get("ann@x.com", company="30"))
        a, b, c = d["rows"]
        self.assertTrue(a["rel"] and b["rel"])
        self.assertAlmostEqual(a["val"] / b["val"], 50 / 45)
        self.assertIsNone(c["val"])


class Beat(Base):
    BODY = {"company": "10", "name": "Other SPV", "up": 0, "mg": 0, "ca": 0, "cm": 2, "val": "", "amount": 100000, "exit": 5, "years": 5}

    def post(self, email, body=None, origin=lf.DG_SITE):
        return dg.run(lf, qp={"view": "compare-beat"}, cookies={"gg_id": dg.gg_id(email)} if email else {}, method="POST",
                      body=json.dumps(body or self.BODY), headers={"origin": origin, "content-type": "application/json"})

    def test_beat(self):
        dg.SES.sent.clear()
        self.assertEqual(self.post(None)["statusCode"], 403)
        self.assertEqual(self.post("hal@x.com")["statusCode"], 403)
        self.assertEqual(self.post("ann@x.com", origin="https://evil.example")["statusCode"], 403)
        self.assertEqual(self.post("ann@x.com", dict(self.BODY, up=99))["statusCode"], 400)
        self.assertEqual(self.post("ann@x.com", dict(self.BODY, company="20"))["statusCode"], 404)
        self.assertEqual(dg.SES.sent, [])
        codes = [self.post("ann@x.com")["statusCode"] for _ in range(lf.CMP_BEATS_PER_DAY + 1)]
        self.assertEqual(codes, [200] * lf.CMP_BEATS_PER_DAY + [429])
        m = dg.SES.sent[0]
        self.assertEqual(m["Destination"], {"ToAddresses": ["cgracia@rainmakersecurities.com"]})
        self.assertIn("Ann Clear", m["Message"]["Body"]["Text"]["Data"])
        self.assertEqual(dg.run(lf, qp={"view": "compare-beat"})["statusCode"], 405)


@unittest.skipUnless(shutil.which("node"), "node not installed")
class Maths(unittest.TestCase):
    def js(self, expr):
        core = re.search(r"// @@CORE_BEGIN(.*?)// @@CORE_END", lf.CMP_JS, re.S).group(1)
        return json.loads(subprocess.check_output(["node", "-e", core + f";console.log(JSON.stringify({expr}))"]))

    def test_script_parses(self):
        subprocess.run(["node", "--check", "-"], input=lf.CMP_JS.encode(), check=True)

    def test_matches_blockbook_examples(self):
        # Chad's 4/0/0 vs 7/0/15 at 5x and 2x, before commission.
        for up, ca, x, want in ((4, 0, 5, 4.8), (7, 15, 5, 4.1025), (4, 0, 2, 1.92), (7, 15, 2, 1.731)):
            c = self.js(f"cmpCalc({{up:{up},mg:0,ca:{ca}}},{{amount:100000,exit:{x},years:5,ref:1,rate:.05}})")
            self.assertAlmostEqual(c["mult"], want, 6)

    def test_commission_only_where_not_included(self):
        s = "{amount:100000,exit:5,years:5,ref:2,rate:.05,kind:'all'}"
        self.assertAlmostEqual(self.js(f"cmpCalc({{up:0,mg:0,ca:0,comm:true,val:2}},{s})")["paid"], 105000)
        self.assertAlmostEqual(self.js(f"cmpCalc({{comm:false,val:2}},{s})")["paid"], 100000)
        # An SPV and a direct transfer at one valuation: the direct offer wins by the commission.
        r = self.js("cmpRank([{id:'a',kind:'spv',comm:true,val:2,up:0,mg:0,ca:0},{id:'b',kind:'direct',price:9,val:2}],%s)"
                    ".on.map(o=>[o.r.id,o.rank])" % s)
        self.assertEqual(r, [["b", 1], ["a", 2]])

    def test_filters_and_unranked(self):
        rows = ("[{id:'a',kind:'spv',cls:'Preferred',layers:'2-layer',val:1,min:5e5},{id:'b',kind:'spv',cls:'Common',val:1,fees:'none'},"
                "{id:'c',kind:'direct',cls:'Common',price:5,val:1,unconf:'x'},{id:'d',kind:'direct',price:5,val:1,rel:true},"
                "{id:'e',kind:'direct',val:null}]")
        f = "cmpRank(%s,Object.assign({amount:1e5,exit:5,years:5,ref:1,rate:0},%s))"
        self.assertEqual(self.js(f % (rows, "{kind:'all'}") + ".off.map(o=>o.r.id+o.st)"), ["amin", "drel", "bfees", "eprice", "cunconf"])
        self.assertEqual(self.js(f % (rows, "{kind:'direct'}") + ".on.map(o=>o.r.id)"), ["d"])
        self.assertEqual(self.js(f % (rows, "{kind:'all',amount:5e5,single:true}") + ".on.map(o=>o.r.id)"), [])
        self.assertEqual(self.js("['300k','$1.5m','1,000','x','0'].map(cmpMoneyIn)"), [300000, 1500000, 1000, None, None])


if __name__ == "__main__":
    unittest.main()
