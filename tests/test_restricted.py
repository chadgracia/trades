"""RMS Restricted companies on trades. Fakes only."""
import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_transferability as tt  # noqa: E402

lf, B = tt.lf, tt.B
FLAG = {lf.RS_FIELD: [lf.RS_OPTION]}
ROWS = [{"id": 1, "company": "Alpha"}, {"id": 2, "company": "Renamed"}, {"id": 3, "company": "BadCo "}]
RAW = [{"id": 1, "company_id": 10, "custom_fields": {}}, {"id": 2, "company_id": 20, "custom_fields": {}}]
COMPANIES = [{"id": 10, "name": "Alpha", "custom_fields": {}}, {"id": 20, "name": "BadCo", "custom_fields": FLAG}]


class Restricted(unittest.TestCase):
    def setUp(self):
        tt.reset()
        self.addCleanup(tt.reset)

    def s3(self, companies=COMPANIES, lst=None):
        objs = {(B, "deals.json"): {"deals": RAW}, (B, "companies.json"): {"companies": companies},
                (B, "transferability-field.json"): dict(tt.FIELD, resolved_at=9e12)}
        if lst is not None:
            objs[(B, lf.RS_LIST_KEY)] = {"companies": lst}
        fake = tt.FakeS3(objs)
        for p in (mock.patch.object(lf, "boto3", types.SimpleNamespace(client=lambda *a, **k: fake)),
                  mock.patch.object(lf, "visibility_hidden_ids", lambda *a: set())):
            p.start()
            self.addCleanup(p.stop)

    def test_flag_in_companies_json_hides_for_everyone(self):
        self.s3()
        for admin in (False, True):
            self.assertEqual([d["id"] for d in lf.tr_filter_deals(ROWS, admin=admin)], [1])

    def test_daily_list_alone_is_enough(self):
        self.s3(companies=[], lst=[{"id": 20, "name": "BadCo"}])
        self.assertEqual([d["id"] for d in lf.tr_filter_deals(ROWS, admin=True)], [1])

    def test_nothing_flagged_changes_nothing(self):
        self.s3(companies=[COMPANIES[0]], lst=[])
        self.assertIs(lf.tr_filter_deals(ROWS), ROWS)

    def test_sitemap_omits_but_keeps_record(self):
        self.s3()
        served = {"deals": {"1": {"updated": "2026-01-01"}, "2": {"updated": "2026-01-01"}}}
        saved = []
        with mock.patch.object(lf, "_load_served_deals", lambda s: served), \
                mock.patch.object(lf, "_load_deals_from_s3", lambda: ROWS), \
                mock.patch.object(lf, "_save_served_deals", lambda s, d: saved.append(d)):
            xml = lf._build_sitemap_xml()
        self.assertIn("/deal/1<", xml)
        self.assertNotIn("/deal/2<", xml)
        self.assertNotIn("/deal/3<", xml)
        self.assertIn("2", served["deals"])


class Grid(unittest.TestCase):
    """Full pages through the handler, using the deal-gate fixtures."""
    def setUp(self):
        self.addCleanup(tt.reset)

    def run_as(self, qp, admin, restricted):
        import test_deal_gate as dg
        dg.reset(dg.lf, switch=False)          # that module has its own copy of the lambda
        dg.lf._RS_CACHE.update(ts=9e12, val=restricted)
        dg.lf._PUBLIC_DEAL_INDEX_CACHE.update(ts=0.0)
        self.addCleanup(lambda: dg.lf._RS_CACHE.update(ts=0.0, val=None))
        self.addCleanup(lambda: dg.lf._PUBLIC_DEAL_INDEX_CACHE.update(ts=0.0))
        self.names = sorted({r["company"] for r in dg.ROWS})
        return dg.run(dg.lf, qp=qp, cookies={"admin_key": dg.ADMIN} if admin else None)["body"]

    def test_company_gone_for_everyone(self):
        before = self.run_as({}, True, {})
        bad = self.names[0]
        self.assertIn(f'data-company="{bad}"', before)
        for admin in (False, True):
            body = self.run_as({}, admin, {424242: bad})
            self.assertNotIn(f'data-company="{bad}"', body)
            self.assertNotIn(f'id="{bad}"', body)
            self.assertNotIn('class="restricted-banner"', body)
            self.assertNotIn(bad, self.run_as({"view": "public-deal-index"}, admin, {424242: bad}))
        self.assertNotIn(bad, self.run_as({"view": "admin-deal-index"}, True, {424242: bad}))

    def test_old_company_link_says_restricted(self):
        self.run_as({}, False, {})
        bad = self.names[0]
        body = self.run_as({"company": bad.upper()}, False, {424242: bad})
        self.assertIn(f"{bad.upper()} is restricted.</strong>", body)
        self.assertNotIn('class="restricted-banner"', self.run_as({"company": self.names[-1]}, False, {424242: bad}))


if __name__ == "__main__":
    unittest.main()
