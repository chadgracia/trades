"""First-touch cookie (gg_ft): channel rules, cookie format, wrapper never changes the page.
Run: python3.12 -m unittest discover -s tests"""
import json
import unittest
from unittest import mock

import test_deal_gate as base

lf = base.lf


def ev(ref=None, qp=None, cookies=None, method="GET", path="/"):
    h = {"referer": ref} if ref else {}
    return {"rawPath": path, "headers": h, "cookies": cookies or [], "queryStringParameters": qp or {},
            "requestContext": {"http": {"method": method}}}


class Channel(unittest.TestCase):
    def test_channels(self):
        for ref, utm, want in [
            ("https://chatgpt.com/", "", "ai"), ("", "chatgpt.com", "ai"), ("https://claude.ai/chat/x", "", "ai"),
            ("https://gemini.google.com/", "", "ai"), ("https://www.perplexity.ai/", "", "ai"),
            ("https://www.google.com/", "", "search"), ("https://www.google.co.uk/", "", "search"),
            ("https://duckduckgo.com/", "", "search"), ("https://www.bing.com/", "", "search"),
            ("https://mail.google.com/mail", "", "email"), ("https://abc.lambda-url.us-east-1.on.aws/", "", "email"),
            ("https://www.linkedin.com/feed", "", "linkedin"), ("https://www.graciagroup.com/", "", "website"),
            ("https://pre-ipo.graciagroup.com/x", "", None), ("https://trades.graciagroup.com/", "", None),
            ("https://us-east-1x.auth.us-east-1.amazoncognito.com/login", "", None),
            ("https://notgoogle.com.evil.example/", "", "referral"), ("", "", "direct"), ("http://[bad", "", "direct"),
        ]:
            self.assertEqual(lf.ft_channel(ref, utm)[0], want, (ref, utm))


class Cookie(unittest.TestCase):
    def test_round_trip_and_first_wins(self):
        c = lf.ft_cookie(ev("https://chatgpt.com/", {"deal_id": "55606324"}))
        self.assertIn("Domain=.graciagroup.com", c)
        kv = c.split(";")[0]
        got = lf.ft_parse(kv.split("=", 1)[1])
        self.assertEqual((got["channel"], got["host"], got["page"]), ("ai", "chatgpt.com", "/deal/55606324"))
        self.assertIsNone(lf.ft_cookie(ev("https://www.google.com/", cookies=[kv])))

    def test_direct_is_upgraded_once(self):
        d = "gg_ft=direct~~/~20261227"
        self.assertIsNone(lf.ft_cookie(ev(cookies=[d])))
        self.assertTrue(lf.ft_cookie(ev("https://www.google.com/", cookies=[d])).startswith("gg_ft=search~google.com~"))

    def test_not_on_tools_posts_or_login_return(self):
        for e in (ev(qp={"code": "x"}), ev(qp={"view": "deal-gate"}), ev(method="POST")):
            self.assertIsNone(lf.ft_cookie(e))

    def test_junk(self):
        for bad in ("", "x", "ai~<b>~/~20261227", "ai~h~/a b~20261227", "ai~h~/~2026"):
            self.assertIsNone(lf.ft_parse(bad))
        c = lf.ft_cookie(ev("https://a.example/", path="/x\r\nSet-Cookie: y;"))
        self.assertNotIn("\n", c)
        self.assertEqual(c.split(";")[1].strip(), "Max-Age=15552000")

    def test_apply_leaves_page_alone(self):
        r = {"statusCode": 200, "headers": {"Content-Type": "text/html"}, "body": "B", "cookies": ["a=1"]}
        out = lf.ft_apply(ev(), r)
        self.assertEqual((out["body"], len(out["cookies"]), r["cookies"]), ("B", 2, ["a=1"]))
        for other in ({"statusCode": 302, "headers": {}}, {"statusCode": 200, "headers": {"Content-Type": "application/json"}}, None):
            self.assertIs(lf.ft_apply(ev(), other), other)


class Signup(unittest.TestCase):
    def test_ga_session_id(self):
        self.assertEqual(lf._ga_session_id("GS1.1.1766830000.3.1.1766830100.0.0.0"), "1766830000")
        self.assertEqual(lf._ga_session_id("GS2.1.s1766830000$o3$g1$t1766830100"), "1766830000")
        self.assertEqual(lf._ga_session_id("nope"), "")

    def test_saved_under_a_hash_without_the_address(self):
        put = {}
        client = mock.Mock()
        client.put_object.side_effect = lambda **k: put.update(k)
        with mock.patch.object(lf.boto3, "client", return_value=client):
            lf._save_signup_attribution(ev(cookies=["gg_ft=ai~chatgpt.com~/deal/1~20261227"]), "Ann@X.com")
        self.assertTrue(put["Key"].startswith("deal-gate/requests/attribution/"))
        self.assertNotIn("ann@", put["Key"] + put["Body"].decode())
        self.assertEqual(json.loads(put["Body"])["channel"], "ai")

    def test_save_never_raises(self):
        with mock.patch.object(lf.boto3, "client", side_effect=RuntimeError):
            lf._save_signup_attribution(ev(), "a@b.co")


if __name__ == "__main__":
    unittest.main()
