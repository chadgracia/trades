import json
import os
import re
import time
import threading
import base64
import hmac
import hashlib
import random
import html as html_mod
import urllib.request
import urllib.parse
import urllib.error
import boto3
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)

from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, ROUND_HALF_EVEN


# --- Additive Cognito identity capture (does not affect access) ---
COGNITO_TOKEN_URL = "https://us-east-1dsttcaqx7.auth.us-east-1.amazoncognito.com/oauth2/token"
COGNITO_CLIENT_ID = "71vrglkidm13jb73u7nje3d1t2"
COGNITO_REDIRECT_URI = "https://trades.graciagroup.com"
COGNITO_CLIENT_SECRET = os.environ.get("COGNITO_CLIENT_SECRET", "")
IDENTITY_SECRET = os.environ.get("IDENTITY_SECRET", "")
NUDGE_KEY = os.environ.get("NUDGE_KEY", "")
LOI_PAGE_KEY = os.environ.get("LOI_PAGE_KEY", "")
# Shared admin key. Server-side only: never render it into a page. Empty
# means admin is disabled (every check fails closed).
ADMIN_KEY = os.environ.get("ADMIN_KEY", "")
LOI_SEND_URL = "https://aep54fnrcp4bxiowlw3fvt26x40qhgpn.lambda-url.us-east-1.on.aws/"
SYNDICATE_DASH_URL = "https://ws4stw4iul75a7yx5dra2wmnq40kipav.lambda-url.us-east-1.on.aws"
SYNDICATE_TENANTS_URL = (f"{SYNDICATE_DASH_URL}/?key={urllib.parse.quote(ADMIN_KEY, safe='')}&tenants=list"
                         if ADMIN_KEY else "")
# Browser-facing seller dashboard (now served from the desk domain).
SELLER_DASH_URL = "https://desk.graciagroup.com/dashboard/?tab=overview"
_syndicate_tenant_cache = {"emails": None}
GA_MEASUREMENT_ID = "G-L9JN3TRR2S"
GA_MP_SECRET = os.environ.get("GA_MP_SECRET", "")
COGNITO_USER_POOL_ID = "us-east-1_dsttCAQX7"
# Read by chadgracia/pipeline-agent (_signup_attribution). Keep the prefix in step.
SIGNUP_ATTR_PREFIX = "deal-gate/requests/attribution/"


def _cognito_is_new_user(email):
    """True if the Cognito user was created in the last 30 minutes, False if
    older, None if unknown (any error). Never raises."""
    try:
        idp = boto3.client('cognito-idp', region_name='us-east-1')
        try:
            created = idp.admin_get_user(UserPoolId=COGNITO_USER_POOL_ID,
                                         Username=email)['UserCreateDate']
        except Exception as e:
            code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code')
            if code != 'UserNotFoundException' and type(e).__name__ != 'UserNotFoundException':
                raise
            users = idp.list_users(UserPoolId=COGNITO_USER_POOL_ID,
                                   Filter=f'email = "{email}"', Limit=1)['Users']
            created = users[0]['UserCreateDate']
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - created <= timedelta(minutes=30)
    except Exception as e:
        logger.warning(f"Cognito new-user check failed (non-fatal): {type(e).__name__}")
        return None


def _ga_session_id(raw):
    """Session id from the GA4 _ga_<stream> cookie (GS1.1.<id>.… or GS2.1.s<id>$o…), else ''."""
    m = re.match(r"GS\d\.\d\.s?(\d{9,11})(?:[.$]|$)", str(raw or ""))
    return m.group(1) if m else ""


def _save_signup_attribution(event, email):
    """Brand-new login: keep how they first found us (gg_ft cookie) for the CRM agent, which
    reads it when it creates the lead. Keyed by a hash of the address. Never raises."""
    try:
        ft = ft_parse(_get_cookie(event, FT_COOKIE)) or {"channel": "unknown", "host": "", "page": "", "first_seen": ""}
        key = SIGNUP_ATTR_PREFIX + hashlib.sha256(email.strip().lower().encode()).hexdigest() + ".json"
        boto3.client('s3').put_object(Bucket=DG_BUCKET, Key=key, ContentType="application/json",
                                      Body=json.dumps(dict(ft, at=datetime.now(timezone.utc).isoformat())).encode())
        logger.info(f"signup attribution saved: {ft['channel']}")
    except Exception as e:
        logger.warning(f"signup attribution not saved ({type(e).__name__})")


def _ga_send_event(event, name):
    """Fire one GA4 Measurement Protocol event. No PII. Never raises."""
    if not GA_MP_SECRET:
        return
    try:
        parts = (_get_cookie(event, '_ga') or '').split('.')
        if len(parts) >= 4 and parts[-2] and parts[-1]:
            client_id = parts[-2] + '.' + parts[-1]
        else:
            client_id = f"{random.randint(1, 2**31 - 1)}.{int(time.time())}"
        params = {"method": "Cognito", "engagement_time_msec": 1}
        # Tie the event to the visitor's own GA session, else GA4 files it under "(not set)".
        sess = _ga_session_id(_get_cookie(event, '_ga_' + GA_MEASUREMENT_ID[2:]))
        if sess:
            params["session_id"] = sess
        body = json.dumps({
            "client_id": client_id,
            "events": [{"name": name, "params": params}],
        }).encode()
        url = ("https://www.google-analytics.com/mp/collect?measurement_id="
               + GA_MEASUREMENT_ID + "&api_secret="
               + urllib.parse.quote(GA_MP_SECRET, safe=''))
        req = urllib.request.Request(url, data=body, method='POST',
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            resp.read()
    except Exception as e:
        logger.warning(f"GA4 MP send failed (non-fatal): {e}")


def _exchange_code_for_email(code):
    """Exchange a Cognito auth code for tokens and return the user's email,
    or None on any failure. Never raises."""
    if not (COGNITO_CLIENT_SECRET and code):
        return None
    try:
        data = urllib.parse.urlencode({
            "grant_type": "authorization_code",
            "client_id": COGNITO_CLIENT_ID,
            "code": code,
            "redirect_uri": COGNITO_REDIRECT_URI,
        }).encode()
        basic = base64.b64encode(
            f"{COGNITO_CLIENT_ID}:{COGNITO_CLIENT_SECRET}".encode()
        ).decode()
        req = urllib.request.Request(
            COGNITO_TOKEN_URL, data=data,
            headers={"Authorization": f"Basic {basic}",
                     "Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            tokens = json.loads(resp.read().decode())
        id_token = tokens.get("id_token")
        if not id_token:
            return None
        payload_b64 = id_token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64))
        return claims.get("email")
    except Exception as e:
        logger.warning(f"Cognito code exchange failed (non-fatal): {e}")
        return None


def _make_identity_cookie(email):
    sig = hmac.new(IDENTITY_SECRET.encode(), email.encode(), hashlib.sha256).hexdigest()
    val = base64.urlsafe_b64encode(f"{email}|{sig}".encode()).decode().rstrip("=")
    return f"gg_id={val}; Max-Age=31536000; Domain=.graciagroup.com; Path=/; Secure; SameSite=Lax"


def _is_admin_key(value):
    """True only when ADMIN_KEY is configured and value matches it."""
    return bool(ADMIN_KEY and value) and hmac.compare_digest(str(value), ADMIN_KEY)


def _get_cookie(event, name):
    """Read a cookie value from a payload-v2 request, else None."""
    for c in (event.get("cookies") or []):
        if c.startswith(name + "="):
            return c.split("=", 1)[1]
    hdr = (event.get("headers") or {}).get("cookie", "")
    for c in hdr.split(";"):
        c = c.strip()
        if c.startswith(name + "="):
            return c.split("=", 1)[1]
    return None


def _read_identity_email(event):
    """Verified email from the gg_id cookie, or None. Reverses _make_identity_cookie.
    Never raises."""
    if not IDENTITY_SECRET:
        return None
    raw = _get_cookie(event, "gg_id")
    if not raw:
        return None
    try:
        decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()
        email, sig = decoded.rsplit("|", 1)
        expected = hmac.new(IDENTITY_SECRET.encode(), email.encode(),
                            hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, sig):
            return None
        return email
    except Exception:
        return None


def _make_handoff_token(email):
    """Short-lived signed handoff the portfolio app verifies:
    base64url(f"{email}|{exp}|{sig}"), sig = HMAC-SHA256(IDENTITY_SECRET, f"{email}|{exp}")."""
    exp = int(time.time()) + 3600
    sig = hmac.new(IDENTITY_SECRET.encode(), f"{email}|{exp}".encode(),
                   hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{email}|{exp}|{sig}".encode()).decode().rstrip("=")


def _syndicate_eligible_emails():
    """Lowercased emails eligible for the Syndicate Dashboard (>=1 deal
    tagged Sell Order, any stage), fetched once per warm container from
    syndicate-dash's admin-gated ?tenants=list route. Short timeout,
    fail-soft: any error caches an empty set so the button just renders
    nothing rather than erroring or retrying every request."""
    if _syndicate_tenant_cache["emails"] is not None:
        return _syndicate_tenant_cache["emails"]
    emails = set()
    if not SYNDICATE_TENANTS_URL:
        logger.warning("ADMIN_KEY not set; skipping Syndicate tenants fetch")
        _syndicate_tenant_cache["emails"] = emails
        return emails
    try:
        req = urllib.request.Request(SYNDICATE_TENANTS_URL)
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
        emails = {(t.get("email") or "").strip().lower()
                  for t in (data.get("tenants") or []) if t.get("email")}
    except Exception as e:
        logger.warning(f"Syndicate tenants fetch failed (non-fatal): {e}")
    _syndicate_tenant_cache["emails"] = emails
    return emails


# people-slim.json reader: same code as CRMDealDetails _people_slim_status_index.
PEOPLE_SLIM_BUCKET = "full-pipeline-cache"
PEOPLE_SLIM_KEY = "syndicate-dash/people-slim.json"
PEOPLE_SLIM_TTL_SECONDS = 15 * 60
KYC_FIELD = "custom_label_3796440"            # CEF/ID: Yes 6600515, N/A 6600516
KYC_OK_IDS = {"6600515", "6600516"}
ACCREDITATION_FIELD = "custom_label_3763008"  # IQF Status: Yes 6496840, Unnecessary 6596073
ACCREDITATION_OK_IDS = {"6496840", "6596073"}
INVESTOR_LEVEL_FIELD = "custom_label_3923758"  # Investor Level (deal gate)
_people_slim_cache = {"etag": None, "checked_at": 0.0, "by_id": None, "by_email": None,
                      "dg_by_id": None, "last_modified": None}


def _person_emails(p):
    """Lowercased, trimmed emails on a person record: all three Pipeline slots
    (email, email2, home_email) plus every other top-level email* field
    (string, list of strings, or list of {"email": ...} dicts)."""
    out = set()
    for k, v in p.items():
        if not isinstance(k, str) or not (k.lower().startswith("email") or k.lower() == "home_email"):
            continue
        for item in (v if isinstance(v, list) else [v]):
            if isinstance(item, dict):
                item = item.get("email") or item.get("address") or item.get("value")
            if isinstance(item, str) and "@" in item:
                out.add(item.strip().lower())
    return out


def _cf_option_ids(value):
    """A custom-field value (single id, list, or {"id": ...} dicts) as a set of id strings."""
    if value is None:
        return set()
    out = set()
    for item in (value if isinstance(value, list) else [value]):
        if isinstance(item, dict):
            item = item.get("option_id") or item.get("id") or item.get("value")
        if item not in (None, ""):
            out.add(str(item).split(".")[0])
    return out


def _dg_person_slim(p, cf):
    """(investor level ids, first name, full name, company, emails, hard_blocked,
    partner_registered) for the deal gate."""
    first = (p.get("first_name") or "").strip() if isinstance(p.get("first_name"), str) else ""
    name = p.get("full_name") or p.get("name") or ""
    name = name.strip() if isinstance(name, str) else ""
    if not name:
        last = p.get("last_name") if isinstance(p.get("last_name"), str) else ""
        name = " ".join(x for x in (first, (last or "").strip()) if x)
    if not first and name:
        first = name.split()[0]
    co = p.get("company") if isinstance(p.get("company"), dict) else {}
    company = co.get("name") or p.get("company_name") or ""
    company = company.strip() if isinstance(company, str) else ""
    emails = tuple(sorted(_person_emails(p)))
    return (frozenset(_cf_option_ids(cf.get(INVESTOR_LEVEL_FIELD))), first, name, company,
            emails, dg_person_hard_blocked(emails, cf),
            DG_PD_REGISTERED in _cf_option_ids(cf.get(DG_PD_FIELD)))


def _people_slim_status_index():
    """{person id str: (kyc_ok, accreditation_ok)} from people-slim.json, or
    None on any S3/parse failure. The same pass also fills
    _people_slim_cache["dg_by_id"] (Investor Level, names, company, emails, hard
    block) for the deal gate. Never reads people.json."""
    now = time.time()
    cache = _people_slim_cache
    if cache["by_id"] is not None and now - cache["checked_at"] < PEOPLE_SLIM_TTL_SECONDS:
        return cache["by_id"]
    try:
        s3 = boto3.client('s3')
        head = s3.head_object(Bucket=PEOPLE_SLIM_BUCKET, Key=PEOPLE_SLIM_KEY)
        etag = head.get("ETag")
        if cache["by_id"] is not None and etag and etag == cache["etag"]:
            cache["checked_at"] = now
            return cache["by_id"]
        obj = s3.get_object(Bucket=PEOPLE_SLIM_BUCKET, Key=PEOPLE_SLIM_KEY)
        data = json.loads(obj["Body"].read())
        by_id = {}
        by_email = {}
        dg_by_id = {}
        intermediary_ids = set()
        vouch_by_domain = {}
        field_counts = {"transactor": 0, "extra_email": 0, "partner_registered": 0}
        for p in (data.get("people") or []) if isinstance(data, dict) else []:
            if not isinstance(p, dict) or p.get("id") is None:
                continue
            cf = p.get("custom_fields") or {}
            by_id[str(p["id"])] = (bool(_cf_option_ids(cf.get(KYC_FIELD)) & KYC_OK_IDS),
                                   bool(_cf_option_ids(cf.get(ACCREDITATION_FIELD)) & ACCREDITATION_OK_IDS))
            if not isinstance(cf, dict):
                cf = {}
            dg_by_id[str(p["id"])] = _dg_person_slim(p, cf)
            vl = _cf_option_ids(cf.get(INVESTOR_LEVEL_FIELD))
            vt = _cf_option_ids(cf.get(DG_TRANSACTOR_FIELD))
            if vt & CMP_INTERMEDIARY_IDS:
                intermediary_ids.add(str(p["id"]))
            if dg_auto_can_vouch(vl, vt):
                rec = dg_by_id[str(p["id"])]
                for dom in {e.rsplit("@", 1)[1] for e in rec[4] if "@" in e}:
                    vouch_by_domain.setdefault(dom, []).append((str(p["id"]), rec[2], frozenset(vl)))
            if cf.get(DG_TRANSACTOR_FIELD) not in (None, "", []):
                field_counts["transactor"] += 1
            if any(isinstance(p.get(k), str) and "@" in p.get(k) for k in ("email2", "home_email")):
                field_counts["extra_email"] += 1
            if DG_PD_REGISTERED in _cf_option_ids(cf.get(DG_PD_FIELD)):
                field_counts["partner_registered"] += 1
            for em in _person_emails(p):
                by_email.setdefault(em, set()).add(str(p["id"]))
        cache.update({"etag": etag or obj.get("ETag"), "checked_at": now, "by_id": by_id,
                      "by_email": by_email, "dg_by_id": dg_by_id, "dg_vouch_by_domain": vouch_by_domain,
                      "intermediary_ids": intermediary_ids,
                      "dg_field_counts": field_counts,
                      "last_modified": head.get("LastModified") or obj.get("LastModified")})
        return by_id
    except Exception as e:
        logger.warning(f"people-slim.json read failed (status item hidden): {type(e).__name__}: {e}")
        return None


# --- Deal gate (shared verbatim with chadgracia/trades and chadgracia/CRMDealDetails) ---
# Deal terms are shown only to recognised investors. The switch lives in
# s3://full-pipeline-cache/deal-gate.json; with it off nothing changes for
# non-admins. gg_view (personal view-only links) only ever unlocks terms: it is
# never treated as signed in, never minted into gg_id and never yields an SSO token.
DG_BUCKET = "full-pipeline-cache"
DG_SWITCH_KEY = "deal-gate.json"
DG_SWITCH_TTL = 60
DG_REQUESTS_PREFIX = "deal-gate/requests/"
DG_SITE = "https://trades.graciagroup.com"
DG_VIEW_COOKIE = "gg_view"
DG_LINK_TTL = 183 * 86400       # a ?v= link can be opened for six months
DG_COOKIE_TTL = 183 * 86400     # gg_view grants access for six months after the click
DG_COOKIE_MAX_AGE = DG_COOKIE_TTL
DG_TOKEN_SKEW = 300             # clock slack when capping a token's remaining life
DG_STATES = ("anon", "pending", "blocked", "cleared")
# Admin-only extra previews: the confirm button, and the thank-you shown after it.
DG_PREVIEW_EXTRA = {"confirm": "pending", "confirmed": "pending",
                    "details-yes": "pending", "details-unsure": "pending",
                    "details-intermediary": "pending", "broker": "blocked"}
# Broker override: Partner Desk Response "Partner – Registered" (set by Chad only; the
# Partner Desk reply form can never write it) clears a matched record and lifts the
# hard block. No other Partner Desk Response value changes anything here.
DG_PD_FIELD = "custom_label_4011837"
DG_PD_REGISTERED = "7218528"
DG_PD_URL = "https://trades.graciagroup.com/?view=partner-desk"
DG_BROKER = ("broker",)
DG_IL_LABELS = {"6950561": "Unknown", "7161646": "Hold: Screen for Substantive",
                "6950562": "Non-Accredited", "7162165": "Substantive",
                "7223459": "Self-Confirmed Accredited",
                "6950563": "Accredited Investor", "7209227": "Qualified Client",
                "6950564": "Qualified Purchaser"}
DG_IL_UNKNOWN = "6950561"
DG_IL_NON_ACCREDITED = "6950562"
DG_IL_HOLD = "7161646"
DG_IL_SUBSTANTIVE = "7162165"
DG_IL_SELF = "7223459"           # Self-Confirmed Accredited: pending until Chad approves
DG_IL_SELF_LABEL = "Self-Confirmed Accredited"
# The only levels that clear a viewer. Non-Accredited blocks; everything else
# (Hold, Self-Confirmed, Unknown, blank, any other value) is pending.
DG_IL_CLEARED = frozenset({"7162165", "6950563", "7209227", "6950564"})
# Levels that may use the self-confirm button (blank counts too).
DG_IL_CONFIRMABLE = frozenset({DG_IL_UNKNOWN, DG_IL_HOLD})
# Self-confirm: a pending viewer on a blank / Unknown / Hold record can confirm
# they are accredited. It never clears them: Chad approves from the daily brief.
DG_SC_ROUTE = "/?view=self-confirm"
DG_SC_COOKIE = "gg_sc"           # "just self-confirmed": shows the thank-you, never clears
DG_SC_THANKS = "thanks"
DG_SC_THANKS_TEXT = "Thank you. Your access is being reviewed and we'll be in touch."
# Access queue (trades writes, daily-brief reads/approves) and recent approvals.
DG_QUEUE_KEY = "deal-gate/queue.json"
DG_APPROVED_KEY = "deal-gate/approved.json"
DG_APPROVED_WINDOW = 3 * 3600    # an approval counts until the people-slim rebuild catches up
DG_APPROVED_TTL = 60
DG_QUEUE_TTL = 60
# "One more step" details form for signed-in pending viewers (no CRM record, or a
# blank / Unknown / Hold record). Submitting never clears the gate.
DG_AD_ROUTE = "/?view=access-details"
DG_AD_COOKIE = "gg_ad"           # "already submitted" marker (answer only), bridges the queue cache
DG_AD_COOKIE_TTL = 7 * 86400
DG_AD_MAX = 80
DG_AD_LINKEDIN_MAX = 200
_DG_LINKEDIN_RE = re.compile(r"^(?:https?://)?(?:www\.)?linkedin\.com(/[A-Za-z0-9\-._~%/]*)?/?$", re.I)
DG_AD_ANSWERS = ("yes", "unsure", "intermediary")
DG_AD_PLACEHOLDER_NAMES = frozenset({"", ".", "..", "...", "-", "--", "_", "?", "x", "n/a", "na", "none",
                                     "null", "unknown", "(unknown)", "unverified", "(unverified)", "tbd",
                                     "first", "last", "name", "first name", "last name"})
DG_COUNTRIES = (
    "United States", "Afghanistan", "Albania", "Algeria", "Andorra", "Angola", "Antigua and Barbuda",
    "Argentina", "Armenia", "Australia", "Austria", "Azerbaijan", "Bahamas", "Bahrain", "Bangladesh",
    "Barbados", "Belarus", "Belgium", "Belize", "Benin", "Bermuda", "Bhutan", "Bolivia",
    "Bosnia and Herzegovina", "Botswana", "Brazil", "British Virgin Islands", "Brunei", "Bulgaria",
    "Burkina Faso", "Burundi", "Cambodia", "Cameroon", "Canada", "Cape Verde", "Cayman Islands",
    "Central African Republic", "Chad", "Chile", "China", "Colombia", "Comoros", "Congo",
    "Costa Rica", "Croatia", "Cuba", "Curacao", "Cyprus", "Czech Republic", "Democratic Republic of the Congo",
    "Denmark", "Djibouti", "Dominica", "Dominican Republic", "Ecuador", "Egypt", "El Salvador",
    "Equatorial Guinea", "Eritrea", "Estonia", "Eswatini", "Ethiopia", "Fiji", "Finland", "France",
    "Gabon", "Gambia", "Georgia", "Germany", "Ghana", "Gibraltar", "Greece", "Grenada", "Guatemala",
    "Guernsey", "Guinea", "Guinea-Bissau", "Guyana", "Haiti", "Honduras", "Hong Kong", "Hungary",
    "Iceland", "India", "Indonesia", "Iran", "Iraq", "Ireland", "Isle of Man", "Israel", "Italy",
    "Ivory Coast", "Jamaica", "Japan", "Jersey", "Jordan", "Kazakhstan", "Kenya", "Kiribati", "Kosovo",
    "Kuwait", "Kyrgyzstan", "Laos", "Latvia", "Lebanon", "Lesotho", "Liberia", "Libya", "Liechtenstein",
    "Lithuania", "Luxembourg", "Macau", "Madagascar", "Malawi", "Malaysia", "Maldives", "Mali", "Malta",
    "Marshall Islands", "Mauritania", "Mauritius", "Mexico", "Micronesia", "Moldova", "Monaco",
    "Mongolia", "Montenegro", "Morocco", "Mozambique", "Myanmar", "Namibia", "Nauru", "Nepal",
    "Netherlands", "New Zealand", "Nicaragua", "Niger", "Nigeria", "North Korea", "North Macedonia",
    "Norway", "Oman", "Pakistan", "Palau", "Palestine", "Panama", "Papua New Guinea", "Paraguay", "Peru",
    "Philippines", "Poland", "Portugal", "Puerto Rico", "Qatar", "Romania", "Russia", "Rwanda",
    "Saint Kitts and Nevis", "Saint Lucia", "Saint Vincent and the Grenadines", "Samoa", "San Marino",
    "Sao Tome and Principe", "Saudi Arabia", "Senegal", "Serbia", "Seychelles", "Sierra Leone",
    "Singapore", "Slovakia", "Slovenia", "Solomon Islands", "Somalia", "South Africa", "South Korea",
    "South Sudan", "Spain", "Sri Lanka", "Sudan", "Suriname", "Sweden", "Switzerland", "Syria", "Taiwan",
    "Tajikistan", "Tanzania", "Thailand", "Timor-Leste", "Togo", "Tonga", "Trinidad and Tobago",
    "Tunisia", "Turkey", "Turkmenistan", "Turks and Caicos Islands", "Tuvalu", "Uganda", "Ukraine",
    "United Arab Emirates", "United Kingdom", "Uruguay", "Uzbekistan", "Vanuatu", "Vatican City",
    "Venezuela", "Vietnam", "Yemen", "Zambia", "Zimbabwe", "Other")
_DG_CTRL_RE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u2064\ufeff]")
DG_SC_COOKIE_TTL = 12 * 3600
DG_SC_FORM_TTL = 2 * 3600
DG_IQF_URL = "https://www.rainmakersecurities.com/investor-qualification-form-for-natural-persons"
DG_PH_PRICE = "$00.00"
DG_PH_SIZE = "$000K"
DG_PH_PCT = "0.0%"
DG_PH_TEXT = "Xxxxxx"
DG_PH_NUM = "0,000"
DG_COGNITO_HOST = "https://us-east-1dsttcaqx7.auth.us-east-1.amazoncognito.com"
DG_COGNITO_CLIENT = "71vrglkidm13jb73u7nje3d1t2"
# Query parameters that never travel into a link, a redirect target or a log line.
DG_STRIP_PARAMS = ("v", "gp", "sso", "admin_key", "key", "code", "gate_preview", "state", "token")
_DG_TOKEN_RE = re.compile(r"^([A-Za-z0-9_-]{1,64})\.(\d{1,12})\.([0-9a-f]{32})$")
_dg_switch_cache = {"enabled": None, "checked_at": 0.0}
_dg_approved_cache = {"ids": {}, "checked_at": 0.0}
_dg_queue_seen = set()           # emails this container already found queued/declined
_dg_queue_cache = {"data": None, "checked_at": 0.0}


def _dg_secret():
    """VIEW_LINK_SECRET from the Lambda environment ('' = personal links off)."""
    return os.environ.get("VIEW_LINK_SECRET", "") or ""


def dg_switch_enabled(s3=None, now=None):
    """Deal-gate switch. Cached DG_SWITCH_TTL seconds. A missing or unreadable
    object keeps the last value this container saw, else OFF. Never raises."""
    now = time.time() if now is None else now
    c = _dg_switch_cache
    if c["checked_at"] and now - c["checked_at"] < DG_SWITCH_TTL:
        return bool(c["enabled"])
    c["checked_at"] = now
    try:
        s3 = s3 or boto3.client('s3')
        obj = s3.get_object(Bucket=DG_BUCKET, Key=DG_SWITCH_KEY)
        data = json.loads(obj["Body"].read())
        val = data.get("enabled") if isinstance(data, dict) else None
        if not isinstance(val, bool):
            raise ValueError("no boolean 'enabled'")
        c["enabled"] = val
    except Exception as e:
        logger.info(f"deal-gate: switch unreadable ({type(e).__name__}); "
                    f"keeping {'ON' if c['enabled'] else 'OFF'}")
    return bool(c["enabled"])


def _dg_sig(prefix, pid, exp, secret):
    return hmac.new(secret.encode(), f"{prefix}|{pid}|{exp}".encode(),
                    hashlib.sha256).hexdigest()[:32]


def dg_make_token(pid, prefix="view1", ttl=DG_LINK_TTL, now=None):
    """'<pid>.<exp>.<sig>' or None when VIEW_LINK_SECRET is not set."""
    secret = _dg_secret()
    if not secret or not _DG_TOKEN_RE.match(f"{pid}.1.{'0' * 32}"):
        return None
    exp = int(time.time() if now is None else now) + int(ttl)
    return f"{pid}.{exp}.{_dg_sig(prefix, pid, exp, secret)}"


def dg_verify_token(token, prefix="view1", now=None):
    """pid for a well-formed, unexpired, correctly signed token, else None."""
    secret = _dg_secret()
    if not secret or not isinstance(token, str):
        return None
    m = _DG_TOKEN_RE.match(token)
    if not m:
        return None
    pid, exp, sig = m.group(1), m.group(2), m.group(3)
    now_i = int(time.time() if now is None else now)
    if int(exp) <= now_i:
        return None
    max_ttl = {"view1": DG_LINK_TTL, "viewc1": DG_COOKIE_TTL,
               "sc1": DG_SC_COOKIE_TTL, "scf1": DG_SC_FORM_TTL,
               "adf1": DG_SC_FORM_TTL, "ad1": DG_AD_COOKIE_TTL}.get(prefix)
    if max_ttl and int(exp) - now_i > max_ttl + DG_TOKEN_SKEW:
        return None    # claims a longer life than the policy (e.g. an old 12-month cookie)
    if not hmac.compare_digest(_dg_sig(prefix, pid, exp, secret), sig):
        return None
    return pid


def dg_view_cookie(pid, now=None):
    """Set-Cookie value for gg_view, or None when links are disabled."""
    tok = dg_make_token(pid, "viewc1", DG_COOKIE_TTL, now)
    if not tok:
        return None
    return (f"{DG_VIEW_COOKIE}={tok}; Max-Age={DG_COOKIE_MAX_AGE}; Path=/; "
            "Secure; HttpOnly; SameSite=Lax")


def dg_view_pid(event, now=None):
    """Person id from a valid gg_view cookie, else None. View-only."""
    return dg_verify_token(_get_cookie(event, DG_VIEW_COOKIE), "viewc1", now)


def _dg_query_pairs(event):
    raw = event.get("rawQueryString")
    if isinstance(raw, str):
        return urllib.parse.parse_qsl(raw, keep_blank_values=True)
    return list((event.get("queryStringParameters") or {}).items())


def dg_clean_path(path, fallback="/"):
    """A same-site relative path (with query) with link/secret parameters
    removed, else `fallback`."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        return fallback
    if "\\" in path or any(ord(ch) < 32 for ch in path) or len(path) > 2000:
        return fallback
    parts = urllib.parse.urlsplit(path)
    if parts.scheme or parts.netloc:
        return fallback
    pairs = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
             if k not in DG_STRIP_PARAMS]
    qs = urllib.parse.urlencode(pairs)
    return parts.path + (("?" + qs) if qs else "")


def _dg_public_path(event, fallback, public_path):
    """The public path for this request. Behind API Gateway's HTTP proxy the
    Lambda's own rawPath/path is not the URL the viewer used (deal pages see "/"
    with ?deal_id=), so callers that know the public path pass it."""
    path = public_path or (event.get("rawPath") or event.get("path")
                           or (event.get("requestContext") or {}).get("http", {}).get("path") or "")
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//") or "\\" in path:
        path = fallback.split("?", 1)[0]
    return path


def dg_current_path(event, fallback="/", public_path=None, drop=()):
    """This request's public path and query, without link/secret parameters
    (and without `drop`, e.g. a deal_id the proxy integration adds)."""
    path = _dg_public_path(event, fallback, public_path)
    pairs = [(k, v) for k, v in _dg_query_pairs(event) if k not in DG_STRIP_PARAMS and k not in drop]
    qs = urllib.parse.urlencode(pairs)
    return path + (("?" + qs) if qs else "")


def dg_link_redirect(event, fallback="/", now=None, public_path=None, drop=()):
    """For a valid, unexpired ?v= token: a 302 to the same public URL on DG_SITE
    without v or any other DG_STRIP_PARAMS (and without `drop`) that sets gg_view.
    Else None (render normally)."""
    qp = event.get("queryStringParameters") or {}
    v = qp.get("v")
    if not v:
        return None
    pid = dg_verify_token(v, "view1", now)
    if not pid:
        logger.info("deal-gate: ignored invalid or expired personal link")
        return None
    cookie = dg_view_cookie(pid, now)
    if not cookie:
        return None
    resp = {"statusCode": 302,
            "headers": {"Location": DG_SITE + dg_current_path(event, fallback, public_path, drop),
                        "Cache-Control": "private, no-store"},
            "body": ""}
    logger.info("deal-gate: personal link accepted; gg_view set")
    return dg_add_cookies(resp, event, [cookie])


def dg_add_cookies(response, event, cookies):
    """Add Set-Cookie values to a response without dropping any already there.
    Payload v2 (Function URL / HTTP API) uses the `cookies` list; payload v1
    (REST API) needs multiValueHeaders, because a plain header holds only one."""
    cookies = [c for c in (cookies or []) if c]
    if not cookies:
        return response
    out = dict(response)
    if event.get("version") == "2.0" or "rawPath" in event or "cookies" in event:
        out["cookies"] = list(out.get("cookies") or []) + cookies
        return out
    headers = dict(out.get("headers") or {})
    mv = {k: list(v) for k, v in (out.get("multiValueHeaders") or {}).items()}
    existing = mv.pop("Set-Cookie", [])
    if "Set-Cookie" in headers:
        existing = [headers.pop("Set-Cookie")] + existing
    mv["Set-Cookie"] = existing + cookies
    out["headers"] = headers
    out["multiValueHeaders"] = mv
    return out


def dg_people():
    """(by_email, dg_by_id, last_modified) from people-slim.json, or None."""
    if _people_slim_status_index() is None:
        return None
    c = _people_slim_cache
    if c.get("dg_by_id") is None or c.get("by_email") is None:
        return None
    return c["by_email"], c["dg_by_id"], c.get("last_modified")


def dg_level_state(level_ids):
    """blocked: Non-Accredited. cleared: only Substantive, Accredited Investor,
    Qualified Client or Qualified Purchaser (and not Hold). Everything else,
    blank included, is pending."""
    ids = {str(i) for i in (level_ids or ())}
    if DG_IL_NON_ACCREDITED in ids:
        return "blocked"
    if DG_IL_HOLD in ids:
        return "pending"
    if ids & DG_IL_CLEARED:
        return "cleared"
    return "pending"


def dg_level_confirmable(level_ids):
    """Blank, Unknown or Hold: may use the self-confirm button."""
    ids = {str(i) for i in (level_ids or ())}
    return ids <= DG_IL_CONFIRMABLE


def dg_approved(s3=None, now=None):
    """{person_id: approved epoch} from deal-gate/approved.json for approvals in
    the last DG_APPROVED_WINDOW seconds. Cached DG_APPROVED_TTL seconds; missing
    or unreadable = {} (one log line). Never raises."""
    now = time.time() if now is None else now
    c = _dg_approved_cache
    if c["checked_at"] and now - c["checked_at"] < DG_APPROVED_TTL:
        return c["ids"]
    c["checked_at"] = now
    ids = {}
    try:
        s3 = s3 or boto3.client('s3')
        data = json.loads(s3.get_object(Bucket=DG_BUCKET, Key=DG_APPROVED_KEY)["Body"].read())
        for pid, at in (data.items() if isinstance(data, dict) else ()):
            try:
                ts = datetime.fromisoformat(str(at).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                ep = ts.timestamp()
            except (TypeError, ValueError):
                continue
            if 0 <= now - ep <= DG_APPROVED_WINDOW:
                ids[str(pid)] = ep
    except Exception as e:
        if "NoSuchKey" not in type(e).__name__ and "NoSuchKey" not in str(e):
            logger.info(f"deal-gate: approvals unreadable ({type(e).__name__})")
    c["ids"] = ids
    return ids


def dg_level_label(level_ids):
    ids = sorted(str(i) for i in (level_ids or ()))
    if not ids:
        return "Blank"
    return " / ".join(DG_IL_LABELS.get(i, f"Other ({i})") for i in ids)


# Hard block: Rainmaker staff and brokers never see deal terms, whatever their
# Investor Level. It beats cleared, personal links and self-confirmation.
DG_HARD_DOMAINS = ("rainmakersecurities.com", "rainmakerapac.com")   # and subdomains
# Same list as chadgracia/daily-brief MAILER_BLOCK_EMAILS.
DG_HARD_EMAILS = frozenset({
    "cvq@sternventures.com", "christian@belucaventures.com", "ch@acceleratesportsbusiness.com",
    "daniel@kellscapital.com", "gselz@outsetpartners.com", "gcapello@premieralts.com",
    "isubel@marulacap.com", "jack@hamiagroup.com", "js@acceleratesportsbusiness.com",
    "kgilboy@outsetpartners.com", "lh@lab-137.com", "mcaccavo@bomboraadvisory.com",
    "marko@catalytic-life.com", "beards@internetsec.com", "michael@ballardcap.com",
    "pstriebel@outsetpartners.com", "sean@alphalavin.com", "staylor@spry.vc",
    "tbarnes@axisgroupventures.com", "tom@impacts.capital", "wplatt@marulacap.com",
    "yoram@pacificoakscapital.com",
})
DG_TRANSACTOR_FIELD = "custom_label_3759163"   # Person: Transactor Type
# Co-Broker, Foreign Finder, Intermediary - Other
DG_HARD_TRANSACTOR_IDS = frozenset({"6577160", "6888332", "6888333"})


def dg_email_hard_blocked(email):
    """True for a Rainmaker address (or subdomain) or a listed broker address."""
    if not isinstance(email, str):
        return False
    e = email.strip().lower()
    if e.count("@") != 1:
        return False
    if e in DG_HARD_EMAILS:
        return True
    domain = e.split("@", 1)[1]
    return bool(domain) and any(domain == d or domain.endswith("." + d) for d in DG_HARD_DOMAINS)


def dg_person_hard_blocked(emails, cf):
    """Hard block for one person record: Rainmaker/listed email or broker Transactor Type."""
    if any(dg_email_hard_blocked(e) for e in (emails or ())):
        return True
    cf = cf if isinstance(cf, dict) else {}
    return bool(_cf_option_ids(cf.get(DG_TRANSACTOR_FIELD)) & DG_HARD_TRANSACTOR_IDS)


def dg_record_state(rec):
    """Raw state of one dg_by_id record: 'partner' for Partner – Registered (beats
    everything), 'hard' when hard-blocked, else its level state; 'pending' for no record."""
    if not rec:
        return "pending"
    if len(rec) > 6 and rec[6]:
        return "partner"
    if len(rec) > 5 and rec[5]:
        return "hard"
    return dg_level_state(rec[0])


def dg_combine(states):
    """Several matched people: cleared if any is Partner – Registered, else blocked if
    any is hard-blocked, else cleared if any, else blocked if any, else pending."""
    states = list(states)
    if "partner" in states:
        return "cleared"
    if "hard" in states:
        return "blocked"
    if "cleared" in states:
        return "cleared"
    if "blocked" in states:
        return "blocked"
    return "pending"


def _dg_email_raw(email, people):
    """{pid: raw state} for an address; a hard-blocked address adds {None: 'hard'}
    unless a matched record is Partner – Registered."""
    by_email, dg_by_id, _ = people
    pids = by_email.get((email or "").strip().lower()) or ()
    out = {pid: dg_record_state(dg_by_id.get(pid)) for pid in pids}
    if dg_email_hard_blocked(email) and "partner" not in out.values():
        out[None] = "hard"
    return out


def dg_state_for_email(email, people):
    states = _dg_email_raw(email, people)
    if not states:
        return "pending", None
    st = dg_combine(states.values())
    want = (("hard", "blocked") if st == "blocked" else ("cleared", "partner") if st == "cleared" else (st,))
    pick = sorted(p for p, s in states.items() if p is not None and s in want)
    return st, (pick[0] if pick else None)


def dg_sc_pid(event, now=None):
    """Person id from a valid gg_sc cookie (set right after a self-confirmation), else None."""
    return dg_verify_token(_get_cookie(event, DG_SC_COOKIE), "sc1", now)


def dg_viewer_detail(event, view_pid=None):
    """(state, confirm_pids, thanked). state is 'anon' | 'pending' | 'blocked' |
    'cleared' for a non-admin request. Only when the state is 'pending':
    confirm_pids are the matched blank / Unknown / Hold people who may
    self-confirm, and thanked is True when a matched person is Self-Confirmed (or
    just confirmed: gg_sc), in which case there is no button. people-slim.json is
    read only when the request carries an identity.
    A valid personal link (view_pid) clears unless that record is hard-blocked or
    Non-Accredited. A person in approved.json (last 3 h) is cleared unless hard-blocked."""
    email = _read_identity_email(event)
    view_pid = view_pid or dg_view_pid(event)
    if not email and not view_pid:
        return "anon", (), False
    people = dg_people()
    if email and dg_email_hard_blocked(email) and people is None:
        return "blocked", (), False
    if people is None:
        logger.warning("deal-gate: people index unreadable; identified viewer treated as cleared")
        return "cleared", (), False
    dg_by_id = people[1]
    raw, unmatched = {}, False
    if email:
        r = _dg_email_raw(email, people)
        raw.update(r)
        unmatched = not r
    if view_pid:
        vs = dg_record_state(dg_by_id.get(str(view_pid)))
        raw[str(view_pid)] = vs if vs in ("hard", "blocked") else "cleared"
    approved = dg_approved() if raw else {}
    for pid in list(raw):
        if pid is not None and pid in approved and raw[pid] != "hard":
            raw[pid] = "cleared"
    state = dg_combine(list(raw.values()) + (["pending"] if unmatched else []))
    confirm, thanked = (), False
    if state == "pending":
        sc = dg_sc_pid(event)
        pend = [p for p, s in raw.items() if s == "pending" and p and dg_by_id.get(p)]
        thanked = any(p == sc or DG_IL_SELF in {str(i) for i in (dg_by_id[p][0] or ())} for p in pend)
        if not thanked:
            confirm = tuple(sorted(p for p in pend if dg_level_confirmable(dg_by_id[p][0])))
    return state, confirm, thanked


def dg_viewer_is_hard(event, view_pid=None):
    """True when a blocked viewer is blocked by the hard block (Rainmaker / broker),
    not by Non-Accredited: they get the Partner Desk box."""
    email = _read_identity_email(event)
    view_pid = view_pid or dg_view_pid(event)
    people = dg_people()
    if people is None:
        return bool(email) and dg_email_hard_blocked(email)
    raw = _dg_email_raw(email, people) if email else {}
    if view_pid:
        raw[str(view_pid)] = dg_record_state(people[1].get(str(view_pid)))
    return "hard" in raw.values() and "partner" not in raw.values()


def dg_viewer_state(event, view_pid=None):
    """'anon' | 'pending' | 'blocked' | 'cleared' for a non-admin request."""
    return dg_viewer_detail(event, view_pid)[0]


def dg_email_tag(email):
    """Short one-way tag for an address (binds form tokens and cookies to it)."""
    return hashlib.sha256((email or "").strip().lower().encode()).hexdigest()[:32]


def dg_clean_field(value, cap=DG_AD_MAX):
    """A submitted text field: control / invisible characters removed, whitespace
    collapsed, trimmed, capped at `cap` characters."""
    if not isinstance(value, str):
        return ""
    v = " ".join(_DG_CTRL_RE.sub("", re.sub("[\t\n\r\v\f]", " ", value)).split())
    return v[:cap].strip()


def dg_normalize_linkedin(value):
    """A linkedin.com address (with or without https:// and www.) as
    https://www.linkedin.com/<path>, capped at DG_AD_LINKEDIN_MAX; anything else ''.
    Query strings and fragments are dropped."""
    v = dg_clean_field(value, 400)
    v = re.split(r"[?#]", v, 1)[0].strip()
    m = _DG_LINKEDIN_RE.match(v)
    if not m:
        return ""
    path = (m.group(1) or "/").lstrip("/")
    return ("https://www.linkedin.com/" + path)[:DG_AD_LINKEDIN_MAX]


def dg_name_is_placeholder(name):
    """True for a blank or placeholder name (".", "Unknown", "(unverified)", ...)."""
    return dg_clean_field(name if isinstance(name, str) else "").lower() in DG_AD_PLACEHOLDER_NAMES


def dg_ad_cookie(email, answer, now=None):
    """Set-Cookie value for gg_ad (which answer this address gave), or None."""
    tok = dg_make_token({"yes": "y", "intermediary": "i"}.get(answer, "u") + dg_email_tag(email),
                        "ad1", DG_AD_COOKIE_TTL, now)
    if not tok:
        return None
    return (f"{DG_AD_COOKIE}={tok}; Max-Age={DG_AD_COOKIE_TTL}; Path=/; "
            "Secure; HttpOnly; SameSite=Lax")


def dg_details_done(event, email):
    """(answer, first name) when this signed-in address has already sent the
    details form (queue item, else the gg_ad cookie with no name), else None."""
    for item in (dg_queue_item(email), dg_queue_item(email, section="intermediaries")):
        if item and item.get("details_at") and item.get("accredited") in DG_AD_ANSWERS:
            return item["accredited"], str(item.get("first_name") or "")
    v = dg_verify_token(_get_cookie(event, DG_AD_COOKIE), "ad1")
    if v and len(v) == 33 and v[1:] == dg_email_tag(email) and v[0] in "yui":
        return {"y": "yes", "i": "intermediary", "u": "unsure"}[v[0]], ""
    return None


def dg_self_confirm_token(event, view_pid=None, now=None):
    """What a pending viewer sees in the gate box:
    ('done', answer, first) after sending the details form; DG_SC_THANKS when a
    matched record is Self-Confirmed (or gg_sc); ('details', form token) for a
    signed-in viewer with no CRM record or a blank / Unknown / Hold record;
    else None (the neutral box)."""
    state, confirm, thanked = dg_viewer_detail(event, view_pid)
    if state == "blocked":
        return DG_BROKER if dg_viewer_is_hard(event, view_pid) else None
    if state != "pending":
        return None
    email = _read_identity_email(event)
    if email:
        done = dg_details_done(event, email)
        if done:
            return ("done",) + done
    if thanked:
        return DG_SC_THANKS
    if not email or not _dg_secret():
        return None
    people = dg_people()
    unmatched = people is not None and not people[0].get(email.strip().lower())
    if not confirm and not unmatched:
        return None
    tok = dg_make_token(dg_email_tag(email), "adf1", DG_SC_FORM_TTL, now)
    return ("details", tok) if tok else None


def dg_box_token(event, preview, qp, view_pid=None):
    """What the gate box shows below a pending state: an admin preview of the
    details form ('confirm'), the Self-Confirmed thank-you ('confirmed') or the
    form thank-yous ('details-yes' / 'details-unsure'), else dg_self_confirm_token."""
    if preview:
        return {"confirm": ("details", ""), "confirmed": DG_SC_THANKS,
                "details-yes": ("done", "yes", ""),
                "details-unsure": ("done", "unsure", ""),
                "details-intermediary": ("done", "intermediary", ""),
                "broker": DG_BROKER}.get((qp or {}).get("gate_preview"))
    return dg_self_confirm_token(event, view_pid)


def dg_sc_cookie(pid, now=None):
    """Set-Cookie value for gg_sc, or None when links are disabled."""
    tok = dg_make_token(pid, "sc1", DG_SC_COOKIE_TTL, now)
    if not tok:
        return None
    return (f"{DG_SC_COOKIE}={tok}; Max-Age={DG_SC_COOKIE_TTL}; Path=/; "
            "Secure; HttpOnly; SameSite=Lax")


def dg_mark_level(pids, option_id):
    """After a successful self-confirm: set these people's Investor Level in this
    warm container's people-slim cache (Self-Confirmed stays pending)."""
    dg_by_id = _people_slim_cache.get("dg_by_id")
    if not isinstance(dg_by_id, dict):
        return
    for pid in pids or ():
        rec = dg_by_id.get(str(pid))
        if rec:
            dg_by_id[str(pid)] = (frozenset({str(option_id)}),) + tuple(rec[1:])


def dg_decide(event, qp, is_admin, view_pid=None):
    """(gated, state, preview). Admin preview (&gate_preview=...) works whatever
    the switch; otherwise the gate applies only when the switch is ON and the
    viewer is not cleared. With the switch OFF a non-admin request does no
    people lookup at all."""
    prev = (qp or {}).get("gate_preview")
    if is_admin and prev in DG_PREVIEW_EXTRA:
        return True, DG_PREVIEW_EXTRA[prev], True
    if is_admin and prev in DG_STATES:
        return prev != "cleared", prev, True
    if is_admin:
        return False, "cleared", False
    if not dg_switch_enabled():
        return False, None, False
    state = dg_viewer_state(event, view_pid)
    return state != "cleared", state, False


def dg_ph(text):
    """A fixed placeholder, blurred by CSS. Never the real value."""
    return f'<span class="gated">{text}</span>'


def dg_signup_url(dest_url):
    """Cognito sign-up URL that round-trips to dest_url via `state` (same as the Bid modal)."""
    state = base64.urlsafe_b64encode(dest_url.encode()).decode().rstrip("=")
    return (f"{DG_COGNITO_HOST}/signup?client_id={DG_COGNITO_CLIENT}&response_type=code"
            "&scope=openid+email&redirect_uri=https://trades.graciagroup.com"
            f"&state={urllib.parse.quote(state, safe='')}")


DG_CSS = """<style>
.gated{filter:blur(5px);-webkit-filter:blur(5px);user-select:none;color:var(--text-secondary,#666)}
.gate-box{margin:16px 0;padding:18px 22px;border:1px solid var(--border-strong,#d8d4ca);
  border-left:4px solid var(--accent,#3a5a75);border-radius:6px;background:#faf8f3;font-size:14px}
.gate-box h2{margin:0 0 8px;font-size:18px}
.gate-box p{margin:6px 0}
.gate-form{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
.gate-form input[type=email]{flex:1 1 220px;padding:8px 10px;font-size:14px;border:1px solid #ccc;border-radius:5px}
.gate-form button{padding:8px 16px;font-size:14px;font-weight:600;border:none;border-radius:5px;
  background:var(--accent,#3a5a75);color:#fff;cursor:pointer}
.gate-hp{position:absolute!important;left:-9999px!important;width:1px;height:1px;overflow:hidden}
.gate-details{display:grid;grid-template-columns:1fr 1fr;gap:8px 12px;margin:10px 0;max-width:520px}
.gate-details label{display:flex;flex-direction:column;font-size:13px;gap:3px}
.gate-details input[type=text],.gate-details select{padding:7px 9px;font-size:14px;border:1px solid #ccc;border-radius:5px}
.gate-details .gate-wide{grid-column:1/-1}
.gate-details fieldset{grid-column:1/-1;border:none;margin:0;padding:0;font-size:14px}
.gate-details fieldset label{flex-direction:row;align-items:center;gap:6px;font-size:14px}
.gate-details button{grid-column:1/-1;justify-self:start;padding:8px 16px;font-size:14px;font-weight:600;
  border:none;border-radius:5px;background:var(--accent,#3a5a75);color:#fff;cursor:pointer}
@media (max-width:520px){.gate-details{grid-template-columns:1fr}}
.gate-btn{display:inline-block;padding:8px 16px;font-size:14px;font-weight:600;border:none;border-radius:5px;
  background:var(--accent,#3a5a75);color:#fff!important;text-decoration:none;cursor:pointer}
</style>"""

DG_JS = """<script>
function ggGateSubmit(f){
  try{
    var b=new URLSearchParams();
    b.append('email',f.elements['email'].value||'');
    b.append('website',f.elements['website'].value||'');
    b.append('path',window.location.pathname+window.location.search);
    fetch('/?view=view-link-request',{method:'POST',credentials:'same-origin',
      headers:{'Content-Type':'application/x-www-form-urlencoded'},body:b.toString()}).catch(function(){});
  }catch(e){}
  f.style.display='none';
  var box=f.parentNode;
  Array.prototype.forEach.call(box.querySelectorAll('.gate-l1,.gate-new'),function(x){x.hidden=true;});
  var d=box.querySelector('.gate-done'); if(d){d.hidden=false;}
  return false;
}
</script>"""


def dg_gate_box(state, dest_url, confirm_token=None):
    """The gate box. Copy is fixed; never mentions tracking, the CRM or levels.
    confirm_token (pending viewers only): a token shows the self-confirm button
    ('preview' renders it for an admin preview without a token); DG_SC_THANKS shows
    the thank-you for a viewer who has self-confirmed."""
    esc = html_mod.escape
    if state == "pending" and isinstance(confirm_token, tuple) and confirm_token[:1] == ("done",):
        answer, first = confirm_token[1], confirm_token[2]
        hi = f"Thanks, {esc(first)}." if first else "Thanks."
        iqf = esc(DG_IQF_URL, quote=True)
        if answer == "intermediary":
            return (DG_CSS + '<div class="gate-box">'
                    f"<p>{hi} Brokers, advisers and finders see deal terms through our Partner Desk.</p>"
                    f'<p><a class="gate-btn" href="{esc(DG_PD_URL, quote=True)}">Open the Partner Desk</a></p></div>')
        if answer == "yes":
            return (DG_CSS + '<div class="gate-box">'
                    f"<p>{hi} We'll review your details and email you within one business day.</p>"
                    f'<p><a href="{iqf}" target="_blank" rel="noopener">Completing the Investor '
                    'Qualification Form speeds this up</a></p></div>')
        return (DG_CSS + '<div class="gate-box">'
                f"<p>{hi} Please complete the Investor Qualification Form so we can review your access. "
                "We'll email you once it's reviewed.</p>"
                f'<p><a class="gate-btn" href="{iqf}" target="_blank" rel="noopener">Complete the '
                'Investor Qualification Form</a></p></div>')
    if state == "pending" and isinstance(confirm_token, tuple) and confirm_token[:1] == ("details",):
        rel = dest_url[len(DG_SITE):] if dest_url.startswith(DG_SITE) else "/"
        rel = dg_clean_path(rel or "/", "/")
        opts = "".join(f'<option value="{esc(c, quote=True)}">{esc(c)}</option>' for c in DG_COUNTRIES)
        return (DG_CSS + '<div class="gate-box">'
                '<h2>Request access to deal terms</h2>'
                "<p>Securities rules limit deal pricing to accredited investors. "
                "Tell us who you are and we'll confirm your access within one business day.</p>"
                f'<form class="gate-details" method="post" action="{esc(DG_SITE + DG_AD_ROUTE, quote=True)}">'
                f'<input type="hidden" name="t" value="{esc(confirm_token[1] or "", quote=True)}">'
                f'<input type="hidden" name="path" value="{esc(rel, quote=True)}">'
                '<input type="text" name="website" class="gate-hp" tabindex="-1" autocomplete="off" aria-hidden="true">'
                f'<label>First name<input type="text" name="first_name" required maxlength="{DG_AD_MAX}" autocomplete="given-name"></label>'
                f'<label>Last name<input type="text" name="last_name" required maxlength="{DG_AD_MAX}" autocomplete="family-name"></label>'
                f'<label>Country<select name="country" required><option value="">Select</option>{opts}</select></label>'
                f'<label>Employer (optional)<input type="text" name="employer" maxlength="{DG_AD_MAX}" autocomplete="organization"></label>'
                f'<label class="gate-wide">LinkedIn profile (optional)<input type="text" name="linkedin" '
                f'maxlength="{DG_AD_LINKEDIN_MAX}" placeholder="linkedin.com/in/yourname" autocomplete="url"></label>'
                '<fieldset><label><input type="radio" name="accredited" value="yes" required> I am an accredited investor</label>'
                "<label><input type=\"radio\" name=\"accredited\" value=\"unsure\"> I'm not sure</label>"
                "<label><input type=\"radio\" name=\"accredited\" value=\"intermediary\"> "
                "I represent clients (broker, adviser or finder)</label></fieldset>"
                '<button type="submit">Submit</button>'
                '</form></div>')
    if state == "pending" and confirm_token == DG_SC_THANKS:
        return DG_CSS + f'<div class="gate-box"><p>{html_mod.escape(DG_SC_THANKS_TEXT)}</p></div>'
    if state == "pending" and confirm_token:
        rel = dest_url[len(DG_SITE):] if dest_url.startswith(DG_SITE) else "/"
        rel = dg_clean_path(rel or "/", "/")
        tok = "" if confirm_token == "preview" else confirm_token
        return (DG_CSS + '<div class="gate-box">'
                '<p>Deal terms are shown to accredited investors.</p>'
                f'<form class="gate-form" method="post" action="{esc(DG_SITE + DG_SC_ROUTE, quote=True)}">'
                f'<input type="hidden" name="t" value="{esc(tok, quote=True)}">'
                f'<input type="hidden" name="path" value="{esc(rel, quote=True)}">'
                '<input type="text" name="website" class="gate-hp" tabindex="-1" autocomplete="off" aria-hidden="true">'
                '<button type="submit">I confirm I am an accredited investor</button>'
                '</form>'
                f'<p>Not sure? <a href="{esc(DG_IQF_URL, quote=True)}">Complete the investor qualification form</a></p>'
                '</div>')
    if state == "blocked" and confirm_token == DG_BROKER:
        return (DG_CSS + '<div class="gate-box"><h2>Brokers and advisers</h2>'
                '<p>Brokers, advisers and finders see deal terms through our Partner Desk.</p>'
                f'<p><a class="gate-btn" href="{html_mod.escape(DG_PD_URL, quote=True)}">Open the Partner Desk</a></p>'
                '</div>')
    if state in ("pending", "blocked"):
        return (DG_CSS + '<div class="gate-box"><p>Thanks for registering. Your access is being '
                "reviewed and we'll be in touch.</p></div>")
    signup = html_mod.escape(dg_signup_url(dest_url), quote=True)
    return (DG_CSS + DG_JS
            + '<div class="gate-box">'
            '<h2>Deal terms are shown to investors we work with</h2>'
            '<p class="gate-l1">Already a client? Enter your email for a one-click link.</p>'
            '<form class="gate-form" method="post" onsubmit="return ggGateSubmit(this)">'
            '<input type="email" name="email" required placeholder="Email" aria-label="Email">'
            '<input type="text" name="website" class="gate-hp" tabindex="-1" autocomplete="off" aria-hidden="true">'
            '<button type="submit">Send link</button>'
            '</form>'
            '<div class="gate-done" hidden><p>If that address is on file, a link is on its way. Not a client yet?</p>'
            f'<p><a class="gate-btn" href="{signup}">Request access</a></p></div>'
            "<div class=\"gate-new\"><p>New here? Create a login and we'll review your access.</p>"
            f'<p><a class="gate-btn" href="{signup}">Request access</a></p></div>'
            '</div>')


DG_ADMIN_BOX = """<div class="gg-copylink" style="margin:12px 0;padding:10px 14px;border:1px dashed #b0a98f;border-radius:6px;background:#fffdf5;font-size:13px;max-width:560px">
<strong>Copy link for&hellip;</strong>
<input type="text" id="ggCopyQ" placeholder="Name, company or email" style="width:100%;box-sizing:border-box;margin-top:6px;padding:6px 8px;font-size:13px">
<div id="ggCopyRes" style="margin-top:6px"></div>
</div>
<script>
(function(){
  var q=document.getElementById('ggCopyQ'), res=document.getElementById('ggCopyRes'), t=null;
  if(!q||!res) return;
  var STRIP=['v','gp','sso','admin_key','key','code','gate_preview','state','token'];
  function dest(){
    var u=new URL(window.location.href);
    STRIP.forEach(function(k){u.searchParams.delete(k);});
    return u.pathname+u.search;
  }
  function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c];});}
  function copy(text){
    if(navigator.clipboard&&window.isSecureContext){return navigator.clipboard.writeText(text);}
    return new Promise(function(ok,no){var ta=document.createElement('textarea');ta.value=text;
      ta.style.position='fixed';ta.style.top='-1000px';document.body.appendChild(ta);ta.select();
      var r=false;try{r=document.execCommand('copy');}catch(e){}document.body.removeChild(ta);r?ok():no();});
  }
  function pick(pid,row){
    fetch('/?view=view-link&pid='+encodeURIComponent(pid)+'&dest='+encodeURIComponent(dest()),{credentials:'same-origin'})
      .then(function(r){return r.json();})
      .then(function(j){
        if(!j||!j.link){row.querySelector('.ggc-msg').textContent=(j&&j.error)||'No link';return;}
        copy(j.link).then(function(){row.querySelector('.ggc-msg').textContent='Copied';},
                          function(){row.querySelector('.ggc-msg').textContent='Copy failed';});
      }).catch(function(){row.querySelector('.ggc-msg').textContent='Failed';});
  }
  function search(){
    var s=q.value.trim(); if(s.length<2){res.innerHTML='';return;}
    fetch('/?view=view-link&q='+encodeURIComponent(s),{credentials:'same-origin'})
      .then(function(r){return r.json();})
      .then(function(j){
        if(!j||!j.matches){res.textContent=(j&&j.error)||'Not available';return;}
        if(!j.matches.length){res.textContent='No matches';return;}
        res.innerHTML=j.matches.map(function(m){
          if(m.hard){return '<div style="padding:4px 0;border-bottom:1px solid #eee;color:#777">'+
            esc(m.name)+' &middot; '+esc(m.company)+' &middot; '+esc(m.email)+
            ' &middot; <span style="color:#b91c1c">Blocked: Rainmaker/broker</span></div>';}
          var warn=m.state==='blocked'?' <span style="color:#b45309">(blocked: this link will not unlock terms)</span>':'';
          return '<div class="ggc-row" data-pid="'+esc(m.pid)+'" style="padding:4px 0;cursor:pointer;border-bottom:1px solid #eee">'+
            esc(m.name)+' &middot; '+esc(m.company)+' &middot; '+esc(m.email)+' &middot; '+esc(m.state)+warn+
            ' <span class="ggc-msg" style="color:#16a34a"></span></div>';
        }).join('');
        Array.prototype.forEach.call(res.querySelectorAll('.ggc-row'),function(row){
          row.addEventListener('click',function(){pick(row.getAttribute('data-pid'),row);});
        });
      }).catch(function(){res.textContent='Search failed';});
  }
  q.addEventListener('input',function(){clearTimeout(t);t=setTimeout(search,250);});
})();
</script>"""


def dg_queue_add(email, pid, reason, s3=None, now=None):
    """Add or update one access-queue entry (deal-gate/queue.json):
    reason 'signup' is skipped when the email is already queued or declined;
    'self-confirmed' always (re)queues and lifts a decline. Read-modify-write,
    fail-soft: one log line (never the address), never raises. True if written."""
    email = (email or "").strip().lower()
    if not email or reason not in ("signup", "self-confirmed"):
        return False
    if reason == "signup" and email in _dg_queue_seen:
        return False
    now = time.time() if now is None else now
    iso = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")
    try:
        s3 = s3 or boto3.client('s3')
        try:
            data = json.loads(s3.get_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY)["Body"].read())
        except Exception as e:
            if "NoSuchKey" not in type(e).__name__ and "NoSuchKey" not in str(e):
                raise
            data = {}
        if not isinstance(data, dict):
            data = {}
        items = data.get("items") if isinstance(data.get("items"), dict) else {}
        declined = data.get("declined") if isinstance(data.get("declined"), dict) else {}
        if reason == "signup" and (email in items or email in declined):
            _dg_queue_seen.add(email)
            return False
        prev = items.get(email) if isinstance(items.get(email), dict) else {}
        items[email] = {"email": email, "person_id": (str(pid) if pid else prev.get("person_id")),
                        "reason": reason, "first_at": prev.get("first_at") or iso, "last_at": iso}
        if reason == "self-confirmed":
            declined.pop(email, None)
        out = dict(data, items=items, declined=declined)
        s3.put_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY, ContentType="application/json",
                      Body=json.dumps(out).encode())
        _dg_queue_seen.add(email)
        _dg_queue_cache.update({"data": _dg_queue_sections(out), "checked_at": now})
        logger.info(f"deal-gate: access queue updated ({reason})")
        return True
    except Exception as e:
        logger.warning(f"deal-gate: access queue write failed ({type(e).__name__})")
        return False


def dg_queue_read(s3=None, now=None):
    """The access queue ({"items", "declined"}), cached DG_QUEUE_TTL seconds;
    missing = empty, unreadable = None (one log line). Never raises."""
    now = time.time() if now is None else now
    c = _dg_queue_cache
    if c["checked_at"] and now - c["checked_at"] < DG_QUEUE_TTL:
        return c["data"]
    c["checked_at"] = now
    try:
        s3 = s3 or boto3.client('s3')
        try:
            data = json.loads(s3.get_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY)["Body"].read())
        except Exception as e:
            if "NoSuchKey" not in type(e).__name__ and "NoSuchKey" not in str(e):
                raise
            data = {}
        c["data"] = _dg_queue_sections(data)
    except Exception as e:
        logger.info(f"deal-gate: access queue unreadable ({type(e).__name__})")
        c["data"] = None
    return c["data"]


def _dg_queue_sections(data):
    """The queue file's sections: investor 'items', 'declined' and 'intermediaries'
    (broker / adviser / finder answers, never part of the investor queue)."""
    data = data if isinstance(data, dict) else {}
    return {k: (data.get(k) if isinstance(data.get(k), dict) else {})
            for k in ("items", "declined", "intermediaries")}


def dg_queue_item(email, s3=None, now=None, section="items"):
    """This address's queue item (dict) in `section`, or None."""
    q = dg_queue_read(s3, now)
    item = (q or {}).get(section, {}).get((email or "").strip().lower()) if q else None
    return item if isinstance(item, dict) else None


def dg_queue_details(email, pid, details, reason="signup", s3=None, now=None, section="items"):
    """Save details-form answers on this address's queue item (read-modify-write).
    Adds the item when missing, unless the address is declined. section
    'intermediaries' (broker / adviser / finder answer) saves there instead, removes
    any investor item for the address and never touches 'declined'. Returns 'saved',
    'declined' or 'failed' (one log line, never the address). Never raises."""
    email = (email or "").strip().lower()
    if not email:
        return "failed"
    now = time.time() if now is None else now
    iso = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")
    try:
        s3 = s3 or boto3.client('s3')
        try:
            data = json.loads(s3.get_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY)["Body"].read())
        except Exception as e:
            if "NoSuchKey" not in type(e).__name__ and "NoSuchKey" not in str(e):
                raise
            data = {}
        if not isinstance(data, dict):
            data = {}
        sec = _dg_queue_sections(data)
        items, declined = sec["items"], sec["declined"]
        if section == "intermediaries":
            inter = sec["intermediaries"]
            prev = inter.get(email) if isinstance(inter.get(email), dict) else {}
            item = dict(prev)
            item.update(details or {})
            item.update({"email": email, "person_id": (str(pid) if pid else prev.get("person_id")),
                         "reason": "intermediary", "first_at": prev.get("first_at") or iso, "last_at": iso})
            inter[email] = item
            items.pop(email, None)
            out = dict(data, items=items, declined=declined, intermediaries=inter)
            s3.put_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY, ContentType="application/json",
                          Body=json.dumps(out).encode())
            _dg_queue_seen.add(email)
            _dg_queue_cache.update({"data": _dg_queue_sections(out), "checked_at": now})
            logger.info("deal-gate: intermediary details saved")
            return "saved"
        prev = items.get(email) if isinstance(items.get(email), dict) else None
        if prev is None and email in declined:
            logger.info("deal-gate: details not queued (declined)")
            return "declined"
        prev = prev or {}
        item = dict(prev)
        item.update({k: v for k, v in (details or {}).items()})
        item.update({"email": email, "person_id": (str(pid) if pid else prev.get("person_id")),
                     "reason": prev.get("reason") if (prev.get("reason") and reason == "signup") else reason,
                     "first_at": prev.get("first_at") or iso, "last_at": iso})
        items[email] = item
        out = dict(data, items=items, declined=declined)
        s3.put_object(Bucket=DG_BUCKET, Key=DG_QUEUE_KEY, ContentType="application/json",
                      Body=json.dumps(out).encode())
        _dg_queue_seen.add(email)
        _dg_queue_cache.update({"data": _dg_queue_sections(out), "checked_at": now})
        logger.info("deal-gate: access details saved")
        return "saved"
    except Exception as e:
        logger.warning(f"deal-gate: access details write failed ({type(e).__name__})")
        return "failed"


def dg_queue_signup(event, s3=None, now=None):
    """Gated page, switch ON, pending viewer: queue a signed-in viewer with no CRM
    record or a Hold record (reason 'signup'). Never for anonymous viewers."""
    email = _read_identity_email(event)
    if not email or dg_email_hard_blocked(email):
        return False
    key = email.strip().lower()
    if key in _dg_queue_seen:
        return False
    people = dg_people()
    if people is None:
        return False
    by_email, dg_by_id, _ = people
    pids = sorted(by_email.get(key) or ())
    if not pids:
        return dg_queue_add(key, None, "signup", s3, now)
    holds = [p for p in pids if DG_IL_HOLD in {str(i) for i in ((dg_by_id.get(p) or ((),))[0] or ())}]
    if holds:
        return dg_queue_add(key, holds[0], "signup", s3, now)
    _dg_queue_seen.add(key)
    return False


def dg_redact_url(value):
    """A URL (or any string with a query) with DG_STRIP_PARAMS values replaced
    by [redacted]. Strings without '?' or '=' come back unchanged."""
    if not isinstance(value, str) or ("?" not in value and "=" not in value):
        return value
    try:
        head, sep, frag = value.partition("#")
        base, q = head.split("?", 1) if "?" in head else ("", head)
        pairs = urllib.parse.parse_qsl(q, keep_blank_values=True)
        if not pairs:
            return value
        red = urllib.parse.urlencode([(k, "[redacted]" if k.lower() in DG_STRIP_PARAMS else v)
                                      for k, v in pairs])
        out = (base + "?" + red) if "?" in head else red
        return out + (("#" + frag) if sep else "")
    except Exception:
        return "[redacted]"


def dg_redacted_event(event):
    """The event for logging: link/secret query values, cookies and the body removed."""
    try:
        ev = dict(event or {})
        qp = ev.get("queryStringParameters")
        if isinstance(qp, dict):
            ev["queryStringParameters"] = {k: ("[redacted]" if k in DG_STRIP_PARAMS else v)
                                           for k, v in qp.items()}
        if isinstance(ev.get("rawQueryString"), str):
            pairs = urllib.parse.parse_qsl(ev["rawQueryString"], keep_blank_values=True)
            ev["rawQueryString"] = urllib.parse.urlencode(
                [(k, "[redacted]" if k in DG_STRIP_PARAMS else v) for k, v in pairs])
        if isinstance(ev.get("cookies"), list):
            ev["cookies"] = [str(c).split("=", 1)[0] + "=[redacted]" for c in ev["cookies"]]
        for hk in ("headers", "multiValueHeaders"):
            if isinstance(ev.get(hk), dict):
                ev[hk] = {k: ("[redacted]" if str(k).lower() in ("cookie", "authorization")
                              else [dg_redact_url(x) for x in v] if isinstance(v, list)
                              else dg_redact_url(v))
                          for k, v in ev[hk].items()}
        if "body" in ev:
            ev["body"] = "[omitted]"
        for k in ("multiValueQueryStringParameters",):
            if isinstance(ev.get(k), dict):
                ev[k] = {kk: (["[redacted]"] if kk in DG_STRIP_PARAMS else vv) for kk, vv in ev[k].items()}
        return ev
    except Exception:
        return {"note": "event not loggable"}
# --- end deal gate shared block ---


# --- Deal gate: trades-only routes (admin switch page, link API, email-me-a-link, self-confirm) ---
DG_EMAIL_FROM = "Chad Gracia <cgracia@graciagroup.com>"
DG_EMAIL_REPLY_TO = "cgracia@rainmakersecurities.com"
DG_EMAIL_BCC = "cgracia@rainmakersecurities.com"
DG_EMAIL_SUBJECT = "Your link to Gracia Group offers"
DG_EMAIL_FONT_STYLE = "font-family:Aptos, Calibri, Arial, sans-serif;font-size:11pt;color:#000000;width:100%;"
# Signature + RMS disclosure for client emails (same wording as daily-brief's mailer).
DG_EMAIL_SIGNATURE_HTML = (
    '<p style="margin:0;">Chad Gracia<br>'
    "Registered Representative, Rainmaker Securities<br>"
    "WhatsApp: +1-917-549-8969</p>"
    '<p style="margin:12px 0 0 0;">Indications for Accredited Investors: '
    '<a href="https://trades.graciagroup.com/" style="color:#1d4ed8;">https://trades.graciagroup.com/</a></p>'
    '<hr style="border:none;border-top:1px solid #e5e7eb;margin:20px 0;">'
    '<div style="font-size:11px;color:#6b7280;line-height:1.5;">'
    "<p style=\"margin:0 0 8px 0;\">DISCLOSURE: Rainmaker Securities, LLC (&ldquo;RMS&rdquo;) is a "
    '<a href="https://www.finra.org/#/" style="color:#6b7280;">FINRA</a> registered broker-dealer and '
    '<a href="https://www.sipc.org/" style="color:#6b7280;">SIPC</a> member. Find this broker-dealer and its agents on '
    '<a href="https://brokercheck.finra.org" style="color:#6b7280;">BrokerCheck</a>. Our relationship summary can be found on the '
    '<a href="https://www.rainmakersecurities.com/crs" style="color:#6b7280;">RMS website</a>.</p>'
    '<p style="margin:0 0 8px 0;">RMS is engaged by its clients to make referrals to buyers or sellers of private '
    "securities (&ldquo;Securities&rdquo;). If such client closes a Securities transaction with a buyer or seller so "
    "referred, RMS is entitled to a success fee from the client. Such success fee may be in the form of cash or in "
    "warrants to purchase securities of the client or client&rsquo;s affiliate. RMS or RMS representatives may hold "
    "equity in its issuer clients or in the issuers of securities purchased or sold by the parties to a transaction.</p>"
    '<p style="margin:0 0 8px 0;">This communication is confidential and is addressed only to its intended recipient. '
    "This communication does not represent an offer or solicitation to buy or sell Securities. Such an offer must be "
    "made via definitive legal documentation by the seller of securities.</p>"
    '<p style="margin:0 0 8px 0;">Investments in the Securities are speculative and involve a high degree of risk. '
    "An investor in the Securities should have little to no need for liquidity in the foreseeable future and have "
    "sufficient finances to withstand the loss of the entire investment.</p>"
    '<p style="margin:0 0 8px 0;">RMS does not recommend the purchase or sale of Securities. Potential buyers or '
    "sellers of the Securities should seek professional counsel prior to entering into any transaction.</p>"
    '<p style="margin:0 0 8px 0;font-weight:700;">RISK FACTORS</p>'
    '<p style="margin:0 0 8px 0;">Investments in the Securities are speculative and involve a high degree of risk. '
    "Companies engaging in private placements may be early stage and high risk. You should be able to afford the "
    "increased risk of loss with such investments, including the potential of a total loss.</p>"
    '<p style="margin:0 0 8px 0;">An investor in the Securities should have little to no need for liquidity in the '
    "foreseeable future. Unlike an investment purchased on a stock exchange, an investment in a private placement is "
    "highly illiquid. You will most likely be investing in restricted securities, may have difficulty finding a buyer "
    "for the securities when you can resell and, as a result, may need to hold the securities indefinitely.</p>"
    '<p style="margin:0;">Limited disclosure Information. Companies engaging in private placements are not required '
    "to provide the disclosure that would be required in a registered offering. You may have less information to make "
    "an informed investment decision than, for example, stock purchased on a stock exchange, including information "
    "that may help you determine whether the price asked for the investment is a fair price. Potential buyers or "
    "sellers of the Securities should seek professional counsel prior to entering into any transaction.</p></div>"
)


def dg_html_to_text(h):
    """Plain text of each <p> in `h`: <br> -> newline, tags stripped, entities unescaped,
    one blank line between paragraphs."""
    out = []
    for block in re.findall(r"<p\b[^>]*>(.*?)</p>", h, re.S):
        lines = re.sub(r"<br\s*/?>", "\n", block).split("\n")
        t = "\n".join(" ".join(html_mod.unescape(re.sub(r"<[^>]+>", "", ln)).split()) for ln in lines).strip()
        if t:
            out.append(t)
    return "\n\n".join(out)


# Generated from the HTML at import time so the two can never drift.
DG_EMAIL_SIGNATURE_TEXT = dg_html_to_text(DG_EMAIL_SIGNATURE_HTML)
_DG_URL_RE = re.compile(r"https://[^\s<>\"']+")
DG_EMAILS_PER_DAY = 3
DG_REQUESTS_PER_IP_HOUR = 10
_DG_EMAIL_RE = re.compile(r"^[^@\s<>\"',;]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,63}$")
_DG_NO_STORE = {'Content-Type': 'application/json', 'Cache-Control': 'private, no-store'}


def _dg_is_admin(event):
    qp = event.get('queryStringParameters') or {}
    return _is_admin_key(qp.get('admin_key')) or _is_admin_key(_get_cookie(event, 'admin_key'))


def _dg_json(status, payload):
    return {'statusCode': status, 'headers': dict(_DG_NO_STORE), 'body': json.dumps(payload)}


def _dg_body_params(event):
    """Form-encoded or JSON POST body as a flat dict of strings."""
    body = event.get('body') or ''
    if event.get('isBase64Encoded'):
        try:
            body = base64.b64decode(body).decode('utf-8', 'replace')
        except Exception:
            body = ''
    body = body[:20000]
    hdrs = {str(k).lower(): v for k, v in (event.get('headers') or {}).items()}
    if 'json' in str(hdrs.get('content-type') or '').lower() or body.lstrip().startswith('{'):
        try:
            data = json.loads(body)
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {k: v[0] for k, v in urllib.parse.parse_qs(body, keep_blank_values=True).items()}


def _dg_client_ip(event):
    hdrs = {str(k).lower(): v for k, v in (event.get('headers') or {}).items()}
    xff = str(hdrs.get('x-forwarded-for') or '').split(',')[0].strip()
    rc = event.get('requestContext') or {}
    return xff or (rc.get('http') or {}).get('sourceIp') or (rc.get('identity') or {}).get('sourceIp') or 'unknown'


def _dg_missing(e):
    code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code')
    return type(e).__name__ in ('NoSuchKey', 'NotFound') or code in ('NoSuchKey', '404', 'NotFound')


def _dg_rate_hit(s3, key, limit):
    """Count one use against a small S3 counter. True = allowed. Any S3 error
    other than a missing object fails closed (not allowed)."""
    count = 0
    try:
        obj = s3.get_object(Bucket=DG_BUCKET, Key=key)
        count = int((json.loads(obj['Body'].read()) or {}).get('count') or 0)
    except Exception as e:
        if not _dg_missing(e):
            logger.warning(f"deal-gate: rate counter unreadable ({type(e).__name__})")
            return False
    if count >= limit:
        return False
    try:
        s3.put_object(Bucket=DG_BUCKET, Key=key, Body=json.dumps({'count': count + 1}).encode(),
                      ContentType='application/json')
    except Exception as e:
        logger.warning(f"deal-gate: rate counter write failed ({type(e).__name__})")
        return False
    return True


def _dg_hash(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:32]


def dg_email_text(first_name, link):
    hello = f"Hello {first_name}," if first_name else "Hello,"
    return (f"{hello}\n\nHere is your personal link to current offers:\n{link}\n\n"
            "It opens the page you were viewing. Once you open it, deal terms on every deal page stay "
            "visible on this device and browser for six months, so you won't need to do this again for "
            "other deals. If you use another device, request a new link there.\n\n"
            "Please don't forward this link; it is tied to you.\n\n"
            "Best wishes,\nChad Gracia\n")


def _dg_email_line_html(line):
    """One escaped line with every https:// URL as a clickable link."""
    out, pos = [], 0
    for m in _DG_URL_RE.finditer(line):
        url = m.group(0).rstrip(".,;:!?)")
        out.append(html_mod.escape(line[pos:m.start()]))
        out.append(f'<a href="{html_mod.escape(url, quote=True)}" style="color:#1d4ed8;">{html_mod.escape(url)}</a>')
        pos = m.start() + len(url)
    out.append(html_mod.escape(line[pos:]))
    return "".join(out)


def dg_email_parts(first_name, link):
    """(html, text) of the one-click link email: dg_email_text's wording with the trailing
    "Chad Gracia" replaced by the full signature + RMS disclosure (name appears once)."""
    body = dg_email_text(first_name, link).rstrip()
    if body.endswith("\nChad Gracia"):
        body = body[:-len("Chad Gracia")].rstrip()
    blocks = [b.strip("\n") for b in re.split(r"\n[ \t]*\n", body) if b.strip()]
    paras = "".join(
        f'<p style="margin:{"0" if i == len(blocks) - 1 else "0 0 12px 0"};">'
        + "<br>".join(_dg_email_line_html(ln) for ln in b.split("\n")) + "</p>"
        for i, b in enumerate(blocks))
    html_body = (f'<html><body style="margin:0;padding:0;"><div style="{DG_EMAIL_FONT_STYLE}">'
                 + paras + DG_EMAIL_SIGNATURE_HTML + "</div></body></html>")
    return html_body, f"{body}\n{DG_EMAIL_SIGNATURE_TEXT}\n"


def _dg_view_link_request(event, s3=None, ses=None, now=None):
    """POST /?view=view-link-request. Same response whatever happens; an email
    goes out only to an address that matches a cleared person. Never writes to
    Pipeline; never logs the address or the link."""
    ok = _dg_json(200, {'ok': True})
    try:
        now = time.time() if now is None else now
        p = _dg_body_params(event)
        s3 = s3 or boto3.client('s3')
        stamp = datetime.fromtimestamp(now, timezone.utc)
        ip_key = f"{DG_REQUESTS_PREFIX}ip/{stamp.strftime('%Y%m%d%H')}/{_dg_hash(_dg_client_ip(event))}.json"
        if not _dg_rate_hit(s3, ip_key, DG_REQUESTS_PER_IP_HOUR):
            logger.info("deal-gate: link request refused (ip limit)")
            return ok
        if (p.get('website') or '').strip():
            logger.info("deal-gate: link request ignored (honeypot)")
            return ok
        email = (p.get('email') or '').strip().lower()
        if len(email) > 254 or not _DG_EMAIL_RE.match(email):
            return ok
        path = dg_clean_path((p.get('path') or '/').strip(), '/')
        if not _dg_secret():
            return ok
        people = dg_people()
        if people is None:
            logger.warning("deal-gate: link request skipped (people index unreadable)")
            return ok
        state, pid = dg_state_for_email(email, people)
        if state != 'cleared' or not pid:
            logger.info("deal-gate: link request: no cleared match")
            return ok
        em_key = f"{DG_REQUESTS_PREFIX}email/{stamp.strftime('%Y%m%d')}/{_dg_hash(email)}.json"
        if not _dg_rate_hit(s3, em_key, DG_EMAILS_PER_DAY):
            logger.info("deal-gate: link request refused (address limit)")
            return ok
        token = dg_make_token(pid, now=now)
        if not token:
            return ok
        link = DG_SITE + path + ('&' if '?' in path else '?') + 'v=' + token
        first = (people[1].get(pid) or ((), ''))[1]
        html_body, text_body = dg_email_parts(first, link)
        (ses or boto3.client('ses', region_name='us-east-1')).send_email(
            Source=DG_EMAIL_FROM,
            Destination={'ToAddresses': [email], 'BccAddresses': [DG_EMAIL_BCC]},
            ReplyToAddresses=[DG_EMAIL_REPLY_TO],
            Message={'Subject': {'Data': DG_EMAIL_SUBJECT, 'Charset': 'UTF-8'},
                     'Body': {'Html': {'Data': html_body, 'Charset': 'UTF-8'},
                              'Text': {'Data': text_body, 'Charset': 'UTF-8'}}})
        logger.info("deal-gate: personal link emailed")
    except Exception as e:
        logger.warning(f"deal-gate: link request failed ({type(e).__name__})")
    return ok


def _dg_view_link_api(event):
    """Admin-only JSON: ?view=view-link&q=... (up to 10 people) or
    &pid=...&dest=... (the personal link for that page)."""
    if not _dg_is_admin(event):
        return _dg_json(403, {'error': 'Forbidden'})
    qp = event.get('queryStringParameters') or {}
    people = dg_people()
    if people is None:
        return _dg_json(503, {'error': 'People index unavailable'})
    by_email, dg_by_id, _ = people
    pid = (qp.get('pid') or '').strip()
    if pid:
        rec = dg_by_id.get(pid)
        if rec is None:
            return _dg_json(404, {'error': 'Unknown person'})
        if dg_record_state(rec) == 'hard':
            return _dg_json(200, {'error': 'Blocked: Rainmaker/broker'})
        dest = dg_clean_path((qp.get('dest') or '/').strip(), '/')
        token = dg_make_token(pid)
        if not token:
            return _dg_json(200, {'error': 'Personal links are disabled (VIEW_LINK_SECRET not set)'})
        return _dg_json(200, {'link': DG_SITE + dest + ('&' if '?' in dest else '?') + 'v=' + token,
                              'state': dg_combine([dg_record_state(rec)])})
    q = (qp.get('q') or '').strip().lower()
    if len(q) < 2:
        return _dg_json(200, {'matches': []})
    matches = []
    for p_id, rec in dg_by_id.items():
        levels, first, name, company, emails = rec[:5]
        if q in name.lower() or q in company.lower() or any(q in e for e in emails):
            raw = dg_record_state(rec)
            matches.append({'pid': p_id, 'name': name, 'company': company,
                            'email': emails[0] if emails else '', 'state': dg_combine([raw]),
                            'hard': raw == 'hard'})
            if len(matches) >= 10:
                break
    return _dg_json(200, {'matches': matches})


DG_SC_PER_PERSON_DAY = 3
DG_SC_NOTE_CATEGORY = 69759      # same default note category as pipeline-agent add_note
def dg_self_confirm_option(now=None):
    """Option id of Self-Confirmed Accredited on the Investor Level field (verified, hardcoded)."""
    return int(DG_IL_SELF)


def _dg_same_site(event):
    """CSRF: the POST must come from a page on DG_SITE (Origin, else Referer)."""
    hdrs = {str(k).lower(): str(v) for k, v in (event.get('headers') or {}).items()}
    origin = hdrs.get('origin')
    if origin:
        return origin.rstrip('/') == DG_SITE
    ref = hdrs.get('referer') or ''
    return ref == DG_SITE or ref.startswith(DG_SITE + '/')


def _dg_sc_back(path, cookies=None, event=None):
    resp = {'statusCode': 303, 'headers': {'Location': DG_SITE + dg_clean_path(path, '/'),
                                           'Cache-Control': 'private, no-store'}, 'body': ''}
    return dg_add_cookies(resp, event or {}, cookies) if cookies else resp


def _dg_sc_failed(path):
    esc = html_mod.escape
    return {'statusCode': 200,
            'headers': {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'private, no-store'},
            'body': ('<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex">'
                     '<title>Please try again</title></head>'
                     '<body style="font-family:Arial,sans-serif;max-width:560px;margin:40px auto;padding:0 16px">'
                     "<p>We couldn't record your confirmation just now. Please go back and try again.</p>"
                     f'<p><a href="{esc(path, quote=True)}">Back to the page</a></p></body></html>')}


def _dg_self_confirm(event, s3=None, ses=None, now=None):
    """POST /?view=self-confirm: a pending viewer on a blank / Unknown / Hold record
    confirms they are accredited. Pipeline PUT of Investor Level = Self-Confirmed
    Accredited first; only on success: note on the person, warm-cache update (still
    pending), access-queue entry, one-line email to Chad, gg_sc cookie (thank-you
    only) and a 303 back to the page. It never clears the viewer: Chad approves from
    the daily brief. Never logs the address, IP or token."""
    p = _dg_body_params(event)
    path = dg_clean_path((p.get('path') or '/').strip(), '/')
    if not _dg_same_site(event):
        logger.info("deal-gate: self-confirm refused (cross-site)")
        return {'statusCode': 403, 'headers': {'Content-Type': 'text/plain; charset=utf-8'}, 'body': 'Forbidden'}
    try:
        now = time.time() if now is None else now
        s3 = s3 or boto3.client('s3')
        stamp = datetime.fromtimestamp(now, timezone.utc)
        ip = _dg_client_ip(event)
        ip_key = f"{DG_REQUESTS_PREFIX}selfconfirm/ip/{stamp.strftime('%Y%m%d%H')}/{_dg_hash(ip)}.json"
        if not _dg_rate_hit(s3, ip_key, DG_REQUESTS_PER_IP_HOUR):
            logger.info("deal-gate: self-confirm refused (ip limit)")
            return _dg_sc_failed(path)
        if (p.get('website') or '').strip():
            logger.info("deal-gate: self-confirm ignored (honeypot)")
            return _dg_sc_back(path)
        if not _dg_secret():
            return _dg_sc_failed(path)
        state, holds, _thanked = dg_viewer_detail(event)
        if state != 'pending' or not holds:
            logger.info(f"deal-gate: self-confirm not applicable ({state})")
            return _dg_sc_back(path)
        if dg_verify_token(p.get('t') or '', 'scf1', now) not in holds:
            logger.info("deal-gate: self-confirm refused (bad or expired form token)")
            return _dg_sc_failed(path)
        pid_key = f"{DG_REQUESTS_PREFIX}selfconfirm/pid/{stamp.strftime('%Y%m%d')}/{_dg_hash(holds[0])}.json"
        if not _dg_rate_hit(s3, pid_key, DG_SC_PER_PERSON_DAY):
            logger.info("deal-gate: self-confirm refused (person limit)")
            return _dg_sc_failed(path)
        opt = dg_self_confirm_option()
        if not opt:
            return _dg_sc_failed(path)
        for pid in holds:
            _pd_api('PUT', f'/people/{pid}.json',
                    {'person': {'custom_fields': {INVESTOR_LEVEL_FIELD: opt}}})
        logger.info(f"deal-gate: self-confirmed accredited ({len(holds)} record(s))")
    except Exception as e:
        logger.warning(f"deal-gate: self-confirm failed ({type(e).__name__})")
        return _dg_sc_failed(path)
    url = DG_SITE + path
    ts = stamp.strftime('%Y-%m-%d %H:%M:%S UTC')
    for pid in holds:
        try:
            _pd_api('POST', '/notes.json', {'note': {
                'content': f"Self-confirmed accredited on deal page {url}, {ts}, IP {ip}",
                'note_category_id': DG_SC_NOTE_CATEGORY, 'person_id': int(pid)}})
        except Exception as e:
            logger.warning(f"deal-gate: self-confirm note failed ({type(e).__name__})")
    dg_mark_level(holds, opt)
    dg_queue_add(_read_identity_email(event), holds[0], 'self-confirmed', s3, now)
    try:
        people = dg_people()
        rec = (people[1].get(holds[0]) if people else None) or ((), '', '', '', ())
        name, company, emails = rec[2], rec[3], rec[4]
        email = _read_identity_email(event) or (emails[0] if emails else '')
        line = (f"Self-confirmed accredited: {name or '(no name)'}, {email or '(no email)'}, "
                f"{company or '(no company)'}, {url}. Still pending: approve or decline in the daily brief access queue.")
        (ses or boto3.client('ses', region_name='us-east-1')).send_email(
            Source=DG_EMAIL_FROM, Destination={'ToAddresses': [DG_EMAIL_REPLY_TO]},
            Message={'Subject': {'Data': f"Self-confirmed accredited: {name or email or holds[0]}", 'Charset': 'UTF-8'},
                     'Body': {'Text': {'Data': line + "\n", 'Charset': 'UTF-8'}}})
    except Exception as e:
        logger.warning(f"deal-gate: self-confirm email failed ({type(e).__name__})")
    return _dg_sc_back(path, [dg_sc_cookie(holds[0], now)], event)


DG_AD_PER_EMAIL_DAY = 5
DG_AD_EMAIL_EVERY = 24 * 3600


def _dg_ad_failed(path, msg="We couldn't save your details just now. Please go back and try again."):
    esc = html_mod.escape
    return {'statusCode': 200,
            'headers': {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'private, no-store'},
            'body': ('<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex">'
                     '<title>Please try again</title></head>'
                     '<body style="font-family:Arial,sans-serif;max-width:560px;margin:40px auto;padding:0 16px">'
                     f'<p>{esc(msg)}</p><p><a href="{esc(path, quote=True)}">Back to the page</a></p></body></html>')}


def _dg_ad_forbidden():
    return {'statusCode': 403, 'headers': {'Content-Type': 'text/plain; charset=utf-8',
                                           'Cache-Control': 'private, no-store'}, 'body': 'Forbidden'}


DG_AD_LIVE_TIMEOUT = 3          # seconds for the live Pipeline lookup by email


def _dg_live_person_id(email, timeout=DG_AD_LIVE_TIMEOUT):
    """One live Pipeline lookup by exact email (same approach as pipeline-agent's
    signup check: query by email, then compare the returned address
    case-insensitively). Person id str or None. Read-only, one request,
    `timeout` seconds at most, never raises, never logs the address."""
    want = (email or "").strip().lower()
    if not want:
        return None
    try:
        req = urllib.request.Request(
            "https://api.pipelinecrm.com/api/v3/people.json?conditions[email]="
            + urllib.parse.quote(want) + "&per_page=3",
            headers={'Accept': 'application/json', **_pipeline_auth_headers()})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode() or '{}')
        for p in (data.get('entries') or []) if isinstance(data, dict) else []:
            if isinstance(p, dict) and p.get('id') is not None and want in {
                    str(p.get(k) or '').strip().lower() for k in ('email', 'email2', 'home_email')}:
                logger.info("deal-gate: access details live lookup matched")
                return str(p['id'])
        logger.info("deal-gate: access details live lookup found no person")
    except Exception as e:
        logger.warning(f"deal-gate: access details live lookup failed ({type(e).__name__})")
    return None


def _dg_ad_pipeline(pid, first, last, accredited, eligible, url, ts, ip):
    """Best-effort Pipeline writes for an existing person: first / last name ONLY
    where the current one is blank or a placeholder; Investor Level =
    Self-Confirmed (and a note) for an accredited answer on a blank / Unknown /
    Hold record, exactly like the confirm button. Never creates or links anything.
    Returns True when the level was set."""
    try:
        cur = _pd_api('GET', f'/people/{pid}.json') or {}
        cur = cur.get('person', cur) if isinstance(cur, dict) else {}
    except Exception as e:
        logger.warning(f"deal-gate: access details person read failed ({type(e).__name__})")
        return False
    person = {}
    if dg_name_is_placeholder(cur.get('first_name')):
        person['first_name'] = first
    if dg_name_is_placeholder(cur.get('last_name')):
        person['last_name'] = last
    if eligible is None:        # live match: eligibility from the live record's level
        cf = cur.get('custom_fields') if isinstance(cur.get('custom_fields'), dict) else {}
        eligible = dg_level_confirmable(_cf_option_ids(cf.get(INVESTOR_LEVEL_FIELD)))
    level_set = accredited == 'yes' and eligible
    if level_set:
        person['custom_fields'] = {INVESTOR_LEVEL_FIELD: int(DG_IL_SELF)}
    if not person:
        return False
    try:
        _pd_api('PUT', f'/people/{pid}.json', {'person': person})
        logger.info("deal-gate: access details Pipeline update "
                    f"({', '.join(sorted(k for k in person if k != 'custom_fields')) or 'no name'}"
                    f"{'; level' if level_set else ''})")
    except Exception as e:
        logger.warning(f"deal-gate: access details Pipeline update failed ({type(e).__name__})")
        return False
    if level_set:
        try:
            _pd_api('POST', '/notes.json', {'note': {
                'content': f"Self-confirmed accredited on deal page {url}, {ts}, IP {ip}",
                'note_category_id': DG_SC_NOTE_CATEGORY, 'person_id': int(pid)}})
        except Exception as e:
            logger.warning(f"deal-gate: access details note failed ({type(e).__name__})")
    return level_set


# --- Domain auto-approval (access form only) ---------------------------------
# A requester whose corporate email domain is shared by another cleared client is
# cleared at once instead of queued. trades decides; daily-brief's access-queue
# endpoint (act=auto_approve, behind BRIEF_PAGE_URL + BRIEF_PAGE_KEY) executes the
# same steps as its manual Approve: Pipeline Investor Level = Substantive FIRST, then
# approved.json, a Pipeline note, the brief's "Auto-approved" list and the existing
# approval email. Any failure, or the env vars unset = queued exactly as before.
# Nothing here runs for anyone who doesn't submit the access form.
FREE_EMAIL_DOMAINS = frozenset({
    "gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "msn.com", "yahoo.com",
    "yahoo.co.uk", "ymail.com", "aol.com", "icloud.com", "me.com", "mac.com", "proton.me", "protonmail.com",
    "pm.me", "gmx.com", "gmx.de", "mail.com", "mail.ru", "yandex.ru", "yandex.com", "zoho.com", "fastmail.com",
    "hushmail.com", "qq.com", "163.com", "126.com", "naver.com", "web.de", "t-online.de", "orange.fr", "free.fr",
    "comcast.net", "verizon.net", "sbcglobal.net", "btinternet.com", "bigpond.com", "rogers.com", "shaw.ca",
    # beyond the minimum list
    "outlook.co.uk", "hotmail.co.uk", "hotmail.fr", "live.co.uk", "yahoo.ca", "yahoo.fr", "yahoo.de",
    "yahoo.co.jp", "yahoo.com.au", "rocketmail.com", "gmx.net", "gmx.at", "gmx.ch", "mail.ch", "tutanota.com",
    "tuta.io", "hey.com", "att.net", "cox.net", "charter.net", "earthlink.net", "optonline.net", "bellsouth.net",
    "frontier.com", "libero.it", "virgilio.it", "laposte.net", "sfr.fr", "wanadoo.fr", "freenet.de", "seznam.cz",
    "wp.pl", "o2.pl", "interia.pl", "ukr.net", "i.ua", "rambler.ru", "bk.ru", "list.ru", "inbox.ru", "sina.com",
    "sohu.com", "yeah.net", "foxmail.com", "hanmail.net", "daum.net", "rediffmail.com", "ntlworld.com",
    "sky.com", "talktalk.net", "virginmedia.com", "blueyonder.co.uk", "telus.net", "sympatico.ca",
    "optusnet.com.au", "xtra.co.nz", "zoho.eu", "mailbox.org", "posteo.de", "duck.com", "aim.com"})
DG_AUTO_RAINMAKER_DOMAINS = ("rainmakersecurities.com", "rainmakerapac.com")
# Suffixes that are never one organisation's domain (common multi-label public suffixes).
DG_AUTO_PUBLIC_SUFFIXES = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "ltd.uk", "plc.uk", "me.uk", "net.uk", "com.au", "net.au", "org.au",
    "edu.au", "gov.au", "co.nz", "org.nz", "net.nz", "co.jp", "ne.jp", "or.jp", "ac.jp", "co.kr", "or.kr",
    "co.in", "net.in", "org.in", "com.br", "net.br", "org.br", "com.cn", "net.cn", "org.cn", "com.hk", "org.hk",
    "com.sg", "org.sg", "edu.sg", "com.tw", "org.tw", "co.za", "org.za", "com.mx", "org.mx", "com.ar", "com.co",
    "com.tr", "com.my", "com.ph", "com.vn", "co.id", "co.il", "org.il", "co.th", "com.pk", "com.ng", "com.eg",
    "com.sa", "com.es", "com.pl", "co.at", "or.at", "com.ru", "com.ua", "co.ke", "github.io", "herokuapp.com",
    "blogspot.com", "appspot.com", "cloudfront.net", "amazonaws.com", "azurewebsites.net", "vercel.app",
    "netlify.app", "pages.dev", "workers.dev", "firebaseapp.com", "web.app"})
# Investor Levels that vouch (the gate's cleared set). Self-Confirmed, Hold, Unknown and
# Non-Accredited never vouch; a record that also carries Hold / Non-Accredited / Self-Confirmed doesn't either.
DG_AUTO_VOUCH_LEVELS = frozenset({"7162165", "6950563", "7209227", "6950564"})
DG_AUTO_VOUCH_DISQUALIFY = frozenset({"7161646", "6950562", "7223459"})
DG_AUTO_LEVEL_RANK = {"6950564": 4, "7209227": 3, "6950563": 2, "7162165": 1}
# Transactor Types that vouch: VC/PE Fund, Institution, Hedge Fund, Family Office, Syndicator.
DG_AUTO_VOUCH_TRANSACTORS = frozenset({"6484808", "6484812", "7037492", "6484811", "6859893"})
# Never vouch even alongside an allowed type: Natural Person, Intermediary-Co-Broker,
# and the other broker types the gate hard-blocks.
DG_AUTO_NEVER_VOUCH = frozenset({"6484810", "6577160", "6888332", "6888333"})
DG_AUTO_REQUESTER_BLOCK = frozenset({"6577160"})      # requester tagged Intermediary-Co-Broker
DG_AUTO_SOURCE_LABEL = "Source"
DG_AUTO_SOURCE_RMS = "rms"
DG_AUTO_SOURCE_TTL = 3600
DG_AUTO_TIMEOUT = 12
_dg_auto_source_cache = {"checked_at": 0.0, "rule": None}


def dg_auto_can_vouch(level_ids, transactor_ids):
    """True when a CRM record may vouch for its email domain."""
    lv, tt = set(level_ids or ()), set(transactor_ids or ())
    return (bool(lv & DG_AUTO_VOUCH_LEVELS) and not (lv & DG_AUTO_VOUCH_DISQUALIFY)
            and bool(tt & DG_AUTO_VOUCH_TRANSACTORS) and not (tt & DG_AUTO_NEVER_VOUCH))


def dg_auto_domain(email):
    """The requester's lowercase email domain when it may be used for auto-approval:
    not a free-mail, Rainmaker, public-suffix-only, single-label or IP-literal domain. Else None."""
    em = (email or "").strip().lower()
    if em.count("@") != 1:
        return None
    dom = em.split("@", 1)[1].strip().rstrip(".")
    if not dom or dom.startswith("[") or ":" in dom or not re.fullmatch(r"[a-z0-9.-]+", dom):
        return None
    labels = dom.split(".")
    if len(labels) < 2 or any(not l for l in labels) or all(l.isdigit() for l in labels):
        return None
    if labels[-1].isdigit():                       # IPv4-like literal
        return None
    if dom in FREE_EMAIL_DOMAINS or dom in DG_AUTO_PUBLIC_SUFFIXES:
        return None
    if any(dom == r or dom.endswith("." + r) for r in DG_AUTO_RAINMAKER_DOMAINS):
        return None
    return dom


def dg_auto_voucher(email, exclude_pids=()):
    """(pid, name, level label) of the best OTHER cleared person at the requester's
    domain (highest Investor Level, then lowest id), from the people-slim index. None
    when the domain is not eligible, nobody vouches, or the index is unreadable."""
    dom = dg_auto_domain(email)
    if not dom or _people_slim_status_index() is None:
        return None
    skip = {str(x) for x in (exclude_pids or ()) if x}
    best = None
    for pid, name, levels in (_people_slim_cache.get("dg_vouch_by_domain") or {}).get(dom, ()):
        if pid in skip:
            continue
        rank = max(DG_AUTO_LEVEL_RANK.get(l, 0) for l in levels)
        key = (-rank, int(pid) if pid.isdigit() else 0)
        if best is None or key < best[0]:
            top = max((l for l in levels if l in DG_AUTO_LEVEL_RANK), key=DG_AUTO_LEVEL_RANK.get)
            best = (key, (pid, name or "(no name)", DG_IL_LABELS.get(top, top)))
    return best[1] if best else None


def _dg_auto_source_rule():
    """(field key, RMS option ids) of the person field "Source", cached an hour.
    None when it can't be resolved: the auto-approval then fails closed (queued)."""
    c = _dg_auto_source_cache
    if c["rule"] is not None and time.time() - c["checked_at"] < DG_AUTO_SOURCE_TTL:
        return c["rule"]
    try:
        hits = [f for f in _fields_admin_list('person', DG_AUTO_SOURCE_LABEL)['fields']
                if (f.get('name') or '').strip().lower() == DG_AUTO_SOURCE_LABEL.lower()]
        if len(hits) != 1:
            logger.warning(f"deal-gate: auto-approve Source field not resolved ({len(hits)} matches)")
            return None
        f = hits[0]
        rms = frozenset(str(o.get('id')) for o in f.get('options') or ()
                        if (o.get('name') or '').strip().lower() == DG_AUTO_SOURCE_RMS)
        c.update({"rule": (f['key'], rms), "checked_at": time.time()})
        return c["rule"]
    except Exception as e:
        logger.warning(f"deal-gate: auto-approve Source field lookup failed ({type(e).__name__})")
        return None


def dg_auto_requester_ok(cur, source_rule):
    """The requester's own live Pipeline record may be auto-approved: not
    Intermediary-Co-Broker, not Source = RMS, not Non-Accredited."""
    cf = cur.get('custom_fields') if isinstance(cur, dict) and isinstance(cur.get('custom_fields'), dict) else {}
    if _cf_option_ids(cf.get(DG_TRANSACTOR_FIELD)) & DG_AUTO_REQUESTER_BLOCK:
        return False
    if DG_IL_NON_ACCREDITED in _cf_option_ids(cf.get(INVESTOR_LEVEL_FIELD)):
        return False
    if not source_rule:
        return False
    key, rms = source_rule
    vals = _cf_option_ids(cf.get(key))
    if vals & set(rms) or any(v.strip().lower() == DG_AUTO_SOURCE_RMS for v in vals):
        return False
    return True


def _dg_auto_brief_post(base, bkey, form):
    """POST act=auto_approve to daily-brief's access-queue endpoint; parsed JSON reply."""
    sep = '&' if '?' in base else '?'
    req = urllib.request.Request(
        f"{base}{sep}view=access-queue&key={urllib.parse.quote(bkey, safe='')}",
        data=urllib.parse.urlencode(form).encode(), method='POST',
        headers={'Content-Type': 'application/x-www-form-urlencoded', 'Accept': 'application/json'})
    with urllib.request.urlopen(req, timeout=DG_AUTO_TIMEOUT) as resp:
        return json.loads(resp.read().decode() or '{}')


def _dg_auto_approve(email, pid, exclude_pids, d):
    """Try the domain auto-approval for one access-form submission. Returns the
    voucher {pid, name, level, domain, emailed} after daily-brief confirmed the Pipeline
    write; None in every other case (the caller then queues as before). Never raises,
    never logs the address, names or the brief URL/key."""
    try:
        if d.get('accredited') != 'yes' or not pid:
            return None
        base, bkey = os.environ.get('BRIEF_PAGE_URL', ''), os.environ.get('BRIEF_PAGE_KEY', '')
        if not base or not bkey:
            return None
        voucher = dg_auto_voucher(email, set(exclude_pids or ()) | {str(pid)})
        if not voucher:
            return None
        cur = _pd_api('GET', f'/people/{pid}.json') or {}
        cur = cur.get('person', cur) if isinstance(cur, dict) else {}
        if not dg_auto_requester_ok(cur, _dg_auto_source_rule()):
            logger.info("deal-gate: auto-approve not applicable (requester record)")
            return None
        dom = dg_auto_domain(email)
        form = {'act': 'auto_approve', 'email': email.strip().lower(), 'person_id': str(pid), 'domain': dom,
                'voucher_id': voucher[0], 'voucher_name': voucher[1], 'voucher_level': voucher[2]}
        for k in ('first_name', 'last_name', 'country', 'employer', 'accredited', 'linkedin', 'from', 'details_at'):
            form[k] = d.get(k) or ''
        res = _dg_auto_brief_post(base, bkey, form)
        if not (isinstance(res, dict) and res.get('ok') is True):
            logger.info(f"deal-gate: auto-approve not done ({(res or {}).get('reason') if isinstance(res, dict) else 'bad reply'})")
            return None
        logger.info("deal-gate: auto-approved by email domain")
        return {'pid': voucher[0], 'name': voucher[1], 'level': voucher[2], 'domain': dom,
                'emailed': bool(res.get('emailed'))}
    except Exception as e:
        logger.warning(f"deal-gate: auto-approve failed, queued instead ({type(e).__name__})")
        return None


# Approve / decline link in Chad's "Access request" email: opens daily-brief's
# ?view=access-approve page for this one queue item. Only the token's hash is stored (on
# the queue item, 'link_hash'); daily-brief checks it there, so no shared key is needed.
DG_APPROVE_URL = "https://bddpwqsqvt32ritxpjqlqwhaim0ykbol.lambda-url.us-east-1.on.aws/?view=access-approve"


def _dg_approve_token(email):
    """Per-address link token ('' when VIEW_LINK_SECRET is not set). The same address
    always gets the same token, so a repeat request never breaks an earlier email."""
    secret = _dg_secret()
    if not secret:
        return ''
    msg = "access-approve1:" + (email or '').strip().lower()
    return hmac.new(secret.encode(), msg.encode(), hashlib.sha256).hexdigest()


def _dg_ad_email(s3, ses, email, d, pid, now, auto=None, approve_token=''):
    """One email to Chad per address per 24 h (an auto-approval always sends, subject
    prefixed "Auto-approved: "). Never to the viewer."""
    key = f"{DG_REQUESTS_PREFIX}accessdetails/sent/{dg_email_tag(email)}.json"
    try:
        try:
            last = float((json.loads(s3.get_object(Bucket=DG_BUCKET, Key=key)['Body'].read()) or {}).get('sent_at') or 0)
        except Exception as e:
            if not _dg_missing(e):
                raise
            last = 0.0
        if now - last < DG_AD_EMAIL_EVERY and not auto:
            logger.info("deal-gate: access details email skipped (sent in the last 24 h)")
            return False
        lines = [f"Name: {d['first_name']} {d['last_name']}", f"Email: {email}",
                 f"Country: {d['country']}", f"Employer: {d['employer'] or '(not given)'}",
                 f"LinkedIn: {d.get('linkedin') or '(not given)'}",
                 "Accredited: " + {"yes": "Yes", "intermediary": "Represents clients (broker, adviser or finder)"
                                   }.get(d['accredited'], "Not sure"),
                 f"From: {DG_SITE}{d['from']}",
                 "Pipeline: " + (f"https://app.pipelinecrm.com/people/{pid}" if pid else
                                 "not created yet. The record usually appears within a few minutes; "
                                 "the daily brief queue will link it.")]
        if auto:
            lines += [f"Auto-approved: email domain {auto['domain']} matches {auto['name']} "
                      f"(https://app.pipelinecrm.com/people/{auto['pid']}), Investor Level {auto['level']}.",
                      "Investor Level set to Substantive. To reverse, change it in Pipeline.",
                      "Approval email to the requester: " + ("sent" if auto.get('emailed') else "NOT sent")]
        elif approve_token:
            lines += ["", f"Approve or decline: {DG_APPROVE_URL}&t={approve_token}"]
        base, bkey = os.environ.get('BRIEF_PAGE_URL', ''), os.environ.get('BRIEF_PAGE_KEY', '')
        if base and bkey:
            sep = '&' if '?' in base else '?'
            lines.append(f"Review: {base}{sep}key={urllib.parse.quote(bkey, safe='')}#access-queue")
        (ses or boto3.client('ses', region_name='us-east-1')).send_email(
            Source=DG_EMAIL_FROM, Destination={'ToAddresses': [DG_EMAIL_REPLY_TO]},
            Message={'Subject': {'Data': ("Auto-approved: " if auto else "")
                                         + ("Access request (intermediary): " if d['accredited'] == 'intermediary'
                                            else "Access request: ") + f"{d['first_name']} {d['last_name']}",
                                 'Charset': 'UTF-8'},
                     'Body': {'Text': {'Data': "\n".join(lines) + "\n", 'Charset': 'UTF-8'}}})
        s3.put_object(Bucket=DG_BUCKET, Key=key, ContentType='application/json',
                      Body=json.dumps({'sent_at': now}).encode())
        logger.info("deal-gate: access details email sent to Chad")
        return True
    except Exception as e:
        logger.warning(f"deal-gate: access details email failed ({type(e).__name__})")
        return False


def _dg_access_details(event, s3=None, ses=None, now=None):
    """POST /?view=access-details: a signed-in pending viewer (no CRM record, or a
    blank / Unknown / Hold record) tells us who they are. Saves the answers on
    their access-queue item, fixes a placeholder Pipeline name, records an
    accredited answer like the confirm button, emails Chad (once per 24 h) and
    303s back. NEVER clears the gate. The email comes from the session only.
    Never logs names, the address, the IP or the token."""
    p = _dg_body_params(event)
    path = dg_clean_path((p.get('path') or '/').strip(), '/')
    if not _dg_same_site(event):
        logger.info("deal-gate: access details refused (cross-site)")
        return _dg_ad_forbidden()
    email = _read_identity_email(event)
    if not email:
        logger.info("deal-gate: access details refused (not signed in)")
        return _dg_ad_forbidden()
    now = time.time() if now is None else now
    try:
        s3 = s3 or boto3.client('s3')
        stamp = datetime.fromtimestamp(now, timezone.utc)
        ip = _dg_client_ip(event)
        ip_key = f"{DG_REQUESTS_PREFIX}accessdetails/ip/{stamp.strftime('%Y%m%d%H')}/{_dg_hash(ip)}.json"
        if not _dg_rate_hit(s3, ip_key, DG_REQUESTS_PER_IP_HOUR):
            logger.info("deal-gate: access details refused (ip limit)")
            return _dg_ad_failed(path)
        if (p.get('website') or '').strip():
            logger.info("deal-gate: access details ignored (honeypot)")
            return _dg_sc_back(path)
        if not _dg_secret() or dg_email_hard_blocked(email):
            return _dg_ad_forbidden()
        state, confirm, _thanked = dg_viewer_detail(event)
        if state != 'pending':
            logger.info(f"deal-gate: access details refused ({state})")
            return _dg_ad_forbidden()
        if dg_verify_token(p.get('t') or '', 'adf1', now) != dg_email_tag(email):
            logger.info("deal-gate: access details refused (bad or expired form token)")
            return _dg_ad_failed(path)
        em_key = f"{DG_REQUESTS_PREFIX}accessdetails/email/{stamp.strftime('%Y%m%d')}/{dg_email_tag(email)}.json"
        if not _dg_rate_hit(s3, em_key, DG_AD_PER_EMAIL_DAY):
            logger.info("deal-gate: access details refused (address limit)")
            return _dg_ad_failed(path)
    except Exception as e:
        logger.warning(f"deal-gate: access details failed ({type(e).__name__})")
        return _dg_ad_failed(path)
    d = {'first_name': dg_clean_field(p.get('first_name')), 'last_name': dg_clean_field(p.get('last_name')),
         'country': dg_clean_field(p.get('country')), 'employer': dg_clean_field(p.get('employer')),
         'accredited': (p.get('accredited') or '').strip(),
         'linkedin': dg_normalize_linkedin(p.get('linkedin'))}
    if (not d['first_name'] or not d['last_name'] or d['country'] not in DG_COUNTRIES
            or d['accredited'] not in DG_AD_ANSWERS):
        return _dg_ad_failed(path, "Please fill in your first name, last name and country, "
                                   "and choose one of the options.")
    d['details_at'] = stamp.isoformat(timespec='seconds')
    d['from'] = path
    people = dg_people()
    pids = sorted((people[0].get(email.strip().lower()) or ())) if people else []
    pid = confirm[0] if confirm else (pids[0] if pids else None)
    live = False
    if not pid and people is not None and not pids:
        # Not in the hourly snapshot yet (e.g. created by the signup agent minutes ago).
        pid = _dg_live_person_id(email)
        live = bool(pid)
    auto = _dg_auto_approve(email, pid, pids, d) if d['accredited'] == 'yes' else None
    if auto:
        # Cleared now: never queued. Names only from the form (no Self-Confirmed level).
        url, ts = DG_SITE + path, stamp.strftime('%Y-%m-%d %H:%M:%S UTC')
        _dg_ad_pipeline(pid, d['first_name'], d['last_name'], 'auto', False, url, ts, ip)
        dg_mark_level([pid], DG_IL_SUBSTANTIVE)
        _dg_ad_email(s3, ses, email, d, pid, now, auto=auto)
        return _dg_sc_back(path, None, event)
    approve_token = ''
    if d['accredited'] == 'intermediary':
        # Broker / adviser / finder: never the investor queue, never an Investor Level.
        saved = dg_queue_details(email, pid, d, 'intermediary', s3, now, section='intermediaries')
    else:
        reason = 'self-confirmed' if (d['accredited'] == 'yes' and (confirm or live)) else 'signup'
        approve_token = _dg_approve_token(email)
        link = ({'link_hash': hashlib.sha256(approve_token.encode()).hexdigest(), 'link_at': d['details_at']}
                if approve_token else {})
        saved = dg_queue_details(email, pid, dict(d, **link), reason, s3, now)
        if saved != 'saved':
            approve_token = ''          # nothing stored, so the link could not work
    if saved != 'declined':
        url, ts = DG_SITE + path, stamp.strftime('%Y-%m-%d %H:%M:%S UTC')
        if pid and _dg_ad_pipeline(pid, d['first_name'], d['last_name'], d['accredited'],
                                   None if live else (pid in confirm), url, ts, ip):
            dg_mark_level([pid], DG_IL_SELF)
        _dg_ad_email(s3, ses, email, d, pid, now, approve_token=approve_token)
    return _dg_sc_back(path, [dg_ad_cookie(email, d['accredited'], now)], event)


def _dg_admin_page(event, post=False, s3=None):
    """Admin-only ?view=deal-gate: switch state, link secret yes/no, people-slim
    stats, On/Off (POST only)."""
    if not _dg_is_admin(event):
        return {'statusCode': 403, 'headers': {'Content-Type': 'text/plain; charset=utf-8'},
                'body': 'Forbidden'}
    msg = ''
    if post:
        action = (_dg_body_params(event).get('action') or '').strip().lower()
        if action in ('on', 'off'):
            enabled = action == 'on'
            try:
                (s3 or boto3.client('s3')).put_object(
                    Bucket=DG_BUCKET, Key=DG_SWITCH_KEY, ContentType='application/json',
                    Body=json.dumps({'enabled': enabled,
                                     'updated_at': datetime.now(timezone.utc).isoformat()}).encode())
                _dg_switch_cache.update({'enabled': enabled, 'checked_at': time.time()})
                msg = f"Switch turned {'ON' if enabled else 'OFF'}."
                logger.info(f"deal-gate: switch set {'ON' if enabled else 'OFF'} by admin")
            except Exception as e:
                code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code') or type(e).__name__
                msg = f"S3 write denied or failed ({code}). The switch was NOT changed."
                logger.warning(f"deal-gate: switch write failed ({code})")
    else:
        _dg_switch_cache['checked_at'] = 0.0   # fresh read for the admin view
    enabled = dg_switch_enabled(s3)
    sc_opt = dg_self_confirm_option()
    people = dg_people()
    rows = []
    if people is None:
        rows.append(('people-slim.json', 'unreadable'))
    else:
        by_email, dg_by_id, last_mod = people
        st_counts = {'cleared': 0, 'pending': 0, 'blocked': 0}
        lvl_counts = {}
        hard = 0
        for rec in dg_by_id.values():
            raw = dg_record_state(rec)
            hard += raw == 'hard'
            st_counts[dg_combine([raw])] += 1
            lab = dg_level_label(rec[0])
            lvl_counts[lab] = lvl_counts.get(lab, 0) + 1
        rows += [('people-slim.json LastModified', str(last_mod or 'unknown')),
                 ('People', f"{len(dg_by_id):,}"), ('Emails', f"{len(by_email):,}")]
        rows += [(f"Viewer state: {k}", f"{v:,}") for k, v in st_counts.items()]
        fc = _people_slim_cache.get('dg_field_counts') or {}
        rows += [('Hard-blocked (Rainmaker/broker)', f"{hard:,}"),
                 ('Records with Transactor Type set', f"{fc.get('transactor', 0):,}"),
                 ('People with a second or home email', f"{fc.get('extra_email', 0):,}"),
                 ('Broker access (Partner – Registered)', f"{fc.get('partner_registered', 0):,}"),
                 (f'Investor Level option "{DG_IL_SELF_LABEL}"',
                  str(sc_opt) if sc_opt else 'not found (self-confirm button fails safe)')]
        rows += [(f"Investor Level: {k}", f"{v:,}") for k, v in sorted(lvl_counts.items())]
    esc = html_mod.escape
    table = ''.join(f'<tr><th style="text-align:left;padding:4px 12px 4px 0">{esc(k)}</th>'
                    f'<td style="padding:4px 0">{esc(v)}</td></tr>' for k, v in rows)
    btn = ('<form method="post" action="" style="display:inline-block;margin-right:8px">'
           '<input type="hidden" name="action" value="{a}"><button type="submit" '
           'style="padding:8px 18px;font-size:14px">{label}</button></form>')
    body = (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="robots" content="noindex">'
        '<title>Deal gate · Admin</title></head>'
        '<body style="font-family:Arial,sans-serif;max-width:760px;margin:30px auto;padding:0 16px">'
        '<h1 style="font-size:22px">Deal gate</h1>'
        + (f'<p style="padding:8px 12px;border:1px solid #b45309;background:#fff7e6">{esc(msg)}</p>' if msg else '')
        + f'<p style="font-size:18px">Switch: <strong>{"ON" if enabled else "OFF"}</strong></p>'
        + f'<p>VIEW_LINK_SECRET set: <strong>{"yes" if _dg_secret() else "no"}</strong></p>'
        + btn.format(a='on', label='Turn ON') + btn.format(a='off', label='Turn OFF')
        + f'<table style="margin-top:20px;border-collapse:collapse">{table}</table>'
        '<p style="margin-top:20px;color:#666;font-size:13px">Preview any page as a viewer with '
        '&amp;gate_preview=anon|pending|blocked|cleared, or confirm / confirmed for the self-confirm button and its thank-you (admins only).</p>'
        '</body></html>')
    return {'statusCode': 200,
            'headers': {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'private, no-store'},
            'body': body}
# --- end deal gate trades-only routes ---


AUCTIONS_BUCKET = "full-pipeline-cache"
AUCTIONS_KEY = "auctions.json"
DESK_URL = "https://desk.graciagroup.com"

_PD_HASH_CACHE = {'ts': 0.0, 'emails': '[]', 'domains': '[]'}


PD_SEARCH_ID = 20538950  # "S: Partner Desk Check" — Whitelist-tagged clients


_PIPELINE_JWT_CACHE = {'jwt': None, 'ts': 0.0}
_PIPELINE_JWT_LOCK = threading.Lock()
_PIPELINE_JWT_TTL = 600  # seconds; per warm container


def _pipeline_jwt():
    """Pipeline CRM JWT from s3://pipeline-token/pipeline-jwt.json,
    cached per container for 10 minutes."""
    with _PIPELINE_JWT_LOCK:
        now = time.time()
        if (_PIPELINE_JWT_CACHE['jwt']
                and now - _PIPELINE_JWT_CACHE['ts'] < _PIPELINE_JWT_TTL):
            return _PIPELINE_JWT_CACHE['jwt']
        obj = boto3.client('s3').get_object(Bucket='pipeline-token', Key='pipeline-jwt.json')
        jwt = json.loads(obj['Body'].read())['jwt']
        _PIPELINE_JWT_CACHE.update(jwt=jwt, ts=now)
        return jwt


def _pipeline_auth_headers():
    """Bearer-JWT auth header for Pipeline CRM API v3 requests."""
    return {"Authorization": f"Bearer {_pipeline_jwt()}"}


def _pd_fetch_search_page(page):
    url = (
        "https://api.pipelinecrm.com/api/v3/searches/"
        + str(PD_SEARCH_ID)
        + "/perform.json?per_page=200&page=" + str(page)
    )
    try:
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", **_pipeline_auth_headers()})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception as e:
        logger.error(f"PD search auth failed: {e}")
        raise


PD_FREEMAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com",
    "me.com", "mac.com", "msn.com", "live.com", "comcast.net", "protonmail.com",
    "proton.me", "yandex.ru", "yandex.com", "mail.ru", "gmx.com", "gmx.de", "web.de",
    "ymail.com", "googlemail.com", "att.net", "verizon.net", "sbcglobal.net", "pm.me",
    "hey.com", "fastmail.com", "qq.com", "163.com", "126.com", "hotmail.co.uk",
    "yahoo.co.uk", "btinternet.com", "rogers.com", "shaw.ca", "bell.net", "ukr.net", "i.ua",
}

PD_FIRM_TYPES = {
    "vc or pe fund", "family office", "institution", "hedge fund",
    "syndicator", "wealth advisor", "corporation",
}


def _partner_desk_hash_sets():
    """Build both hash sets for the partner-desk name check from the
    'S: Partner Desk Check' focused list (Whitelist-tagged clients).
    'emails' = every address found in ANY column whose id contains
    'email' (work/home/other); 'domains' = corporate domains of rows
    whose Transactor Type (custom_label_3759163) is an investor
    organization (PD_FIRM_TYPES) — employee holders, natural persons,
    and intermediaries do NOT contribute their domains, and freemail
    domains are always excluded. Cached in-module for 15 minutes; any
    failure returns the last good value so the page renders with the
    checker in its offline state."""
    import time
    import hashlib
    import concurrent.futures
    now = time.time()
    if _PD_HASH_CACHE['emails'] != '[]' and now - _PD_HASH_CACHE['ts'] < 900:
        return _PD_HASH_CACHE
    try:
        rows = []

        def _collect(data):
            cols = [c.get("id") for c in (data.get("columns") or [])]
            email_idx = [i for i, cid in enumerate(cols)
                         if cid and "email" in str(cid).lower()]
            if not email_idx:
                raise RuntimeError("focused list has no email columns")
            i_type = cols.index("custom_label_3759163") if "custom_label_3759163" in cols else None
            for entry in (data.get("entries") or []):
                if not isinstance(entry, list):
                    continue
                t = ""
                if i_type is not None and len(entry) > i_type and entry[i_type]:
                    t = str(entry[i_type]).strip().lower()
                found = []
                for i in email_idx:
                    if len(entry) > i and entry[i]:
                        e = str(entry[i]).strip().lower()
                        if e and "@" in e:
                            found.append(e)
                if found:
                    rows.append((found, t))

        first = _pd_fetch_search_page(1)
        _collect(first)
        pagination = first.get("pagination") or {}
        try:
            pages = min(int(pagination.get("pages") or 1), 25)
        except (TypeError, ValueError):
            pages = 1
        if pages > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                for data in ex.map(_pd_fetch_search_page, range(2, pages + 1)):
                    _collect(data)

        salt = 'gracia-partner-check-v1'
        email_hashes = set()
        firm_domains = set()
        for found, t in rows:
            for e in found:
                email_hashes.add(hashlib.sha256((salt + e).encode('utf-8')).hexdigest()[:16])
                d = e.split("@", 1)[1]
                if d not in PD_FREEMAIL and t in PD_FIRM_TYPES:
                    firm_domains.add(d)
        domain_hashes = {hashlib.sha256((salt + "d:" + d).encode('utf-8')).hexdigest()[:16] for d in firm_domains}
        _PD_HASH_CACHE.update(
            ts=now,
            emails=json.dumps(sorted(email_hashes), separators=(',', ':')),
            domains=json.dumps(sorted(domain_hashes), separators=(',', ':')),
        )
        return _PD_HASH_CACHE
    except Exception as e:
        logger.error(f"partner-desk hash build failed (non-fatal): {e}")
        return _PD_HASH_CACHE



_PD_ANALYZE_FREEMAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "icloud.com",
    "me.com", "mac.com", "msn.com", "live.com", "comcast.net", "protonmail.com",
    "proton.me", "yandex.ru", "yandex.com", "mail.ru", "gmx.com", "gmx.de", "web.de",
    "ymail.com", "googlemail.com", "att.net", "verizon.net", "sbcglobal.net", "pm.me",
    "hey.com", "fastmail.com", "qq.com", "163.com", "126.com", "hotmail.co.uk",
    "yahoo.co.uk", "btinternet.com", "rogers.com", "shaw.ca", "bell.net", "ukr.net", "i.ua",
}


def _pd_analyze_report():
    """Read-only breakdown of the 'S: Weekly Mailer Leads' Pipeline focused
    list: row/email counts, freemail vs corporate split, domain headcounts,
    and a per-column value breakdown. Mirrors the ad-hoc analysis script;
    reuses _pd_fetch_search_page for the actual fetching. No writes."""
    import collections
    import concurrent.futures

    out = []

    def p(*a):
        out.append(" ".join(str(x) for x in a))

    first = _pd_fetch_search_page(1)
    cols = [c.get("id") for c in (first.get("columns") or [])]
    p("COLUMNS:", cols)
    pages = int((first.get("pagination") or {}).get("pages") or 1)
    p("PAGES:", pages)
    all_pages = [first]
    if pages > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            all_pages += list(ex.map(_pd_fetch_search_page, range(2, pages + 1)))

    i_email = cols.index("person_email")
    rows = []
    for d in all_pages:
        for e in (d.get("entries") or []):
            if isinstance(e, list) and len(e) > i_email and e[i_email]:
                rows.append([str(x) if x is not None else "" for x in e])

    emails = sorted({r[i_email].strip().lower() for r in rows if "@" in r[i_email]})
    domains = collections.Counter(e.split("@", 1)[1] for e in emails)
    corp = {d: c for d, c in domains.items() if d not in _PD_ANALYZE_FREEMAIL}
    free_ct = sum(c for d, c in domains.items() if d in _PD_ANALYZE_FREEMAIL)

    p("TOTAL ROWS:", len(rows), "| UNIQUE EMAILS:", len(emails))
    p("FREEMAIL EMAILS:", free_ct, "| CORPORATE EMAILS:", len(emails) - free_ct)
    p("UNIQUE CORPORATE DOMAINS:", len(corp))
    multi = {d: c for d, c in corp.items() if c >= 2}
    p("CORPORATE DOMAINS WITH 2+ PEOPLE:", len(multi))
    p("TOP 30 DOMAINS BY HEADCOUNT:")
    for d, c in sorted(corp.items(), key=lambda x: -x[1])[:30]:
        p("  %4d  %s" % (c, d))
    for j, cid in enumerate(cols):
        if cid in ("person_email", "person_first_name", "person_id"):
            continue
        vals = collections.Counter(r[j] for r in rows if j < len(r) and r[j])
        if 0 < len(vals) <= 40:
            p("BREAKDOWN of column '%s':" % cid)
            for v, c in vals.most_common(15):
                p("  %4d  %s" % (c, v))

    return "\n".join(out)


PARTNER_DESK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="robots" content="noindex, nofollow">
<title>Partner Desk — Gracia Group</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap">
<style>
:root{
  box-sizing:border-box;
  padding-top:env(safe-area-inset-top,0px);
  padding-bottom:env(safe-area-inset-bottom,0px);
  --paper:#FBFBF8;
  --ink:#1C2126;
  --muted:#5C6670;
  --ledger:#1F5D45;
  --ledger-soft:#EDF3EE;
  --hairline:#D8DCD4;
  --tint:#F3F4F0;
  --warn:#8A5A16;
}
*,*::before,*::after{box-sizing:inherit}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
html,body{margin:0;padding:0}
body{
  background:var(--paper);
  color:var(--ink);
  font-family:"Source Serif 4",Georgia,"Times New Roman",serif;
  font-size:17px;
  line-height:1.65;
  -webkit-font-smoothing:antialiased;
}
.sheet{max-width:660px;margin:0 auto;padding:3.5rem 1.25rem 5rem}
.letterhead{
  display:flex;justify-content:space-between;align-items:baseline;gap:1rem;
  border-bottom:2px solid var(--ink);
  padding-bottom:.6rem;margin-bottom:2.75rem;
}
.letterhead .firm{font-weight:600;font-size:1.02rem;letter-spacing:.01em}
.letterhead .via{font-size:.85rem;color:var(--muted);text-align:right}
h1{
  font-size:1.85rem;line-height:1.25;font-weight:600;
  margin:0 0 1.1rem;letter-spacing:-.01em;
}
.lede{font-size:1.1rem;line-height:1.6;margin:0 0 .9rem}
p{margin:0 0 .9rem}
h2{
  font-size:1.02rem;font-weight:600;margin:2.75rem 0 .8rem;
  padding-top:1.4rem;border-top:1px solid var(--hairline);
}
a{color:var(--ledger);text-underline-offset:3px}
.muted{color:var(--muted)}
.small{font-size:.9rem}
.termwrap{overflow-x:auto;margin:1.4rem 0 .4rem}
table.terms{
  width:100%;border-collapse:collapse;font-size:.95rem;line-height:1.45;
  min-width:560px;
}
.terms caption{
  caption-side:top;text-align:left;font-style:italic;color:var(--muted);
  font-size:.9rem;padding-bottom:.5rem;
}
.terms th,.terms td{
  border:1px solid var(--hairline);
  padding:.6rem .75rem;vertical-align:top;text-align:left;
}
.terms thead th{background:var(--tint);font-weight:600}
.terms thead th.tier{width:36%}
.terms td:first-child{color:var(--muted);width:18%}
.terms .num{font-weight:600;font-variant-numeric:tabular-nums}
.terms .pick{background:var(--ledger-soft)}
.terms .pick .num{color:var(--ledger)}
ul.plain{margin:.4rem 0 .9rem;padding-left:1.2rem}
ul.plain li{margin-bottom:.55rem}
ol.steps{margin:1rem 0 0;padding-left:1.4rem}
ol.steps li{margin-bottom:.85rem;padding-left:.35rem}
ol.steps li::marker{font-weight:600;color:var(--ledger)}
.choices{margin:1.2rem 0 0}
.choice{
  display:block;border:1px solid var(--hairline);
  padding:.9rem 1rem;margin-bottom:.7rem;cursor:pointer;
  background:var(--paper);
}
.choice:hover{background:var(--tint)}
.choice input{margin-right:.6rem;accent-color:var(--ledger)}
.choice.selected{border-color:var(--ledger);background:var(--ledger-soft)}
.choice strong{font-weight:600}
button.pd-btn{
  display:inline-block;background:var(--ledger);color:#fff;border:none;
  padding:.6rem 1.2rem;font-weight:600;font-size:.98rem;cursor:pointer;
  font-family:inherit;
}
button.pd-btn:disabled{background:var(--hairline);color:var(--muted);cursor:default}
button.pd-btn:focus-visible{outline:3px solid var(--ink);outline-offset:2px}
a.pd-mail{
  display:inline-block;background:var(--ledger);color:#fff;
  padding:.6rem 1.2rem;text-decoration:none;font-weight:600;font-size:.98rem;
}
.reveal{display:none;margin-top:1.6rem}
.reveal.open{display:block}
.checkbox-panel{
  border:1px solid var(--ink);padding:1.2rem 1.25rem;margin-top:1rem;
}
.checkbox-panel input[type=email]{
  font-family:inherit;font-size:1rem;padding:.55rem .7rem;
  border:1px solid var(--hairline);width:100%;max-width:340px;
  background:var(--paper);color:var(--ink);
}
.pd-form label.f{display:block;margin:.8rem 0 .25rem;font-weight:600}
.pd-form input[type=text],.pd-form input[type=email],.pd-form textarea{
  font-family:inherit;font-size:1rem;padding:.55rem .7rem;
  border:1px solid var(--hairline);width:100%;max-width:420px;
  background:var(--paper);color:var(--ink);box-sizing:border-box;
}
.pd-form textarea{min-height:5rem;max-width:100%}
.pd-form .pd-btn{margin-top:1rem}
.pd-thumb{display:block;width:200px;max-width:100%;margin-top:.6rem;border:1px solid #d9d6cf;border-radius:6px;cursor:zoom-in;box-shadow:0 1px 3px rgba(0,0,0,.08)}
#pd-zoom{display:none;position:fixed;inset:0;z-index:1000;background:rgba(0,0,0,.8);align-items:center;justify-content:center;cursor:zoom-out}
#pd-zoom.open{display:flex}
#pd-zoom img{max-width:92vw;max-height:92vh;object-fit:contain}
.sheet[data-role="cb"] .ff-only,.sheet[data-role="ff"] .cb-only{display:none}
.pd-role{display:flex;flex-wrap:wrap;gap:.5rem;margin:.2rem 0 1.4rem}
.pd-role label{cursor:pointer}
.pd-role input{position:absolute;opacity:0;width:1px;height:1px}
.pd-role span{display:inline-block;border:1px solid var(--hairline);border-radius:999px;padding:.45rem 1rem;background:var(--paper);font-size:.95rem}
.pd-role label:hover span{background:var(--tint)}
.pd-role input:checked + span{border-color:var(--ledger);background:var(--ledger-soft);color:var(--ledger);font-weight:600}
.pd-role input:focus-visible + span{outline:3px solid var(--ink);outline-offset:2px}
.pd-thanks{border:2px solid var(--ledger);background:var(--ledger-soft);padding:1.2rem 1.25rem;margin:1.2rem 0 1.5rem}
.pd-result{margin-top:.8rem;font-weight:600;min-height:1.4em}
.pd-result.ok{color:var(--ledger)}
.pd-result.taken{color:#7A2E1D}
.pd-result.firm{color:var(--warn)}
footer{
  margin-top:3.25rem;padding-top:1rem;border-top:1px solid var(--hairline);
  font-size:.82rem;color:var(--muted);line-height:1.55;
}
footer p{margin:0 0 .55rem}
@media (max-width:520px){
  .sheet{padding-top:2.25rem}
  h1{font-size:1.5rem}
  .letterhead{flex-direction:column;gap:.15rem}
  .letterhead .via{text-align:left}
}
@media (prefers-reduced-motion: reduce){
  *{transition:none!important;animation:none!important}
}
</style>
</head>
<body>
<div class="sheet" id="pd-sheet" data-role="cb">

  <div class="letterhead">
    <div class="firm">Gracia Group</div>
    <div class="via">Chad Gracia · Registered Representative, Rainmaker Securities, LLC</div>
  </div>
__PD_TOP__

  <h1>I stopped working with brokers and finders a few years ago. I'm opening the door again — for a few.</h1>

  <p>Standard co-broker and finder agreements protect you for one trade and a 12-month tail. After that, nothing on paper ties the client to you. I know, because I've lost clients to other brokers that way and never saw a follow-up payment.</p>

  <p>The terms below are built so that doesn't happen to you. On the Partner track, you're paid on every trade your client does with me for 24 months.</p>

  <div class="pd-role" role="radiogroup" aria-label="Which describes you?">
    <label><input type="radio" name="pd-role" value="cb" checked><span>Co-broker — FINRA-registered, with a CRD#</span></label>
    <label><input type="radio" name="pd-role" value="ff"><span>Foreign finder — not U.S.-registered, based outside the U.S., introducing non-U.S. clients</span></label>
  </div>

  <p class="lede">I've closed nearly $200M in secondary trades — almost none of it with co-brokers. Not because the relationships weren't valuable, but because the process didn't work: constant back-and-forth as terms shifted, wasted hours and miscommunication, and more than once discovering — after all that — that I was already in touch with the referred client. Delays and misinformation made closing deals almost impossible. This program is built to solve those problems.</p>

  <p class="ff-only">A note on how this works for finders: U.S. rules let a foreign finder make the introduction, and nothing more. Your client must also be based outside the U.S. — a non-U.S. individual or an entity domiciled abroad. Once you've introduced them, I handle the relationship and the trades, and you're paid on the same schedule as a co-broker.</p>

  <h2>The problem as I see it</h2>

  <p>You have buyers and sellers who want names I trade, and I rarely bring co-brokers my best inventory because my own book is deep enough to close it. When brokers do work together, the standard process burns time and breeds miscommunication — both of which kill deals. The traditional arrangement seems designed to minimize closed trades.</p>

  <h2 class="cb-only">The solution</h2>
  <h2 class="ff-only">Your fee statement</h2>

  <p class="ff-only">Finders receive a statement of fees earned on each client they introduce.</p>

  <p class="cb-only">To avoid miscommunication and close quickly: once we've signed an agreement, your client gets direct access to deal details and, often, the ability to ask the counterparty questions directly. No back-and-forth with me on pricing, fees, or ticket sizes — it's all at your client's fingertips.</p>

  <p class="cb-only">You also get a dashboard for your registered clients, showing where each one stands from onboarding paperwork (IQF) through every live trade — matched, introduced, LOI, transfer notice, SPA, wired. You're not asking me what happened; you're looking at it. And you're cc'd on all communications.</p>

  <h2>The two tracks</h2>

  <div class="termwrap">
  <table class="terms">
    <thead>
      <tr>
        <th scope="col"></th>
        <th scope="col" class="tier pick">Partner track</th>
        <th scope="col" class="tier">Referral track</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>In one line</td>
        <td class="pick"><span class="cb-only">We work together to close multiple deals with your client, and you're paid on all of them for two years.</span><span class="ff-only">You introduce your client once, and you're paid on their trades for two years.</span></td>
        <td><span class="cb-only">Your client sees only the trade under discussion, and I don't reach out to them otherwise during the tail.</span><span class="ff-only">You introduce your client for one trade, and you're paid on that trade.</span></td>
      </tr>
      <tr>
        <td>What your client sees</td>
        <td class="pick">My pages. Your client gets access to <a href="https://trades.graciagroup.com/" target="_blank" rel="noopener">my full trades page</a>: live indications, deal pages, and trade updates.__PD_IMG_PARTNER__</td>
        <td>My page for that one trade: a link only to its deal detail page, with no navigation or other buttons on top.<span class="cb-only"> You run the relationship.</span>__PD_IMG_REFERRAL__</td>
      </tr>
      <tr>
        <td>First trade</td>
        <td class="pick"><span class="num">50%</span> of my gross fee</td>
        <td><span class="num">33%</span> of my gross fee</td>
      </tr>
      <tr>
        <td>Follow-on trades</td>
        <td class="pick"><span class="num">50%</span> of the second trade, then <span class="num">33%</span> of every trade after — on any name in my book</td>
        <td>None — the referral covers one trade only; any additional trades would require a new Schedule A.</td>
      </tr>
      <tr>
        <td>Term</td>
        <td class="pick"><span class="num">24 months</span> from the introduction, hard end</td>
        <td><span class="num">12 months</span> from the introduction, hard end</td>
      </tr>
      <tr class="ff-only">
        <td>Eligible clients</td>
        <td colspan="2">Non-U.S. individuals and entities domiciled outside the U.S. Your client receives a written description of your fee and signs an acknowledgment, and their trade confirmation notes that a finder's fee is paid under our agreement.</td>
      </tr>
      <tr>
        <td>What counts</td>
        <td class="pick">Any trade initiated before the term ends — transfer notice, LOI, purchase agreement, or confirmed order — pays out even if it closes after.</td>
        <td>Same, for the trade we cover in the agreement. I don't communicate with your client about any other trades, and if they reach out to me about a different name, I send them back to you.</td>
      </tr>
      <tr class="cb-only">
        <td>You're kept in</td>
        <td class="pick">CC on all correspondence through the first two trades; after that, email updates on every new deal and status change — and the dashboard, always.</td>
        <td>CC on the trade, start to finish.</td>
      </tr>
      <tr class="ff-only">
        <td>Your role</td>
        <td colspan="2">Your role ends at the introduction. You won't be copied on correspondence or involved in the trades that follow; you'll receive a statement of each fee as it's earned.</td>
      </tr>
    </tbody>
  </table>
  </div>

  <h2>Why the accounting holds up</h2>

  <p>You've probably lost clients after an introduction because you couldn't see what happened past the first trade — I have too. Here it works differently:</p>

  <ul class="plain">
    <li><strong>Trades happen on my rails.</strong> Indications, introductions, orders, and closings all run through my platform, so there's no trade that can quietly happen off the books.</li>
    <li class="cb-only"><strong>You see the record.</strong> For each client you register: the introduction date, the term clock, and every trade — with your fee accrued against it.</li>
    <li class="ff-only"><strong>You see what you're owed.</strong> A statement of each fee as it's earned on the clients you introduced.</li>
    <li><strong>You're paid when I'm paid.</strong> Your share is due concurrently with my commission, wired under the <span class="cb-only">fee-sharing agreement</span><span class="ff-only">finder agreement</span>.</li>
    <li><strong>It's Rainmaker paper.</strong> Rainmaker Securities' standard fee-sharing agreement for co-brokers, or its finder agreement for foreign finders — the same contracts they use for every co-broke — not a side letter with me.</li>
  </ul>

  <h2>How it works</h2>

  <ol class="steps">
    <li><strong>Check the name.</strong> The availability check runs entirely in your browser, before you've signed anything or told me anything. I never see the name you check. Details at the bottom of this page.</li>
    <li>Sign Rainmaker's standard agreement, countersigned by our president, listing the clients you'd like covered.</li>
    <li><span class="cb-only">Introduce me to your client and I'll share the deal details with them (the deal terms should already be agreed). Once they confirm, I introduce you both to the counterparty. The clock starts when your client responds.</span><span class="ff-only">Introduce me to your client. Your client receives the fee disclosure to acknowledge. This is where your part ends: I share the deal details and handle everything from there. The clock starts when your client responds.</span></li>
    <li>Check your dashboard for the deal's status, your projected commission, and more.</li>
  </ol>

  <h2>Who this is for</h2>

  <p>Co-brokers and foreign finders I've invited. Registered representatives and FINRA-member broker-dealers sign a fee-sharing agreement; finders outside the U.S. sign a finder agreement with slightly different terms, to comply with U.S. regulations. The payments are the same either way; the difference is that a finder's role ends at the introduction.</p>

  <div class="checkbox-panel">
    <h2 style="margin-top:0;padding-top:0;border-top:none">Name check — nothing leaves your browser</h2>
    <p class="small">Type a client's email address. The check runs locally in this page against an encrypted copy of my list — open your browser's developer tools (Network tab) and verify for yourself: nothing is transmitted, nothing is recorded. If the email is already in my book, you'll see it here, I never know you looked, and the conversation stops there. If the person is new to me but I have existing relationships at their firm, you'll see that too, and we agree the scope before you register. Otherwise: available, yours to register.</p>
    <input type="email" id="pd-check-email" placeholder="client@example.com" autocomplete="off">
    <button class="pd-btn" id="pd-check-btn" style="margin-left:.4rem" disabled>Loading…</button>
    <div class="pd-result" id="pd-check-result"></div>
  </div>

  <h2>Which of these would you consider?</h2>

__PD_FORM__

  <footer>
    <p>This page is a summary for discussion with professional intermediaries and is not an offer to buy or sell securities, investment advice, or a solicitation directed at investors. All terms are subject to Rainmaker Securities, LLC review and to an executed fee-sharing or finder agreement, which governs in full. Fee sharing is available only where permitted by applicable law and FINRA rules, including registration requirements. Securities transactions are conducted through Rainmaker Securities, LLC, member FINRA/SIPC.</p>
    <p>Private link — please don't circulate.</p>
  </footer>

</div>
<div id="pd-zoom"><img alt=""></div>
<script>
(function(){
  var sheet = document.getElementById('pd-sheet');
  var roleField = document.getElementById('pd-role-field');
  var country = document.getElementById('pd-country');
  var radios = document.querySelectorAll('input[name=pd-role]');
  function setRole(r){
    r = (r === 'ff') ? 'ff' : 'cb';
    sheet.setAttribute('data-role', r);
    radios.forEach(function(x){ x.checked = (x.value === r); });
    if (roleField) roleField.value = r;
    if (country) country.required = (r === 'ff');
  }
  radios.forEach(function(x){ x.addEventListener('change', function(){ if (x.checked) setRole(x.value); }); });
  setRole(new URLSearchParams(location.search).get('role'));
})();
(function(){
  var zoom = document.getElementById('pd-zoom');
  var zimg = zoom.querySelector('img');
  document.querySelectorAll('.pd-thumb').forEach(function(t){
    t.addEventListener('click', function(){
      zimg.src = t.src; zimg.alt = t.alt;
      zoom.classList.add('open');
    });
  });
  zoom.addEventListener('click', function(){ zoom.classList.remove('open'); });
  document.addEventListener('keydown', function(e){ if (e.key === 'Escape') zoom.classList.remove('open'); });
})();
document.querySelectorAll('input[name=option]').forEach(function(r){
  r.addEventListener('change', function(){
    document.querySelectorAll('.choice').forEach(function(c){c.classList.remove('selected');});
    r.closest('.choice').classList.add('selected');
  });
});
(function(){
  var EMAILS = new Set();
  var DOMAINS = new Set();
  var SALT = 'gracia-partner-check-v1';
  var btn = document.getElementById('pd-check-btn');
  var out = document.getElementById('pd-check-result');
  var OFFLINE = 'The check is temporarily offline — email me the name instead.';
  fetch('?view=partner-desk&hashes=1').then(function(r){
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }).then(function(d){
    (d.emails || []).forEach(function(h){ EMAILS.add(h); });
    (d.domains || []).forEach(function(h){ DOMAINS.add(h); });
    if (EMAILS.size === 0) throw new Error('empty');
    btn.textContent = 'Check';
    btn.disabled = false;
  }).catch(function(){
    btn.textContent = 'Check';
    out.className = 'pd-result';
    out.textContent = OFFLINE;
  });
  async function pdHash(s){
    var data = new TextEncoder().encode(SALT + s);
    var buf = await crypto.subtle.digest('SHA-256', data);
    return Array.from(new Uint8Array(buf)).map(function(b){return b.toString(16).padStart(2,'0');}).join('').slice(0,16);
  }
  async function runCheck(){
    var input = document.getElementById('pd-check-email');
    var val = (input.value || '').trim();
    out.className = 'pd-result';
    if (!val || val.indexOf('@') < 0) { out.textContent = 'Enter a full email address.'; return; }
    if (EMAILS.size === 0) { out.textContent = OFFLINE; return; }
    if (!window.crypto || !crypto.subtle) { out.textContent = 'Your browser does not support the local check — email me the name instead.'; return; }
    var norm = val.trim().toLowerCase();
    var h = await pdHash(norm);
    if (EMAILS.has(h)) {
      out.textContent = 'Already in my book — the conversation stops there. I never know you looked.';
      out.className = 'pd-result taken';
    } else {
      var dh = await pdHash('d:' + norm.split('@')[1]);
      if (DOMAINS.has(dh)) {
        out.textContent = 'This person is new to me, but I have existing relationships at their firm. Email me before registering and we agree the scope up front.';
        out.className = 'pd-result firm';
      } else {
        out.textContent = 'Available — this one is yours to register. And like every check, the name never left your browser: I cannot see it, now or ever.';
        out.className = 'pd-result ok';
      }
    }
  }
  btn.addEventListener('click', runCheck);
  document.getElementById('pd-check-email').addEventListener('keydown', function(e){ if (e.key === 'Enter' && !btn.disabled) runCheck(); });
})();
</script>
</body>
</html>
"""


def _pd_thumb(filename, alt):
    """<img class=pd-thumb> with the file inlined as a data: URI, or '' (with
    a warning) if it can't be read — the page never fails over an image."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pd-img', filename)
        with open(path, 'rb') as f:
            data = base64.b64encode(f.read()).decode('ascii')
        return (f'<img class="pd-thumb" src="data:image/jpeg;base64,{data}" '
                f'alt="{html_mod.escape(alt, quote=True)}" loading="lazy">')
    except Exception as e:
        logger.warning(f"partner-desk thumbnail {filename} unavailable: {e}")
        return ''


PARTNER_DESK_HTML = (PARTNER_DESK_HTML
    .replace('__PD_IMG_PARTNER__', _pd_thumb('partner-trades.jpg', 'What the client sees: the full trades page'))
    .replace('__PD_IMG_REFERRAL__', _pd_thumb('referral-deal.jpg', 'What the client sees: a single deal detail page')))

PD_CHECKER_ENABLED = True  # False disables the Pipeline-backed name check (_partner_desk_hash_sets)
PD_REPLIES_KEY = 'partner-desk-replies.json'
PD_REPLY_TO = 'cgracia@rainmakersecurities.com'
PD_REPLY_FROM = 'agent@agent.graciagroup.com'
PD_OPTIONS = ('Partner track', 'Referral track', 'Neither')

PARTNER_DESK_FORM = """  <form class="pd-form" method="post" action="?view=partner-desk">
  <input type="hidden" name="action" value="reply">
  <input type="hidden" name="role" id="pd-role-field" value="cb">
  <div class="choices">
    <label class="choice"><input type="radio" name="option" value="Partner track" required><strong>Partner track</strong> — 50% of my fee on your client's first two trades, then 33% of every trade they do for the rest of the two years, on any name in my book.</label>
    <label class="choice"><input type="radio" name="option" value="Referral track"><strong>Referral track</strong> — 33% of my fee on the trade you introduce; your client sees only that trade, and I don't reach out to them during the 12-month tail.</label>
    <label class="choice"><input type="radio" name="option" value="Neither"><strong>Neither</strong> — understood; these two tracks are the only way I work with co-brokers now.</label>
  </div>
  <label class="f" for="pd-name">Name</label>
  <input type="text" id="pd-name" name="name" required autocomplete="name">
  <label class="f" for="pd-email">Email</label>
  <input type="email" id="pd-email" name="email" required autocomplete="email" value="__PD_EMAIL__">
  <label class="f" for="pd-firm">Firm</label>
  <input type="text" id="pd-firm" name="firm" required autocomplete="organization">
  <div class="cb-only">
  <label class="f" for="pd-crd">CRD# (optional)</label>
  <input type="text" id="pd-crd" name="crd" inputmode="numeric">
  </div>
  <div class="ff-only">
  <label class="f" for="pd-country">Country</label>
  <input type="text" id="pd-country" name="country" autocomplete="country-name">
  </div>
  <label class="f" for="pd-comment">Comment (optional)</label>
  <textarea id="pd-comment" name="comment"></textarea>
  <button class="pd-btn" type="submit">Send my answer</button>
  </form>"""

PARTNER_DESK_THANKS = """  <div class="pd-thanks"><p style="margin:0"><strong>Thank you — your answer was received.</strong> I'll be in touch shortly.</p></div>"""


def _pd_handle_reply(event):
    """Record a partner-desk form POST: append to S3, email via SES. Any
    failure is logged; the caller shows the thank-you regardless."""
    body = event.get('body') or ''
    if event.get('isBase64Encoded'):
        try:
            body = base64.b64decode(body).decode('utf-8')
        except Exception as e:
            logger.error(f"partner-desk reply body decode failed: {e}")
            body = ''
    form = {k: (v[0] if v else '').strip()[:4000]
            for k, v in urllib.parse.parse_qs(body, keep_blank_values=True).items()}
    http = (event.get('requestContext') or {}).get('http') or {}
    headers = event.get('headers') or {}
    reply = {
        'ts': datetime.now(timezone.utc).isoformat(),
        'name': form.get('name', ''),
        'email': form.get('email', ''),
        'firm': form.get('firm', ''),
        'option': form.get('option', ''),
        'comment': form.get('comment', ''),
        'role': 'ff' if form.get('role') == 'ff' else 'cb',
        'crd': form.get('crd', ''),
        'country': form.get('country', ''),
        'b': (event.get('queryStringParameters') or {}).get('b', ''),
        'ip': http.get('sourceIp') or (event.get('requestContext') or {}).get('identity', {}).get('sourceIp', ''),
        'user_agent': http.get('userAgent') or headers.get('user-agent') or headers.get('User-Agent') or '',
    }
    logger.info(f"partner-desk reply: {json.dumps(reply)}")
    try:
        s3 = boto3.client('s3')
        try:
            obj = s3.get_object(Bucket=AUCTIONS_BUCKET, Key=PD_REPLIES_KEY)
            replies = json.loads(obj['Body'].read().decode('utf-8'))
        except s3.exceptions.NoSuchKey:
            replies = []
        replies.append(reply)
        s3.put_object(Bucket=AUCTIONS_BUCKET, Key=PD_REPLIES_KEY,
                      Body=json.dumps(replies, indent=2).encode('utf-8'),
                      ContentType='application/json')
    except Exception as e:
        logger.error(f"partner-desk reply S3 write failed: {e}")
    pipeline_line = _pd_write_response(reply['email'], reply['option'])
    try:
        text = '\n'.join(f"{k}: {reply[k]}" for k in
                         ('name', 'email', 'firm', 'role', 'crd', 'country', 'option', 'comment', 'b', 'ts', 'ip', 'user_agent'))
        text += '\n' + pipeline_line
        msg = {'Source': PD_REPLY_FROM,
               'Destination': {'ToAddresses': [PD_REPLY_TO]},
               'Message': {'Subject': {'Data': f"Partner Desk reply: {reply['name'] or '(no name)'} — {reply['option'] or '(no option)'} ({'Foreign finder' if reply['role'] == 'ff' else 'Co-broker'})"},
                           'Body': {'Text': {'Data': text}}}}
        if '@' in reply['email']:
            msg['ReplyToAddresses'] = [reply['email']]
        boto3.client('ses', region_name='us-east-1').send_email(**msg)
    except Exception as e:
        logger.error(f"partner-desk reply SES send failed: {e}")


CF_PD_RESPONSE = 'custom_label_4011837'
PD_OPTION_MAP = {'Partner track': 7218527, 'Referral track': 7218525, 'Neither': 7218524}
PD_WRITABLE = {None, 7218524, 7218525, 7218527}  # never touch 7218523, 7218526, 7218528, 7218570, 7218529
PD_RESPONSE_LABELS = {
    7218523: 'Investor', 7218524: 'Not interested', 7218525: 'Referral – Interested',
    7218526: 'Referral – Registered', 7218527: 'Partner – Interested', 7218528: 'Partner – Registered',
    7218570: 'Referral – Client', 7218529: 'Revoked',
}
PD_ACCESS_KEY = 'partner-desk/access.json'


def _pd_label(v):
    return '(empty)' if v is None else f"{PD_RESPONSE_LABELS.get(v, v)} ({v})"


def _pd_api(method, path, payload=None):
    """Pipeline API v3 call with Bearer-JWT auth. Returns parsed JSON."""
    url = "https://api.pipelinecrm.com/api/v3" + path
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={'Accept': 'application/json', 'Content-Type': 'application/json',
                                          **_pipeline_auth_headers()})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode() or '{}')


def _pd_person_emails(p):
    out = set()
    for k, v in (p or {}).items():
        if 'email' not in str(k).lower():
            continue
        for item in (v if isinstance(v, list) else [v]):
            if isinstance(item, dict):
                item = item.get('address') or item.get('email') or item.get('value')
            if isinstance(item, str) and item.strip():
                out.add(item.strip().lower())
    return out


def _pd_cf_option(person, key):
    v = ((person or {}).get('custom_fields') or {}).get(key)
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        v = v.get('option_id') or v.get('id') or v.get('value')
    try:
        return int(v) if v not in (None, '') else None
    except (TypeError, ValueError):
        return None


PD_ACCESS_CACHE_SECS = 15 * 60
_PD_ACCESS_EMAIL_CACHE = {'ts': 0.0, 'index': {}}


def _pd_access_email_index():
    """{email: {person ids}} from the small partner-desk/access.json, cached 15 min.
    Never reads people.json (too large for this Lambda). Unreadable → {} (not cached)."""
    now = time.time()
    if _PD_ACCESS_EMAIL_CACHE['ts'] and now - _PD_ACCESS_EMAIL_CACHE['ts'] < PD_ACCESS_CACHE_SECS:
        return _PD_ACCESS_EMAIL_CACHE['index']
    try:
        obj = boto3.client('s3').get_object(Bucket=AUCTIONS_BUCKET, Key=PD_ACCESS_KEY)
        people = json.loads(obj['Body'].read()).get('people') or {}
    except Exception as e:
        logger.warning(f"partner-desk access.json unavailable for lookup: {e}")
        return {}
    index = {}
    for pid, entry in people.items():
        if not str(pid).isdigit() or not isinstance(entry, dict):
            continue
        for em in entry.get('emails') or []:
            em = str(em).strip().lower()
            if em:
                index.setdefault(em, set()).add(int(pid))
    _PD_ACCESS_EMAIL_CACHE.update(ts=now, index=index)
    return index


def _pd_match_ids(email):
    """Pipeline person ids for email: live conditions[email] search ∪ access.json emails."""
    ids = set()
    data = _pd_api('GET', '/people.json?conditions[email]=' + urllib.parse.quote(email) + '&per_page=10')
    for p in (data.get('entries') or []):
        if p.get('id') is not None and email in _pd_person_emails(p):
            ids.add(int(p['id']))
    ids |= _pd_access_email_index().get(email, set())
    return sorted(ids)


def _pd_access_set(s3, pid, pd, email):
    try:
        obj = s3.get_object(Bucket=AUCTIONS_BUCKET, Key=PD_ACCESS_KEY)
        doc = json.loads(obj['Body'].read())
    except Exception as e:
        logger.error(f"partner-desk access.json read failed; not updating: {e}")
        return
    people = doc.setdefault('people', {})
    entry = people.get(str(pid))
    if entry is None:
        people[str(pid)] = {'tt': None, 'pd': pd, 'intermediary': False, 'buying': [], 'emails': [email]}
    else:
        entry['pd'] = pd
    s3.put_object(Bucket=AUCTIONS_BUCKET, Key=PD_ACCESS_KEY,
                  Body=json.dumps(doc, ensure_ascii=False).encode('utf-8'),
                  ContentType='application/json')


def _pd_plan_response(email, option, apply=False):
    """Lookup + WRITABLE rule for one reply. Returns a row dict; never raises."""
    email = (email or '').strip().lower()
    row = {'email': email, 'option': option, 'pid': None, 'name': '', 'current': None,
           'target': PD_OPTION_MAP.get(option), 'action': '', 'wrote': False}
    try:
        if row['target'] is None:
            row['action'] = f"skipped: unknown option {option!r}"
            return row
        ids = _pd_match_ids(email)
        if len(ids) != 1:
            row['action'] = f"skipped: no unique match ({len(ids)} found)"
            return row
        pid = row['pid'] = ids[0]
        person = _pd_api('GET', f'/people/{pid}.json')
        row['name'] = ' '.join(x for x in (person.get('first_name'), person.get('last_name')) if x)
        cur = row['current'] = _pd_cf_option(person, CF_PD_RESPONSE)
        if cur not in PD_WRITABLE:
            row['action'] = f"skipped: protected value {_pd_label(cur)}"
            return row
        if cur == row['target']:
            row['action'] = f"skipped: already {_pd_label(cur)}"
            return row
        if not apply:
            row['action'] = f"would write {_pd_label(cur)} → {_pd_label(row['target'])}"
            return row
        _pd_api('PUT', f'/people/{pid}.json', {'person': {'custom_fields': {CF_PD_RESPONSE: row['target']}}})
        row['wrote'] = True
        row['action'] = f"wrote {_pd_label(cur)} → {_pd_label(row['target'])}"
        try:
            _pd_access_set(boto3.client('s3'), pid, row['target'], email)
        except Exception as e:
            logger.error(f"partner-desk access.json update failed pid={pid}: {e}")
    except Exception as e:
        logger.error(f"partner-desk Pipeline write failed email={email}: {e}")
        row['action'] = f"error: {type(e).__name__}: {e}"
    return row


PD_WRITE_BUDGET_SECS = 12


def _pd_write_response(email, option):
    """Write the reply's option to Partner Desk Response when allowed. Returns the
    'Pipeline: ...' status line for the reply email. Never raises, and gives up
    waiting after PD_WRITE_BUDGET_SECS so the email and thank-you still go out."""
    import concurrent.futures
    ex = None
    try:
        ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_pd_plan_response, email, option, True)
        return 'Pipeline: ' + fut.result(timeout=PD_WRITE_BUDGET_SECS)['action']
    except concurrent.futures.TimeoutError:
        logger.error(f"partner-desk Pipeline write timed out email={email}")
        return f"Pipeline: timed out after {PD_WRITE_BUDGET_SECS}s — check this person manually"
    except Exception as e:
        return f"Pipeline: error: {e}"
    finally:
        if ex is not None:
            ex.shutdown(wait=False)


PD_BACKFILL_BUDGET_SECS = 20
PD_BACKFILL_WORKERS = 6


def _pd_backfill_page(apply):
    import concurrent.futures
    deadline = time.time() + PD_BACKFILL_BUDGET_SECS
    try:
        obj = boto3.client('s3').get_object(Bucket=AUCTIONS_BUCKET, Key=PD_REPLIES_KEY)
        replies = json.loads(obj['Body'].read().decode('utf-8'))
    except Exception as e:
        replies, err = [], f"{type(e).__name__}: {e}"
    else:
        err = ''
    latest = {}
    for r in replies if isinstance(replies, list) else []:
        em = str(r.get('email') or '').strip().lower()
        if '@' not in em:
            continue
        if em not in latest or str(r.get('ts') or '') >= str(latest[em].get('ts') or ''):
            latest[em] = r
    emails = sorted(latest)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=PD_BACKFILL_WORKERS)
    futs = {em: ex.submit(_pd_plan_response, em, latest[em].get('option', ''), apply) for em in emails}
    concurrent.futures.wait(list(futs.values()), timeout=max(0.0, deadline - time.time()))
    ex.shutdown(wait=False, cancel_futures=True)
    rows = []
    for em in emails:
        f = futs[em]
        if f.done() and not f.cancelled():
            rows.append(f.result())
        else:
            rows.append({'email': em, 'option': latest[em].get('option', ''), 'pid': None, 'name': '',
                         'current': None, 'target': None, 'action': 'not processed — reload to continue',
                         'wrote': False})
    esc = html_mod.escape
    trs = ''.join(
        '<tr>' + ''.join(f'<td>{esc(str(v))}</td>' for v in (
            r['email'], latest[r['email']].get('name', ''), r['option'], r['pid'] or '',
            _pd_label(r['current']) if r['pid'] else '', r['action'])) + '</tr>'
        for r in rows)
    n_write = sum(1 for r in rows if r['wrote'] or r['action'].startswith('would write'))
    head = ('APPLIED — ' + str(sum(r['wrote'] for r in rows)) + ' written' if apply
            else 'DRY RUN — nothing written; ' + str(n_write) + ' would be written. Add &amp;apply=1 to write.')
    return {'statusCode': 200, 'headers': {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store'},
            'body': ('<!doctype html><html><head><meta charset="utf-8"><title>Partner Desk backfill</title>'
                     '<style>body{font-family:sans-serif;padding:24px}td,th{border:1px solid #ddd;padding:4px 8px;'
                     'font-size:13px;text-align:left}table{border-collapse:collapse}</style></head><body>'
                     f'<h1>Partner Desk backfill</h1><p>{head}</p>'
                     + (f'<p style="color:#b91c1c">Replies file unreadable: {esc(err)}</p>' if err else '')
                     + f'<p>{len(rows)} unique emails (latest reply each).</p>'
                     '<table><tr><th>Email</th><th>Name</th><th>Option</th><th>Person ID</th>'
                     '<th>Current value</th><th>' + ('Result' if apply else 'Planned action') + '</th></tr>'
                     + trs + '</table></body></html>')}



def _live_auctions_for_nav():
    """[(auction_id, auction_dict), ...] for every open auction, read fresh
    from S3 each request. Open means no close_date, or a close_date of
    today or later (same rule as CRMDealDetails.live_auction_for_deal).
    Any read/parse failure returns [] so the nav's Auctions tab just
    doesn't render rather than breaking the page."""
    try:
        s3 = boto3.client('s3')
        obj = s3.get_object(Bucket=AUCTIONS_BUCKET, Key=AUCTIONS_KEY)
        data = json.loads(obj['Body'].read())
        auctions = data.get('auctions') or {}
        today = datetime.now().strftime('%Y-%m-%d')
        live = []
        for aid, auc in auctions.items():
            close_date = (auc.get('close_date') or '').strip()
            if not close_date or close_date >= today:
                live.append((aid, auc))
        return live
    except Exception as e:
        logger.warning(f"Auctions nav tab: auctions.json load failed (non-fatal): {e}")
        return []


def _nav_login_url(dest):
    """Cognito hosted-UI login URL carrying `dest` (bare, no token) as
    base64url state, so the code-exchange leg lands there with a fresh sso
    token appended once the visitor signs in."""
    state = base64.urlsafe_b64encode(dest.encode()).decode().rstrip('=')
    return (
        "https://us-east-1dsttcaqx7.auth.us-east-1.amazoncognito.com/login"
        f"?client_id={COGNITO_CLIENT_ID}&response_type=code&scope=openid+email"
        f"&redirect_uri={COGNITO_REDIRECT_URI}"
        f"&state={urllib.parse.quote(state, safe='')}"
    )


def _render_top_nav(event, is_admin=False, active=None):
    """The shared client-facing top nav: brand, tabs (Indications, Portfolio
    & Watchlist, Demand Board, Auctions when at least one is live,
    My Dashboard for eligible tenants), and the account control on the
    right. Any failure building an optional tab must not break the rest
    of the nav or the page. `active` names the tab for the current page
    ('indications' is the only one trades renders); it gets .nav-tab-active
    and aria-current="page"."""
    email = _read_identity_email(event)

    # Portfolio & Watchlist: admin identity wins outright, same rule the old
    # standalone button used — an admin already holds a year-long session on
    # the desk domain, so a plain link works regardless of gg_id.
    if is_admin:
        portfolio_href = DESK_URL + "/?view=admin"
    elif email:
        pw_token = _make_handoff_token(email)
        portfolio_href = f"{DESK_URL}/?sso={urllib.parse.quote(pw_token, safe='')}"
    else:
        portfolio_href = _nav_login_url(DESK_URL + "/")

    # Demand Board: same auth-aware link pattern as Portfolio & Watchlist above,
    # just a different destination.
    if is_admin:
        demand_href = DESK_URL + "/?view=demand"
    elif email:
        demand_token = _make_handoff_token(email)
        demand_href = f"{DESK_URL}/?view=demand&sso={urllib.parse.quote(demand_token, safe='')}"
    else:
        demand_href = _nav_login_url(DESK_URL + "/?view=demand")

    auctions_tab = ""
    try:
        live = _live_auctions_for_nav()
        if live and is_admin:
            auc_dest = f"{DESK_URL}/?view=auctions"
            if email:
                auc_token = _make_handoff_token(email)
                auc_sep = '&' if '?' in auc_dest else '?'
                auc_href = f"{auc_dest}{auc_sep}sso={urllib.parse.quote(auc_token, safe='')}"
            else:
                auc_href = _nav_login_url(auc_dest)
            auctions_tab = (
                f'<a href="{auc_href}" class="nav-tab">'
                f'Auctions ({len(live)})</a>'
            )
    except Exception as e:
        logger.warning(f"Auctions nav tab failed (non-fatal): {e}")
        auctions_tab = ""

    dashboard_tab = ""
    try:
        if email and email.strip().lower() in _syndicate_eligible_emails():
            dash_token = _make_handoff_token(email)
            dash_href = f"{SELLER_DASH_URL}&sso={urllib.parse.quote(dash_token, safe='')}"
            dashboard_tab = f'<a href="{dash_href}" class="nav-tab">My Dashboard</a>'
    except Exception as e:
        logger.warning(f"My Dashboard nav tab failed (non-fatal): {e}")
        dashboard_tab = ""

    # Add order: auth-aware link to the desk's New Order page, same handoff
    # pattern as the desk tabs above. Never carries the admin key.
    add_order_dest = DESK_URL + "/update/?action=new"
    if email:
        ao_token = _make_handoff_token(email)
        add_order_href = f"{add_order_dest}&sso={urllib.parse.quote(ao_token, safe='')}"
    else:
        add_order_href = _nav_login_url(add_order_dest)
    add_order_html = (
        f'<a href="{html_mod.escape(add_order_href, quote=True)}" class="nav-tab nav-addorder" '
        'title="Post a buy or sell order">+ Add order</a>'
    )

    if email:
        safe_email = html_mod.escape(email, quote=True)
        account_html = (
            '<div class="navacct" tabindex="0">'
            '<span class="navacct-trigger">My Account &#9662;</span>'
            '<div class="navacct-menu">'
            f'<div class="navacct-item navacct-static">Signed in as {safe_email}</div>'
            '<a class="navacct-item" href="https://desk.graciagroup.com/?view=profile">Profile</a>'
            '<a class="navacct-item" href="https://trades.graciagroup.com/?signout=1">Sign out</a>'
            '</div></div>'
        )
    else:
        cur_path = (event.get('rawPath')
                    or (event.get('requestContext') or {}).get('http', {}).get('path') or '/')
        cur_qs = event.get('rawQueryString') or ''
        cur_url = COGNITO_REDIRECT_URI + cur_path + (('?' + cur_qs) if cur_qs else '')
        account_html = f'<a href="{_nav_login_url(cur_url)}" class="btn nav-signin">Sign In</a>'

    # Deal quick-switcher trigger, shown to every visitor (Cmd/Ctrl+K also
    # opens it — see the deal-switcher script). Admins search the admin
    # index; everyone else the public one.
    deal_switcher_btn = (
        '<button type="button" id="dealSwitcherBtn" class="nav-icon-btn" '
        'title="Switch deal (Ctrl+K)" aria-label="Switch deal">'
        '<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true" focusable="false">'
        '<circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.4"></circle>'
        '<line x1="9.8" y1="9.8" x2="14" y2="14" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"></line>'
        '</svg></button>'
        )

    return (
        '<nav class="topnav">'
        '<a href="https://www.graciagroup.com" class="nav-brand">Gracia Group</a>'
        '<div class="nav-tabs">'
        + ('<a href="https://trades.graciagroup.com/" class="nav-tab nav-tab-active" aria-current="page">Indications</a>'
           if active == 'indications' else
           '<a href="https://trades.graciagroup.com/" class="nav-tab">Indications</a>')
        + f'<a href="{portfolio_href}" class="nav-tab">Portfolio &amp; Watchlist</a>'
        f'<a href="{demand_href}" class="nav-tab">Demand Board</a>'
        + auctions_tab
        + dashboard_tab
        + '<a href="https://desk.graciagroup.com/faq" class="nav-tab" target="_blank" rel="noopener">FAQ</a>'
        + '</div>'
        + deal_switcher_btn
        + add_order_html
        + account_html
        + '</nav>'
    )


def _render_deal_switcher_modal(is_admin=False):
    """Global 'Switch Deal' quick-switcher: modal markup plus its script,
    rendered for every visitor. Admins fetch /?view=admin-deal-index; everyone
    else /?view=public-deal-index (grid-visible deals and fields only). The
    index is fetched once per page load and cached in memory; all filtering
    after that is client-side. Reuses
    copyTextToClipboard/COPY_ICON_SVG/CHECK_ICON_SVG, which are declared
    earlier in the page's own <script> block."""
    return '''
        <div id="dealSwitcherModal" class="deal-switcher-overlay">
            <div class="deal-switcher-box">
                <input type="text" id="dealSwitcherInput" class="deal-switcher-input" placeholder="Search a company&hellip;" autocomplete="off" spellcheck="false">
                <div id="dealSwitcherResults" class="deal-switcher-results"></div>
            </div>
        </div>
        <script>
        (function () {
            var cache = null;
            var modal = document.getElementById('dealSwitcherModal');
            var input = document.getElementById('dealSwitcherInput');
            var results = document.getElementById('dealSwitcherResults');
            var btn = document.getElementById('dealSwitcherBtn');
            var rows = [];
            var idx = -1;

            function fmtSize(v) {
                if (v === null || v === undefined || v === '') return '';
                var n = Number(v);
                if (!isFinite(n)) return '';
                if (n >= 1000000) {
                    var m = Math.round((n / 1000000) * 10) / 10;
                    return '$' + (m % 1 === 0 ? m.toFixed(0) : m) + 'M';
                }
                if (n >= 1000) return '$' + Math.round(n / 1000) + 'K';
                return '$' + Math.round(n);
            }
            function fmtRange(lo, hi) {
                var a = fmtSize(lo), b = fmtSize(hi);
                if (a && b) return a === b ? a : (a + '\\u2013' + b);
                return a || b || '';
            }
            function esc(s) {
                return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, function (c) {
                    return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
                });
            }
            function renderRows(list) {
                rows = list;
                idx = list.length ? 0 : -1;
                if (!list.length) {
                    results.innerHTML = '<div class="deal-switcher-empty">No matching deals.</div>';
                    return;
                }
                results.innerHTML = list.map(function (d, i) {
                    var label = d.status !== undefined
                        ? esc(d.company) + ' &middot; ' + esc(d.side) + ' ' + esc(fmtRange(d.size_min, d.size_max)) + ' &middot; ' + esc(d.status)
                        : [d.company, d.side, d.net,
                           d.min_size && d.max_size && d.min_size !== d.max_size ? d.min_size + '\\u2013' + d.max_size : (d.min_size || d.max_size)
                          ].filter(Boolean).map(esc).join(' &middot; ');
                    return '<div class="deal-switcher-row' + (i === 0 ? ' active' : '') + '" data-idx="' + i + '" data-id="' + esc(d.id) + '">' +
                        '<span class="deal-switcher-label">' + label + '</span>' +
                        '<button type="button" class="deal-switcher-copy" data-id="' + esc(d.id) + '" title="Copy link" aria-label="Copy link">' + COPY_ICON_SVG + '</button>' +
                        '</div>';
                }).join('');
            }
            function setActive(newIdx) {
                var rowEls = results.querySelectorAll('.deal-switcher-row');
                if (!rowEls.length) return;
                idx = Math.max(0, Math.min(newIdx, rowEls.length - 1));
                rowEls.forEach(function (el, i) {
                    el.classList.toggle('active', i === idx);
                });
                rowEls[idx].scrollIntoView({block: 'nearest'});
            }
            function applyFilter() {
                var q = input.value.trim().toLowerCase();
                var list = !cache ? [] : (!q ? cache : cache.filter(function (d) {
                    return (d.company || '').toLowerCase().indexOf(q) !== -1;
                }));
                renderRows(list);
            }
            function goToDeal(id) {
                window.location.href = 'https://trades.graciagroup.com/deal/' + encodeURIComponent(id);
            }
            function openModal() {
                modal.classList.add('show');
                input.value = '';
                results.innerHTML = '';
                setTimeout(function () { input.focus(); }, 0);
                if (cache) {
                    renderRows(cache);
                    return;
                }
                results.innerHTML = '<div class="deal-switcher-empty">Loading&hellip;</div>';
                fetch('/?view=__DEAL_INDEX_VIEW__', {credentials: 'same-origin'})
                    .then(function (r) { if (!r.ok) throw new Error('bad status'); return r.json(); })
                    .then(function (data) {
                        cache = (data || []).slice().sort(function (a, b) {
                            return new Date(b.updated || 0) - new Date(a.updated || 0);
                        });
                        renderRows(cache);
                    })
                    .catch(function () {
                        results.innerHTML = '<div class="deal-switcher-empty">Failed to load deals.</div>';
                    });
            }
            function closeModal() {
                modal.classList.remove('show');
            }

            if (btn) btn.addEventListener('click', openModal);
            document.addEventListener('keydown', function (e) {
                if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
                    e.preventDefault();
                    openModal();
                    return;
                }
                if (!modal.classList.contains('show')) return;
                if (e.key === 'Escape') {
                    closeModal();
                } else if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setActive(idx + 1);
                } else if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    setActive(idx - 1);
                } else if (e.key === 'Enter') {
                    e.preventDefault();
                    if (idx >= 0 && rows[idx]) goToDeal(rows[idx].id);
                }
            });
            input.addEventListener('input', applyFilter);
            modal.addEventListener('click', function (e) {
                if (e.target === modal) closeModal();
            });
            results.addEventListener('click', function (e) {
                var copyBtn = e.target.closest ? e.target.closest('.deal-switcher-copy') : null;
                if (copyBtn) {
                    e.stopPropagation();
                    var id = copyBtn.getAttribute('data-id');
                    copyTextToClipboard('https://trades.graciagroup.com/deal/' + id).then(function () {
                        copyBtn.innerHTML = CHECK_ICON_SVG;
                        copyBtn.title = 'Copied';
                        clearTimeout(copyBtn._copyTimer);
                        copyBtn._copyTimer = setTimeout(function () {
                            copyBtn.innerHTML = COPY_ICON_SVG;
                            copyBtn.title = 'Copy link';
                        }, 1200);
                    });
                    return;
                }
                var row = e.target.closest ? e.target.closest('.deal-switcher-row') : null;
                if (row) goToDeal(row.getAttribute('data-id'));
            });
            results.addEventListener('mousemove', function (e) {
                var row = e.target.closest ? e.target.closest('.deal-switcher-row') : null;
                if (!row) return;
                setActive(parseInt(row.getAttribute('data-idx'), 10));
            });
        })();
        </script>
    '''.replace('__DEAL_INDEX_VIEW__', 'admin-deal-index' if is_admin else 'public-deal-index')


_PUBLIC_DEAL_INDEX_CACHE = {'ts': 0.0, 'rows': []}


def _get_http_method(event):
    """Resolve the HTTP method from a Lambda Function URL or API Gateway event."""
    rc = event.get('requestContext') or {}
    http = rc.get('http') or {}
    if http.get('method'):
        return http['method']
    if event.get('httpMethod'):
        return event['httpMethod']
    return 'GET'


def _load_deals_from_s3():
    """Read pipeline_deals.json from S3 and return the parsed list."""
    s3 = boto3.client('s3')
    response = s3.get_object(Bucket='pipeline-public-deal-data', Key='pipeline_deals.json')
    return json.loads(response['Body'].read().decode('utf-8'))


# "Unconfirmed" badge. pipeline_deals.json rows lack the needed fields, so
# they are looked up by deal id in the raw Pipeline snapshot
# full-pipeline-cache/deals.json. Threshold = REFRESH_FIELD days if set
# (0 = never Unconfirmed), else 30 days for Seller Role "GP — syndicating new
# allocation", else 60. Effective date = newer of LAST_CONFIRMED_FIELD and the
# UTC date of the deal's updated_at (any Pipeline edit counts as confirmation).
# Restore exception: if the deal's latest stale-deal-scanner log entry
# (full-pipeline-cache/obsolete-review/log.json) is "restored", updated_at
# counts only when > 15 min after that entry's "at". Unconfirmed when there is
# no effective date or it is older than the threshold. Hold-stage deals and
# deals missing from deals.json are never Unconfirmed. Must stay identical to
# CRMDealDetails unconfirmed_status().
LAST_CONFIRMED_FIELD = "custom_label_4012491"   # YYYY/MM/DD
REFRESH_FIELD = "custom_label_3994687"
SELLER_ROLE_FIELD = "custom_label_3938748"
SR_NEW_ALLOCATION_ID = 7020357
HOLD_STAGE_ID = 2094373
_PIPELINE_UPDATED_CACHE = {'ts': 0.0, 'map': {}}
RESTORE_LOG_KEY = 'obsolete-review/log.json'   # written by stale-deal-scanner
RESTORE_GRACE_MINUTES = 15
EST_VAL_FIELD = "custom_label_4009563"   # Est. Valuation, stored in billions; 0 = unknown


def est_val_billions(v):
    """EST_VAL_FIELD value -> float billions if > 0, else None (blank, 0 = unknown, junk)."""
    try:
        f = float(str(v).replace(',', '').replace('$', '').strip())
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def est_val_cell_html(est_val):
    """Grid price-cell text for a deal with no price but an Est. Valuation (billions)."""
    if not est_val:
        return ''
    return ('<span class="est-val" title="Estimated valuation (no price yet)" '
            'style="color:#6b7280;font-style:italic;white-space:nowrap;">'
            f'Est. ~${est_val:.1f}B</span>')


def _cf_scalar(cf, field):
    v = (cf or {}).get(field)
    if isinstance(v, list):
        v = v[0] if v else None
    return v


def _cf_int(cf, field):
    v = _cf_scalar(cf, field)
    if v in (None, ''):
        return None
    try:
        return int(float(str(v)))
    except (TypeError, ValueError):
        return None


def _parse_confirmed_date(v):
    """LAST_CONFIRMED_FIELD value (YYYY/MM/DD, also YYYY-MM-DD) -> aware UTC datetime, else None."""
    s = str(v or '').strip()[:10].replace('-', '/')
    try:
        return datetime.strptime(s, '%Y/%m/%d').replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_updated_at(v):
    """Pipeline updated_at ("YYYY/MM/DD HH:MM:SS +0000", also ISO) -> aware UTC datetime, else None."""
    s = str(v or '').strip()
    if not s:
        return None
    try:
        return datetime.strptime(s, '%Y/%m/%d %H:%M:%S %z').astimezone(timezone.utc)
    except ValueError:
        pass
    return _parse_iso_utc(s)


def _parse_iso_utc(v):
    """ISO timestamp -> aware UTC datetime (naive treated as UTC), else None."""
    try:
        dt = datetime.fromisoformat(str(v).strip().replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _load_restore_log(s3):
    """{deal_id(str): latest obsolete-review log entry}. Latest = newest "at";
    on a tie or unreadable time, the one later in the list. Never raises;
    missing/unreadable/malformed log -> {} (no restores)."""
    by_deal, best = {}, {}
    try:
        obj = s3.get_object(Bucket='full-pipeline-cache', Key=RESTORE_LOG_KEY)
        entries = json.loads(obj['Body'].read().decode('utf-8')).get('entries') or []
        floor = datetime.min.replace(tzinfo=timezone.utc)
        for i, e in enumerate(entries):
            if not isinstance(e, dict) or e.get('deal_id') is None:
                continue
            did = str(e.get('deal_id')).strip()
            key = (_parse_iso_utc(e.get('at')) or floor, i)
            if did not in best or key >= best[did]:
                best[did], by_deal[did] = key, e
    except Exception as e:
        logger.info(f"unconfirmed: restore log unavailable ({e!r})")
        return {}
    return by_deal


def _load_pipeline_updated_at():
    """{deal_id(str): {'stage_id', 'last_confirmed', 'updated_at', 'refresh',
    'seller_role', 'restore'}} from full-pipeline-cache/deals.json plus the
    obsolete-review restore log, cached for 10 minutes. Never raises;
    {} on any failure (no badges)."""
    now = time.time()
    if _PIPELINE_UPDATED_CACHE['map'] and now - _PIPELINE_UPDATED_CACHE['ts'] < 600:
        return _PIPELINE_UPDATED_CACHE['map']
    out = {}
    try:
        s3 = boto3.client('s3')
        obj = s3.get_object(Bucket='full-pipeline-cache', Key='deals.json')
        raw = json.loads(obj['Body'].read().decode('utf-8'))
        for d in (raw.get('deals') if isinstance(raw, dict) else raw) or []:
            try:
                cf = d.get('custom_fields') or {}
                stage_id = (d.get('deal_stage') or {}).get('id') or d.get('deal_stage_id')
                out[str(d['id'])] = {
                    'stage_id': int(stage_id) if stage_id not in (None, '') else None,
                    'last_confirmed': _parse_confirmed_date(_cf_scalar(cf, LAST_CONFIRMED_FIELD)),
                    'updated_at': _parse_updated_at(d.get('updated_at')),
                    'refresh': _cf_int(cf, REFRESH_FIELD),
                    'seller_role': _cf_int(cf, SELLER_ROLE_FIELD),
                    'visibility': vis_normalize(_cf_scalar(cf, VISIBILITY_FIELD)),
                    'est_val': est_val_billions(_cf_scalar(cf, EST_VAL_FIELD)),
                }
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        restores = _load_restore_log(s3)
        for did, rec in out.items():
            rec['restore'] = restores.get(did)
    except Exception as e:
        logger.error(f"unconfirmed: could not load full-pipeline-cache/deals.json: {e}")
        return _PIPELINE_UPDATED_CACHE['map']
    _PIPELINE_UPDATED_CACHE['ts'] = now
    _PIPELINE_UPDATED_CACHE['map'] = out
    return out


# --- Deal Visibility (custom_label_4013323) ---------------------------------
# Interested-only and Private deals are dropped from every public list
# (tr_filter_deals) and the sitemap; admins still see them in the grid with a
# tag. Values come from full-pipeline-cache/deals.json (the 10-min
# _load_pipeline_updated_at load) with visibility-overrides.json (written by
# deal-update-form, cached 60 s) on top. Blank/unknown = All Investors.
# Any lookup failure = no visibility filtering (current behaviour).
VISIBILITY_FIELD = "custom_label_4013323"
VIS_ALL = 7223456          # "All Investors"
VIS_INTERESTED = 7223457   # "Interested investors only"
VIS_PRIVATE = 7223458      # "Private"
VIS_HIDDEN_FROM_LISTS = (VIS_INTERESTED, VIS_PRIVATE)
VIS_ADMIN_TAGS = {VIS_INTERESTED: "Interested only", VIS_PRIVATE: "Private"}
VISIBILITY_OVERRIDES_KEY = "visibility-overrides.json"
VIS_OVERRIDES_TTL = 60
_VIS_OVERRIDES_CACHE = {'ts': 0.0, 'val': None}


def vis_normalize(v):
    """Pipeline dropdown value (int, numeric str, "7223458.0", 1-element list) -> option id.
    Blank/missing/unparseable/unknown -> VIS_ALL. Never raises."""
    if isinstance(v, list):
        v = v[0] if v else None
    if v is None or isinstance(v, bool):
        return VIS_ALL
    try:
        n = int(float(str(v).strip()))
    except (TypeError, ValueError, OverflowError):
        return VIS_ALL
    return n if n in (VIS_ALL, VIS_INTERESTED, VIS_PRIVATE) else VIS_ALL


def _load_visibility_overrides(s3=None, now=None):
    """{deal_id(str): option_id} from full-pipeline-cache/visibility-overrides.json,
    cached 60 s per container. Missing file = {}. Other errors raise."""
    now = time.time() if now is None else now
    c = _VIS_OVERRIDES_CACHE
    if c['val'] is not None and now - c['ts'] < VIS_OVERRIDES_TTL:
        return c['val']
    s3 = s3 or boto3.client('s3')
    try:
        obj = s3.get_object(Bucket='full-pipeline-cache', Key=VISIBILITY_OVERRIDES_KEY)
    except Exception as e:
        code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code')
        if code not in ('NoSuchKey', '404') and type(e).__name__ != 'NoSuchKey':
            raise
        raw = {}
    else:
        raw = json.loads(obj['Body'].read().decode('utf-8'))
    out = {}
    if isinstance(raw, dict):
        for k, rec in raw.items():
            if isinstance(rec, dict):
                out[str(k).strip()] = vis_normalize(rec.get('v'))
    c.update(ts=now, val=out)
    return out


def visibility_map():
    """{deal_id(str): option_id}: deals.json values with overrides on top. May raise."""
    out = {did: rec.get('visibility', VIS_ALL)
           for did, rec in _load_pipeline_updated_at().items()}
    out.update(_load_visibility_overrides())
    return out


def visibility_map_safe():
    """visibility_map(), or {} (no filtering) after one log line on failure."""
    try:
        return visibility_map()
    except Exception as e:
        logger.error(f"visibility: lookup failed; no visibility filtering: {type(e).__name__}")
        return {}


def visibility_hidden_ids(vmap=None):
    """Set of deal ids (str) that are Interested-only or Private. Never raises."""
    vmap = visibility_map_safe() if vmap is None else vmap
    return {did for did, v in vmap.items() if v in VIS_HIDDEN_FROM_LISTS}


def _unconfirmed_since(deal_id, updated_map):
    """Tooltip text if the deal is Unconfirmed, else None."""
    rec = updated_map.get(str(deal_id))
    if not rec or rec.get('stage_id') == HOLD_STAGE_ID:
        return None
    refresh = rec.get('refresh')
    if refresh is not None:
        if refresh <= 0:
            return None
        threshold = refresh
    else:
        threshold = 30 if rec.get('seller_role') == SR_NEW_ALLOCATION_ID else 60
    confirmed = rec.get('last_confirmed')
    updated = rec.get('updated_at')
    entry = rec.get('restore')
    if updated is not None and isinstance(entry, dict) and entry.get('action') == 'restored':
        at = _parse_iso_utc(entry.get('at'))
        if at is None or updated <= at + timedelta(minutes=RESTORE_GRACE_MINUTES):
            updated = None   # the restore's own write is not a confirmation
    dates = [d.date() for d in (confirmed, updated) if d is not None]
    if not dates:
        return 'Unconfirmed · not recently confirmed'
    effective = max(dates)
    if (datetime.now(timezone.utc).date() - effective).days > threshold:
        return f"Unconfirmed · last confirmed {effective.strftime('%b %-d, %Y')}"
    return None


# --- Transferability (company multi-select) — display-only, read-only -------
# Rules driven by the Pipeline COMPANY field labelled exactly "Transferability".
# Nothing here writes to Pipeline or changes deal stages. Every failure path
# fails OPEN (no restrictions) so a page never breaks because of this lookup.
#
# Field + option ids are resolved at runtime: one read-only GET of
# /admin/company_custom_field_labels.json (JWT auth), cached in
# s3://full-pipeline-cache/transferability-field.json for 24 hours. On lookup
# failure the cached file is used even if stale; with no cached file at all,
# no restrictions apply. Company values come from full-pipeline-cache/
# companies.json and deal fields from full-pipeline-cache/deals.json (both
# crm-snapshot, hourly).
TR_FIELD_LABEL = "Transferability"
TR_DIRECT_ALLOWED = "Direct Allowed"
TR_ONLY_PREFERRED = "Only Preferred"
TR_DIRECT_BLOCKED = "Direct Blocked"
TR_APPROVED_TRANSACTORS = "Only Approved Transactors"
TR_CURRENT_CAP_TABLE = "Only Current Cap Table"
TR_OPTION_LABELS = (TR_DIRECT_ALLOWED, TR_ONLY_PREFERRED, TR_DIRECT_BLOCKED,
                    TR_APPROVED_TRANSACTORS, TR_CURRENT_CAP_TABLE)

TR_DEAL_TYPE_FIELD = "custom_label_1958"       # Deal Type
TR_DEAL_TYPE_SELL = 5011675                    # Sell
TR_STRUCTURE_FIELD = "custom_label_3064360"    # Structure
TR_STRUCTURE_DIRECT = 6250090                  # Direct
TR_SHARE_CLASS_FIELD = "custom_label_3064330"  # Share Class
TR_SHARE_CLASS_COMMON = 5077831                # Common

TR_BUCKET = "full-pipeline-cache"
TR_FIELD_CACHE_KEY = "transferability-field.json"
TR_COMPANIES_KEY = "companies.json"
TR_DEALS_KEY = "deals.json"
TR_FIELD_TTL = 24 * 3600        # field/option id resolution
TR_FIELD_RETRY_SECS = 600       # after a failed resolution, retry at most this often
TR_DATA_TTL = 600               # companies.json / deals.json per warm container

TR_UNAVAILABLE_STATUS = "Not currently available — issuer transfer restrictions"
TR_NOTE_PREFERRED = "Issuer currently allows transfers of preferred shares only."
TR_NOTE_APPROVAL = "Transfers require company approval."
TR_NOTE_CAP_TABLE = "Buyer must be an existing shareholder."

_TR_FIELD_CACHE = {'ts': 0.0, 'val': None, 'source': None}
_TR_COMPANIES_CACHE = {'ts': 0.0, 'val': None}
_TR_UNAVAILABLE_CACHE = {'ts': 0.0, 'val': None}


def _tr_ids(value):
    """Normalise a (multi-)select custom field value to a list of ints.
    Handles int, numeric str, comma-separated str and lists of either."""
    if value is None or value == '':
        return []
    items = value if isinstance(value, (list, tuple, set)) else str(value).split(',')
    out = []
    for v in items:
        try:
            out.append(int(float(str(v).strip())))
        except (TypeError, ValueError):
            continue
    return out


def _tr_parse_field_labels(data):
    """Pipeline company_custom_field_labels payload -> resolution dict, or None
    if no field is labelled exactly TR_FIELD_LABEL."""
    if isinstance(data, dict):
        entries = data.get('entries')
        if entries is None:
            entries = [data.get('entry') or data]
    else:
        entries = data or []
    for e in entries:
        if not isinstance(e, dict) or (e.get('name') or '').strip() != TR_FIELD_LABEL:
            continue
        options = {}
        for o in e.get('custom_field_label_dropdown_entries') or []:
            try:
                options[(o.get('name') or '').strip()] = int(o['id'])
            except (KeyError, TypeError, ValueError):
                continue
        fid = int(e['id'])
        return {'field_id': fid, 'field_key': f"custom_label_{fid}", 'options': options}
    return None


def _tr_pipeline_get(path):
    req = urllib.request.Request(
        "https://api.pipelinecrm.com/api/v3" + path,
        headers={"Accept": "application/json", **_tr_auth_headers()})
    with urllib.request.urlopen(req, timeout=8) as resp:
        return json.loads(resp.read().decode())


def _tr_lookup_field_from_pipeline():
    """ONE read-only GET of the company custom field labels (a second read-only
    GET of the single label only if the list omits its dropdown options)."""
    res = _tr_parse_field_labels(
        _tr_pipeline_get("/admin/company_custom_field_labels.json?per_page=200"))
    if res is None:
        raise LookupError(f'no company custom field labelled "{TR_FIELD_LABEL}"')
    if not res['options']:
        one = _tr_parse_field_labels(
            _tr_pipeline_get(f"/admin/company_custom_field_labels/{res['field_id']}.json"))
        if one:
            res = one
    return res


def _tr_read_field_cache(s3):
    try:
        obj = s3.get_object(Bucket=TR_BUCKET, Key=TR_FIELD_CACHE_KEY)
        data = json.loads(obj['Body'].read().decode('utf-8'))
        if data.get('field_key') and isinstance(data.get('options'), dict):
            return data
    except Exception as e:
        logger.info(f"transferability: no usable S3 field cache ({e})")
    return None


def transferability_field(s3=None, now=None):
    """{'field_id', 'field_key', 'options': {label: id}, 'resolved_at'} or None.
    None means "apply no restrictions". Never raises."""
    now = time.time() if now is None else now
    c = _TR_FIELD_CACHE
    ttl = TR_FIELD_TTL if c['val'] else TR_FIELD_RETRY_SECS
    if c['ts'] and now - c['ts'] < ttl:
        return c['val']
    try:
        s3 = s3 or boto3.client('s3')
    except Exception as e:
        logger.error(f"transferability: S3 client failed: {e}")
        s3 = None
    cached = _tr_read_field_cache(s3) if s3 else None
    if cached and now - float(cached.get('resolved_at') or 0) < TR_FIELD_TTL:
        c.update(ts=now, val=cached, source='s3-cache')
        return cached
    try:
        res = _tr_lookup_field_from_pipeline()
        res['resolved_at'] = now
        missing = [l for l in TR_OPTION_LABELS if l not in res['options']]
        if missing:
            logger.warning(f"transferability: options not found on field: {missing}")
        logger.info(f"transferability: resolved {res['field_key']} options={res['options']}")
        if s3:
            try:
                s3.put_object(Bucket=TR_BUCKET, Key=TR_FIELD_CACHE_KEY,
                              Body=json.dumps(res).encode('utf-8'),
                              ContentType='application/json')
            except Exception as e:
                logger.warning(f"transferability: could not write S3 field cache: {e}")
        c.update(ts=now, val=res, source='pipeline')
        return res
    except Exception as e:
        if cached:
            logger.error(f"transferability: Pipeline lookup failed, using stale S3 cache: {e}")
            c.update(ts=now, val=cached, source='s3-cache-stale')
            return cached
        logger.error(f"transferability: lookup failed and no S3 cache; NO restrictions applied: {e}")
        c.update(ts=now, val=None, source='none')
        return None


def transferability_labels(custom_fields, field):
    """Set of option labels set on a company's custom_fields."""
    if not field or not custom_fields:
        return set()
    by_id = {v: k for k, v in (field.get('options') or {}).items()}
    return {by_id[i] for i in _tr_ids(custom_fields.get(field['field_key'])) if i in by_id}


def tr_is_direct_sell(deal_cf):
    deal_cf = deal_cf or {}
    return (TR_DEAL_TYPE_SELL in _tr_ids(deal_cf.get(TR_DEAL_TYPE_FIELD))
            and TR_STRUCTURE_DIRECT in _tr_ids(deal_cf.get(TR_STRUCTURE_FIELD)))


def tr_deal_unavailable(deal_cf, labels):
    """True if the deal must be shown as UNAVAILABLE. Buy orders never are."""
    if not labels or not tr_is_direct_sell(deal_cf):
        return False
    if TR_DIRECT_BLOCKED in labels:
        return True
    if (TR_ONLY_PREFERRED in labels
            and TR_SHARE_CLASS_COMMON in _tr_ids((deal_cf or {}).get(TR_SHARE_CLASS_FIELD))):
        return True
    return False


def tr_deal_notes(is_buy, labels):
    """Display notes for a deal whose company carries `labels`."""
    labels = labels or set()
    notes = []
    if is_buy and TR_ONLY_PREFERRED in labels:
        notes.append(TR_NOTE_PREFERRED)
    if TR_APPROVED_TRANSACTORS in labels:
        notes.append(TR_NOTE_APPROVAL)
    if TR_CURRENT_CAP_TABLE in labels:
        notes.append(TR_NOTE_CAP_TABLE)
    return notes


def _tr_s3_json(s3, key):
    obj = s3.get_object(Bucket=TR_BUCKET, Key=key)
    return json.loads(obj['Body'].read().decode('utf-8'))


def _tr_deal_company_id(d):
    cid = d.get('company_id')
    if cid in (None, '') and isinstance(d.get('company'), dict):
        cid = d['company'].get('id')
    try:
        return int(cid)
    except (TypeError, ValueError):
        return None


def transferability_companies(field, s3=None, now=None):
    """{company_id(int): {'name', 'labels': set}} for companies with any
    Transferability value, from companies.json. {} on any failure."""
    if not field:
        return {}
    now = time.time() if now is None else now
    c = _TR_COMPANIES_CACHE
    if c['val'] is not None and now - c['ts'] < TR_DATA_TTL:
        return c['val']
    out, flagged = {}, {}
    try:
        raw = _tr_s3_json(s3 or boto3.client('s3'), TR_COMPANIES_KEY)
        recs = raw.get('companies') if isinstance(raw, dict) else raw
        for rec in recs or []:
            try:
                if rs_flagged(rec.get('custom_fields')):
                    flagged[int(rec['id'])] = rec.get('name') or ''
                labels = transferability_labels(rec.get('custom_fields') or {}, field)
                if labels:
                    out[int(rec['id'])] = {'name': rec.get('name'), 'labels': labels}
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
    except Exception as e:
        logger.error(f"transferability: companies.json load failed; no restrictions: {e}")
        return c['val'] or {}
    c.update(ts=now, val=out)
    _RS_LIVE['val'] = flagged
    return out


def tr_unavailable_ids_from_deals(deals, companies):
    """Set of deal ids (str) that are UNAVAILABLE, given raw Pipeline deals."""
    out = set()
    if not companies:
        return out
    for d in deals or []:
        try:
            co = companies.get(_tr_deal_company_id(d))
            if co and tr_deal_unavailable(d.get('custom_fields') or {}, co['labels']):
                out.add(str(d['id']))
        except (KeyError, TypeError, AttributeError):
            continue
    return out


# --- RMS Restricted (company) -----------------------------------------------
# Companies flagged "Restricted" in the Pipeline company field RMS Restricted.
# Their deals are hidden from every list and page for EVERYONE, admins included.
# Two sources, either one is enough: the flag in companies.json (hourly, read in the
# same pass as Transferability) and restricted-issuers.json (daily, built by daily-brief).
# If neither can be read, the last list this container had stays in force.
RS_FIELD = "custom_label_4011458"
RS_OPTION = 7217010
RS_LIST_KEY = "restricted-issuers.json"
_RS_LIVE = {'val': {}}                 # filled while companies.json is parsed
_RS_CACHE = {'ts': 0.0, 'val': None}


def rs_flagged(company_cf):
    """True when a company's custom_fields carry the Restricted option."""
    return isinstance(company_cf, dict) and RS_OPTION in _tr_ids(company_cf.get(RS_FIELD))


def restricted_companies(s3=None, now=None):
    """{company_id(int): name} of RMS-restricted companies. Never raises."""
    now = time.time() if now is None else now
    c = _RS_CACHE
    if c['val'] is not None and now - c['ts'] < TR_DATA_TTL:
        return c['val']
    out, ok = {}, False
    try:
        s3 = s3 or boto3.client('s3')
        transferability_companies(transferability_field(s3=s3, now=now), s3=s3, now=now)
        out.update(_RS_LIVE['val'])
        ok = bool(_RS_LIVE['val'])
    except Exception as e:
        logger.error(f"restricted: companies.json check failed: {type(e).__name__}")
    try:
        for rec in (_tr_s3_json(s3, RS_LIST_KEY) or {}).get('companies') or []:
            out.setdefault(int(rec['id']), rec.get('name') or '')
        ok = True
    except Exception as e:
        logger.warning(f"restricted: {RS_LIST_KEY} not read: {type(e).__name__}")
    if not ok:
        out = c['val'] or {}
    c.update(ts=now, val=out)
    return out


def restricted_names(s3=None, now=None):
    """Lowercased names of the restricted companies."""
    return {str(n).strip().lower() for n in restricted_companies(s3, now).values() if n}


def rs_drop_by_name(deals):
    """Drop list rows whose company name is restricted (rows missing from deals.json)."""
    names = restricted_names()
    if not names or not isinstance(deals, list):
        return deals

    def name(d):
        co = d.get('company') if isinstance(d, dict) else None
        return str((co.get('name') if isinstance(co, dict) else co) or '').strip().lower()
    return [d for d in deals if name(d) not in names]


def transferability_unavailable_ids(s3=None, now=None):
    """Set of deal ids (str) to hide from lists. Empty set on any failure."""
    now = time.time() if now is None else now
    c = _TR_UNAVAILABLE_CACHE
    if c['val'] is not None and now - c['ts'] < TR_DATA_TTL:
        return c['val']
    try:
        s3 = s3 or boto3.client('s3')
        field = transferability_field(s3=s3, now=now)
        companies = transferability_companies(field, s3=s3, now=now)
        restricted = restricted_companies(s3=s3, now=now)
        if not companies and not restricted:
            out = set()
        else:
            raw = _tr_s3_json(s3, TR_DEALS_KEY)
            raw_deals = raw.get('deals') if isinstance(raw, dict) else raw
            out = tr_unavailable_ids_from_deals(raw_deals, companies)
            out |= {str(d.get('id')) for d in raw_deals or [] if _tr_deal_company_id(d) in restricted}
    except Exception as e:
        logger.error(f"transferability: unavailable-deal scan failed; no restrictions: {e}")
        return c['val'] or set()
    c.update(ts=now, val=out)
    return out


def tr_filter_deals(deals, admin=False):
    """Drop UNAVAILABLE deals from a pipeline_deals.json-style list, and, unless
    admin, Interested-only / Private deals. Never raises."""
    try:
        hidden = transferability_unavailable_ids()
    except Exception as e:
        logger.error(f"transferability: filter failed; no restrictions: {e}")
        hidden = set()
    if not admin:
        vis_hidden = visibility_hidden_ids()
        if vis_hidden:
            hidden = set(hidden) | vis_hidden
    deals = rs_drop_by_name(deals)
    if not hidden:
        return deals
    return [d for d in deals if str(d.get('id')) not in hidden]


def _tr_auth_headers():
    """Pipeline auth for the Transferability label lookup (same JWT path)."""
    return _pipeline_auth_headers()


_FIELDS_LABEL_PATHS = {
    'deal': '/admin/deal_custom_field_labels.json',
    'person': '/admin/person_custom_field_labels.json',
    'company': '/admin/company_custom_field_labels.json',
}


def _fields_admin_list(ftype, q=None, get=None):
    """Admin-only, read-only: all Pipeline custom field labels of one type,
    every page, sorted by name; optional case-insensitive name filter."""
    get = get or _tr_pipeline_get
    base = _FIELDS_LABEL_PATHS[ftype]
    entries, page, pages = [], 1, 1
    while page <= pages and page <= 100:
        data = get(f"{base}?per_page=200&page={page}")
        if isinstance(data, dict):
            batch = data.get('entries') or []
            try:
                pages = int((data.get('pagination') or {}).get('pages') or 1)
            except (TypeError, ValueError):
                pages = 1
        else:
            batch, pages = (data or []), 1
        entries.extend(batch)
        page += 1
    needle = (q or '').strip().lower()
    fields = []
    for e in entries:
        if not isinstance(e, dict) or e.get('id') is None:
            continue
        name = e.get('name') or ''
        if needle and needle not in name.lower():
            continue
        fields.append({
            'id': e['id'],
            'key': f"custom_label_{e['id']}",
            'name': name,
            'field_type': e.get('field_type'),
            'options': [{'id': o.get('id'), 'name': o.get('name')}
                        for o in (e.get('custom_field_label_dropdown_entries') or [])
                        if isinstance(o, dict)],
        })
    fields.sort(key=lambda f: (f['name'].lower(), str(f['id'])))
    return {'type': ftype, 'count': len(fields), 'fields': fields}


def _tr_admin_check(company_query, deal_id):
    """Admin-only JSON: resolved Transferability field, option map, and the
    matching companies' raw values + their deals' availability."""
    s3 = boto3.client('s3')
    field = transferability_field(s3=s3)
    out = {'field_source': _TR_FIELD_CACHE.get('source'), 'field': field,
           'company_query': company_query, 'companies': [], 'deals': []}
    if not field:
        return out
    q = (company_query or '').strip().lower()
    ids = {}
    try:
        raw = _tr_s3_json(s3, TR_COMPANIES_KEY)
        for rec in (raw.get('companies') if isinstance(raw, dict) else raw) or []:
            if q and q in (rec.get('name') or '').lower():
                cf = rec.get('custom_fields') or {}
                labels = sorted(transferability_labels(cf, field))
                ids[int(rec['id'])] = {'name': rec.get('name'), 'labels': set(labels)}
                out['companies'].append({'id': rec.get('id'), 'name': rec.get('name'),
                                         'raw_value': cf.get(field['field_key']),
                                         'labels': labels})
    except Exception as e:
        out['companies_error'] = str(e)
    try:
        raw = _tr_s3_json(s3, TR_DEALS_KEY)
        for d in (raw.get('deals') if isinstance(raw, dict) else raw) or []:
            cid = _tr_deal_company_id(d)
            if cid in ids or str(d.get('id')) == str(deal_id or ''):
                cf = d.get('custom_fields') or {}
                labels = (ids.get(cid) or {}).get('labels') or set()
                is_buy = TR_DEAL_TYPE_SELL not in _tr_ids(cf.get(TR_DEAL_TYPE_FIELD))
                out['deals'].append({
                    'id': d.get('id'), 'name': d.get('name'), 'company_id': cid,
                    'deal_type': cf.get(TR_DEAL_TYPE_FIELD),
                    'structure': cf.get(TR_STRUCTURE_FIELD),
                    'share_class': cf.get(TR_SHARE_CLASS_FIELD),
                    'direct_sell': tr_is_direct_sell(cf),
                    'unavailable': tr_deal_unavailable(cf, labels),
                    'notes': tr_deal_notes(is_buy, labels)})
    except Exception as e:
        out['deals_error'] = str(e)
    out['hidden_from_lists_total'] = len(transferability_unavailable_ids(s3=s3))
    return out


SERVED_DEALS_BUCKET = "full-pipeline-cache"
SERVED_DEALS_KEY = "served-deals.json"
SITEMAP_DEAL_TYPE_IDS = {5011675, 5077819}  # Sell Order, Buy Order
SITEMAP_MAX_URLS = 45000
_SITEMAP_CACHE = {'ts': 0.0, 'xml': None}


def _sitemap_date(value):
    """'2026/09/22 14:03:11 -0000' -> '2026-09-22'. '' if unusable."""
    s = str(value or '').strip().replace('/', '-')[:10]
    try:
        datetime.strptime(s, '%Y-%m-%d')
        return s
    except ValueError:
        return ''


def _sitemap_excluded(company_name, deal_name):
    c = (company_name or '').strip()
    return ('anthropic' in c.lower()
            or 'anthropic' in (deal_name or '').lower()
            or c.endswith('$'))


def _sitemap_has_order_type(value):
    """custom_label_1958 may be an int, a string, or a list of either."""
    vals = value if isinstance(value, list) else [value]
    for v in vals:
        try:
            if int(str(v).strip()) in SITEMAP_DEAL_TYPE_IDS:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _sitemap_cutoff():
    return (datetime.now(timezone.utc) - timedelta(days=1095)).strftime('%Y-%m-%d')


def _sitemap_vis_hidden(deal, overrides):
    """True if a raw Pipeline deal is Interested-only or Private (override wins)."""
    did = str(deal.get('id'))
    if did in (overrides or {}):
        v = overrides[did]
    else:
        v = vis_normalize(_cf_scalar(deal.get('custom_fields') or {}, VISIBILITY_FIELD))
    return v in VIS_HIDDEN_FROM_LISTS


def _sitemap_overrides_safe():
    try:
        return _load_visibility_overrides()
    except Exception as e:
        logger.error(f"visibility: lookup failed; no visibility filtering: {type(e).__name__}")
        return {}


def _sitemap_keep_pipeline_deal(deal, cutoff, overrides=None):
    if _sitemap_vis_hidden(deal, _sitemap_overrides_safe() if overrides is None else overrides):
        return False
    created = _sitemap_date(deal.get('created_at'))
    if not created or created < cutoff:
        return False
    if not _sitemap_has_order_type((deal.get('custom_fields') or {}).get('custom_label_1958')):
        return False
    company = deal.get('company')
    company_name = (company.get('name') if isinstance(company, dict) and company.get('name')
                    else deal.get('company_name', ''))
    return not _sitemap_excluded(company_name, deal.get('name'))


def _load_served_deals(s3):
    """served-deals.json, or the empty shape if it doesn't exist. Other errors raise."""
    try:
        obj = s3.get_object(Bucket=SERVED_DEALS_BUCKET, Key=SERVED_DEALS_KEY)
    except Exception as e:
        code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code')
        if code in ('NoSuchKey', '404'):
            return {'deals': {}, 'backfill': {'next_page': 1, 'done': False}}
        raise
    data = json.loads(obj['Body'].read().decode('utf-8'))
    data.setdefault('deals', {})
    data.setdefault('backfill', {'next_page': 1, 'done': False})
    return data


def _save_served_deals(s3, data):
    s3.put_object(Bucket=SERVED_DEALS_BUCKET, Key=SERVED_DEALS_KEY,
                  Body=json.dumps(data).encode('utf-8'),
                  ContentType='application/json')


def _sitemap_backfill(restart=False):
    """One batch of the admin backfill. Returns (added, total, done)."""
    s3 = boto3.client('s3')
    data = _load_served_deals(s3)
    bf = data['backfill']
    if restart:
        bf['next_page'] = 1
        bf['done'] = False
    added = 0
    if not bf.get('done'):
        cutoff = _sitemap_cutoff()
        overrides = _sitemap_overrides_safe()
        page = int(bf.get('next_page') or 1)
        start = time.time()
        for i in range(8):
            if time.time() - start > 20:
                break
            url = ("https://api.pipelinecrm.com/api/v3/deals.json?per_page=200&page="
                   + str(page))
            try:
                req = urllib.request.Request(
                    url, headers={"Accept": "application/json", **_pipeline_auth_headers()})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    payload = json.loads(resp.read().decode())
            except Exception as e:
                if i == 0:
                    raise
                # Keep progress from earlier pages; next click retries this page.
                logger.error(f"sitemap backfill page {page} failed: {e}")
                break
            entries = payload.get('entries') or []
            for d in entries:
                if d.get('id') is not None and _sitemap_vis_hidden(d, overrides):
                    data['deals'].pop(str(d['id']), None)   # Interested-only / Private
                    continue
                if d.get('id') is None or not _sitemap_keep_pipeline_deal(d, cutoff, overrides):
                    continue
                key = str(d['id'])
                if key not in data['deals']:
                    added += 1
                data['deals'][key] = {'updated': _sitemap_date(d.get('updated_at'))
                                      or datetime.now(timezone.utc).strftime('%Y-%m-%d')}
            page += 1
            pages = (payload.get('pagination') or {}).get('pages')
            if not entries or (pages is not None and page > int(pages)):
                bf['done'] = True
                break
        bf['next_page'] = page
    _save_served_deals(s3, data)
    return added, len(data['deals']), bool(bf.get('done'))


def _build_sitemap_xml():
    s3 = boto3.client('s3')
    data = _load_served_deals(s3)
    live = _load_deals_from_s3()
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    changed = False
    vis_hidden = visibility_hidden_ids()
    try:
        tr_hidden = transferability_unavailable_ids() if restricted_companies() else set()
    except Exception:
        tr_hidden = set()
    rs_names = restricted_names()
    for key in [k for k in data['deals'] if str(k) in vis_hidden]:
        del data['deals'][key]   # Interested-only / Private: drop from served-deals.json
        changed = True
    for d in live:
        if d.get('id') is None:
            continue
        key = str(d['id'])
        if key in data['deals'] or key in vis_hidden:
            continue
        company = d.get('company')
        if isinstance(company, dict):
            company = company.get('name', '')
        if _sitemap_excluded(company, d.get('name')) or str(company or '').strip().lower() in rs_names:
            continue
        data['deals'][key] = {'updated': _sitemap_date(d.get('updated')) or today}
        changed = True
    if changed:
        _save_served_deals(s3, data)
    rows = sorted(((k, (v or {}).get('updated') or today) for k, v in data['deals'].items()
                   if str(k) not in tr_hidden),
                  key=lambda r: r[1], reverse=True)[:SITEMAP_MAX_URLS]
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">']
    for k, lastmod in rows:
        parts.append('  <url><loc>https://trades.graciagroup.com/deal/'
                     + html_mod.escape(urllib.parse.quote(k, safe=''))
                     + '</loc><lastmod>' + html_mod.escape(lastmod) + '</lastmod></url>')
    parts.append('</urlset>')
    return '\n'.join(parts) + '\n'


def _load_directory_companies():
    """Read the small directory_companies.json (a few KB) written by crm-snapshot.
    Returns (highlight_names, list_names). Read-only; any failure returns empty
    lists so the page still renders exactly as before."""
    try:
        s3 = boto3.client('s3')
        obj = s3.get_object(Bucket='full-pipeline-cache', Key='directory_companies.json')
        data = json.loads(obj['Body'].read().decode('utf-8'))
        return data.get('highlight', []), data.get('list', []), data.get('pricing', {})
    except Exception as e:
        logger.error(f"Directory companies load failed (non-fatal): {e}")
        return [], [], {}


def _to_float(value):
    """Best-effort numeric coercion; returns None if the value can't be
    parsed as a float (None, empty string, non-numeric text, etc)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _json_response(status_code, payload):
    return {
        'statusCode': status_code,
        'headers': {'Content-Type': 'application/json'},
        'body': json.dumps(payload),
    }


def get_last_updated_date(deal):
    """Returns the last updated date in 'MMM D, YYYY' format or '30d+' if older than 30 days."""
    try:
        last_updated_str = deal.get('updated', '')  # Use "updated" field
        if not last_updated_str:
            return "N/A"
        
        last_updated = datetime.strptime(last_updated_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        days_since_update = (datetime.now(timezone.utc) - last_updated).days

        return "100d+" if days_since_update > 100 else last_updated.strftime('%b %-d')
    except Exception:
        return "N/A"


def format_currency(value, include_cents=False):
    try:
        float_value = float(value)
        if include_cents:
            return f"${float_value:,.2f}"
        else:
            return f"${int(float_value):,}"
    except (ValueError, TypeError):
        return value
def _price_or_none(value):
    """Deal net/gross for display: None, '', 'None' and 0 all count as no price."""
    if value is None or str(value).strip() in ('', 'None'):
        return None
    try:
        return None if float(value) == 0 else value
    except (ValueError, TypeError):
        return value


def calculate_valuation(price, company_lr_pps, company_lr_val):
    try:
        if not price or not company_lr_pps or not company_lr_val:
            return None
        price = float(price)
        company_lr_pps = float(company_lr_pps)
        company_lr_val = float(company_lr_val)
        price_ratio = price / company_lr_pps
        new_valuation = company_lr_val * price_ratio
        
        return new_valuation
    except (ValueError, TypeError, ZeroDivisionError):
        return None

def format_valuation(valuation):
    if valuation is None:
        return ""
    return f" (${valuation:.1f}Bn)"

# --- Partner data feed (?view=data-feed&token=..., ?view=data-feed-admin) -----
# Private CSV feed for approved data partners in their submission-template
# format. Rows = what a cleared (non-admin) viewer sees on the grid right now:
# pipeline_deals.json through tr_filter_deals(admin=False), grid stages only,
# Hold excluded, plus issuers in full-pipeline-cache/restricted-issuers.json.
# Fields come from the cached full-pipeline-cache deals.json / companies.json;
# Pipeline is never called at request time. Tokens come ONLY from the env var
# DATA_FEED_TOKENS ({token: partner_name}); a token is never logged or stored.
FEED_HEADER = [
    "IndicationDate", "IndicationType", "IssuerName", "Price", "PriceCurrency",
    "VolumeConsiderationAmount", "VolumeConsiderationCurrency", "Share Class",
    "SecurityType", "Direct", "Forward", "SPV", "SPV_Upfront", "SPV_Management",
    "SPV_Carry", "SPV_Years_Management", "Direct to seller/buyer", "ROFR",
    "CompanySharecount", "CompanyValuation", "CompanyValuationCurrency", "Comment",
    "DealID", "DealURL",
]
FEED_GRID_STAGES = ("Firm", "Inquiry", "Confirm")   # the only stages the grid renders
FEED_BUCKET = "full-pipeline-cache"
FEED_LOG_PREFIX = "data-feed-log/"
FEED_SNAPSHOT_PREFIX = "data-feed-snapshots/"
FEED_RESTRICTED_KEY = "restricted-issuers.json"
FEED_RATE_LIMIT = 120          # fetches per partner per rolling hour (per container)
FEED_DATA_TTL = 600            # deals.json / companies.json cache per warm container
FEED_FILENAME = "gracia-indications.csv"
FEED_DEAL_URL = "https://trades.graciagroup.com/deal/"

FEED_TYPE_FIELD = "custom_label_1958"
FEED_TYPE_SELL, FEED_TYPE_BUY = 5011675, 5077819
FEED_GROSS_FIELD = "custom_label_3064339"
FEED_NET_FIELD = "custom_label_3064369"
FEED_MAX_FIELD = "custom_label_3064645"
FEED_MIN_FIELD = "custom_label_3065488"
FEED_CLASS_FIELD = "custom_label_3064330"
FEED_CLASS_MAP = {5077831: "Common", 5077834: "Preferred", 5077912: "Preferred/Common",
                  5077915: "Unknown/Undisclosed"}
FEED_STRUCTURE_FIELD = "custom_label_3064360"
FEED_STRUCT_DIRECT, FEED_STRUCT_FORWARD, FEED_STRUCT_FUND = 6250090, 5077903, 5077906
FEED_STRUCT_UNKNOWN = (6361933, 5077909)     # Unknown, None
FEED_LAYERS_FIELD = "custom_label_3938743"
FEED_LAYER_SPV, FEED_LAYER_2, FEED_LAYER_3 = 7000228, 7000229, 7000230
FEED_FEE_UPFRONT_FIELD = "custom_label_3940560"
FEED_FEE_MGMT_FIELD = "custom_label_3940558"
FEED_FEE_CARRY_FIELD = "custom_label_3940559"
FEED_CP_DIRECT_FIELD = "custom_label_3065662"
FEED_CP_DIRECT_MAP = {5080984: "Y", 5080987: "N"}
FEED_LR_VAL_FIELD = "custom_label_3790429"   # company, $B

_FEED_RATE = {}                # partner -> [fetch timestamps]
_FEED_SNAPSHOT_DONE = set()    # (partner_slug, date) already snapshotted by this container
_FEED_RAW_CACHE = {'ts': 0.0, 'deals': None, 'companies': None}


def feed_tokens():
    """{token: partner} from DATA_FEED_TOKENS; {} if empty or malformed."""
    raw = os.environ.get("DATA_FEED_TOKENS", "")
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        logger.error("data-feed: DATA_FEED_TOKENS is not valid JSON")
        return {}
    if not isinstance(data, dict):
        logger.error("data-feed: DATA_FEED_TOKENS is not a JSON object")
        return {}
    return {str(t): str(p).strip() for t, p in data.items()
            if isinstance(t, str) and t.strip() and str(p or '').strip()}


def feed_partner_for(token):
    """Partner name for a token (constant-time compare against every token), else None."""
    if not isinstance(token, str) or not token:
        return None
    found = None
    for t, partner in feed_tokens().items():
        if hmac.compare_digest(token.encode('utf-8'), t.encode('utf-8')):
            found = partner
    return found


def feed_slug(partner):
    return re.sub(r'[^a-z0-9]+', '-', str(partner or '').lower()).strip('-') or 'partner'


def feed_rate_ok(partner, now=None):
    """Record a fetch; False once the partner has more than FEED_RATE_LIMIT in the last hour."""
    now = time.time() if now is None else now
    hits = [t for t in _FEED_RATE.get(partner, []) if now - t < 3600]
    if len(hits) >= FEED_RATE_LIMIT:
        _FEED_RATE[partner] = hits
        return False
    hits.append(now)
    _FEED_RATE[partner] = hits
    return True


def _feed_dec(value):
    """Decimal from a custom-field / grid value, or None (blank, non-numeric, NaN/inf).
    Floats are converted exactly and then snapped to 10 places, so binary-float noise
    (2.675 stored as 2.67499999...) never decides a rounding. No str()/repr() of floats."""
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, float):
            d = Decimal(value).quantize(Decimal('1E-10'), rounding=ROUND_HALF_EVEN)
        elif isinstance(value, int):
            d = Decimal(value)
        else:
            t = str(value).strip().replace(',', '').replace('$', '').replace('%', '')
            if t in ('', 'None', 'null'):
                return None
            d = Decimal(t)
    except (InvalidOperation, ValueError, TypeError):
        return None
    return d if d.is_finite() else None


def _feed_pos_dec(value):
    """_feed_dec, but None for zero (unset price/size fields are stored as 0)."""
    d = _feed_dec(value)
    return None if d is None or d == 0 else d


def _feed_int(d):
    """Decimal -> plain integer text, half-up (4331232.67 -> '4331233'); '' for None."""
    if d is None:
        return ''
    return format(d.quantize(Decimal(1), rounding=ROUND_HALF_UP) + 0, 'f')


def _feed_2dp(d):
    """Decimal -> at most 2 decimals, half-up, trailing zeros stripped
    (21.580000 -> '21.58', 2500.0 -> '2500'); '' for None."""
    if d is None:
        return ''
    t = format(d.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP) + 0, 'f')
    if '.' in t:
        t = t.rstrip('0').rstrip('.')
    return t


def _feed_net_money(d):
    """'Net' comment amount: 2 decimals with separators (24.5 -> '$24.50')."""
    return '${:,}'.format(d.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP) + 0)


def _feed_min_money(d):
    """'Min' comment amount: whole dollars with separators (100000 -> '$100,000')."""
    return '${:,}'.format(d.quantize(Decimal(1), rounding=ROUND_HALF_UP) + 0)


def feed_structure_flags(cf, grid_structure=''):
    """(Direct, Forward, SPV) as 'T'/'F', or ('', '', '') when the structure is
    Unknown / None / blank and no SPV layer is set."""
    ids = set(_tr_ids((cf or {}).get(FEED_STRUCTURE_FIELD)))
    layers = set(_tr_ids((cf or {}).get(FEED_LAYERS_FIELD)))
    spv_layer = bool(layers & {FEED_LAYER_SPV, FEED_LAYER_2, FEED_LAYER_3})
    known = ids - set(FEED_STRUCT_UNKNOWN)
    if not known and not spv_layer:
        return ('', '', '')
    return ('T' if FEED_STRUCT_DIRECT in ids else 'F',
            'T' if FEED_STRUCT_FORWARD in ids else 'F',
            'T' if (FEED_STRUCT_FUND in ids or spv_layer) else 'F')


def feed_row(grid, raw, company):
    """One CSV row (list, FEED_HEADER order) from a grid row (pipeline_deals.json),
    its raw Pipeline deal (deals.json, may be None) and its company (companies.json,
    may be None). Only the fields listed in FEED_HEADER are ever read out."""
    cf = (raw or {}).get('custom_fields') or {}
    did = str(grid.get('id'))
    types_ = set(_tr_ids(cf.get(FEED_TYPE_FIELD)))
    if FEED_TYPE_SELL in types_:
        itype = 'Ask'
    elif FEED_TYPE_BUY in types_:
        itype = 'Bid'
    else:
        itype = 'Ask' if (grid.get('type') or '').strip().lower().startswith('sell') else 'Bid'
    price = _feed_2dp(_feed_pos_dec(cf.get(FEED_GROSS_FIELD) if raw else grid.get('gross')))
    mx = _feed_pos_dec(cf.get(FEED_MAX_FIELD) if raw else grid.get('max_deal_size'))
    mn = _feed_pos_dec(cf.get(FEED_MIN_FIELD) if raw else grid.get('min_deal_size'))
    net = _feed_pos_dec(cf.get(FEED_NET_FIELD) if raw else grid.get('net'))
    volume = _feed_int(mx if mx is not None else mn)
    if volume == '0':
        volume = ''
    cls_ids = _tr_ids(cf.get(FEED_CLASS_FIELD))
    sec = next((FEED_CLASS_MAP[i] for i in cls_ids if i in FEED_CLASS_MAP), 'Unknown/Undisclosed')
    direct, forward, spv = feed_structure_flags(cf, grid.get('structure'))
    if spv == 'T':
        up = _feed_2dp(_feed_dec(_cf_scalar(cf, FEED_FEE_UPFRONT_FIELD)))
        mg = _feed_2dp(_feed_dec(_cf_scalar(cf, FEED_FEE_MGMT_FIELD)))
        ca = _feed_2dp(_feed_dec(_cf_scalar(cf, FEED_FEE_CARRY_FIELD)))
    else:
        up = mg = ca = ''
    cp = next((FEED_CP_DIRECT_MAP[i] for i in _tr_ids(cf.get(FEED_CP_DIRECT_FIELD))
               if i in FEED_CP_DIRECT_MAP), '')
    lr = _feed_pos_dec(_cf_scalar((company or {}).get('custom_fields') or {}, FEED_LR_VAL_FIELD))
    if lr is None and company is None:
        lr = _feed_pos_dec(grid.get('company_lr_val'))
    valuation = _feed_int(lr * 1_000_000_000) if lr is not None else ''
    layers = set(_tr_ids(cf.get(FEED_LAYERS_FIELD)))
    parts = []
    if net is not None:
        parts.append('Net ' + _feed_net_money(net))
    if mn is not None:
        parts.append('Min ' + _feed_min_money(mn))
    if FEED_LAYER_2 in layers:
        parts.append('2-Layer')
    if FEED_LAYER_3 in layers:
        parts.append('3-Layer')
    comment = re.sub(r'[\r\n\t]+', ' ', '; '.join(parts))
    return [
        str(grid.get('updated') or '')[:10],
        itype,
        str(grid.get('company') or ''),
        price, 'USD' if price else '',
        volume, 'USD' if volume else '',
        '',
        sec,
        direct, forward, spv,
        up, mg, ca,
        '',
        cp,
        '', '',
        valuation, 'USD' if valuation else '',
        comment,
        did,
        FEED_DEAL_URL + did,
    ]


def _feed_raw_maps(s3=None, now=None):
    """({deal_id: raw deal}, {company_id: raw company}) from full-pipeline-cache,
    cached FEED_DATA_TTL. Raises if deals.json can't be read and nothing is cached."""
    now = time.time() if now is None else now
    c = _FEED_RAW_CACHE
    if c['deals'] is not None and now - c['ts'] < FEED_DATA_TTL:
        return c['deals'], c['companies']
    s3 = s3 or boto3.client('s3')
    try:
        raw = _tr_s3_json(s3, TR_DEALS_KEY)
        deals = {str(d.get('id')): d for d in ((raw.get('deals') if isinstance(raw, dict) else raw) or [])
                 if isinstance(d, dict)}
    except Exception as e:
        if c['deals'] is not None:
            logger.error(f"data-feed: deals.json reload failed; using cached copy: {type(e).__name__}")
            return c['deals'], c['companies']
        raise
    try:
        rawc = _tr_s3_json(s3, TR_COMPANIES_KEY)
        companies = {}
        for rec in ((rawc.get('companies') if isinstance(rawc, dict) else rawc) or []):
            try:
                companies[int(rec['id'])] = rec
            except (KeyError, TypeError, ValueError):
                continue
    except Exception as e:
        logger.error(f"data-feed: companies.json load failed; valuation from grid: {type(e).__name__}")
        companies = c['companies'] or {}
    c.update(ts=now, deals=deals, companies=companies)
    return deals, companies


def _feed_restricted_ids(s3):
    """Company ids (int) in restricted-issuers.json; empty set if the file does not
    exist. Any other read error raises (the feed then fails closed)."""
    try:
        data = _tr_s3_json(s3, FEED_RESTRICTED_KEY)
    except Exception as e:
        if _dg_missing(e):
            return set()
        raise
    out = set()
    for c in (data.get('companies') or []) if isinstance(data, dict) else []:
        try:
            out.add(int(c['id']))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def feed_rows(s3=None):
    """Sorted CSV data rows (lists) for the feed. Raises on a data-source failure."""
    s3 = s3 or boto3.client('s3')
    grid = tr_filter_deals(_load_deals_from_s3(), admin=False)
    raw_by_id, companies = _feed_raw_maps(s3)
    restricted = _feed_restricted_ids(s3)
    rows = []
    for g in grid:
        try:
            if (g.get('stage') or '') not in FEED_GRID_STAGES:
                continue
            raw = raw_by_id.get(str(g.get('id')))
            if raw:
                stage_id = (raw.get('deal_stage') or {}).get('id') or raw.get('deal_stage_id')
                if str(stage_id or '') == str(HOLD_STAGE_ID):
                    continue
            cid = _tr_deal_company_id(raw) if raw else None
            if cid is None:
                cid = _tr_deal_company_id(g)
            if cid is not None and cid in restricted:
                continue
            rows.append(feed_row(g, raw, companies.get(cid) if cid is not None else None))
        except Exception as e:
            logger.error(f"data-feed: skipped deal {g.get('id')}: {type(e).__name__}")
    rows.sort(key=lambda r: (r[2].lower(), r[1], r[22]))
    return rows


def feed_csv(rows):
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\r\n', quoting=csv.QUOTE_MINIMAL)
    w.writerow(FEED_HEADER)
    w.writerows(rows)
    return '﻿' + buf.getvalue()


def _feed_not_found():
    return {'statusCode': 404,
            'headers': {'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store'},
            'body': 'Not found'}


def _feed_user_agent(event):
    hdrs = {str(k).lower(): v for k, v in (event.get('headers') or {}).items()}
    rc = event.get('requestContext') or {}
    return str(hdrs.get('user-agent') or (rc.get('http') or {}).get('userAgent') or '')[:300]


def _feed_err(e):
    """Exception type plus the S3 error code when there is one, e.g. 'ClientError AccessDenied'."""
    code = (getattr(e, 'response', None) or {}).get('Error', {}).get('Code')
    return f"{type(e).__name__} {code}" if code else type(e).__name__


def _feed_log(s3, partner, event, row_count, body, now):
    """Compliance log line + first-of-day snapshot. Never raises."""
    day = now.strftime('%Y-%m-%d')
    try:
        key = f"{FEED_LOG_PREFIX}{day}.jsonl"
        try:
            prev = s3.get_object(Bucket=FEED_BUCKET, Key=key)['Body'].read().decode('utf-8')
        except Exception as e:
            if not _dg_missing(e):
                raise
            prev = ''
        line = json.dumps({'ts': now.strftime('%Y-%m-%dT%H:%M:%SZ'), 'partner': partner,
                           'ip': _dg_client_ip(event), 'user_agent': _feed_user_agent(event),
                           'rows': row_count})
        if prev and not prev.endswith('\n'):
            prev += '\n'
        s3.put_object(Bucket=FEED_BUCKET, Key=key, Body=(prev + line + '\n').encode('utf-8'),
                      ContentType='application/x-ndjson')
    except Exception as e:
        logger.error(f"data-feed: log write failed: {_feed_err(e)}")
    slug = feed_slug(partner)
    if (slug, day) in _FEED_SNAPSHOT_DONE:
        return
    try:
        skey = f"{FEED_SNAPSHOT_PREFIX}{slug}/{day}.csv"
        try:
            s3.head_object(Bucket=FEED_BUCKET, Key=skey)
            exists = True
        except Exception as e:
            if not _dg_missing(e) and '404' not in str(e):
                raise
            exists = False
        if not exists:
            s3.put_object(Bucket=FEED_BUCKET, Key=skey, Body=body.encode('utf-8'),
                          ContentType='text/csv; charset=utf-8')
        _FEED_SNAPSHOT_DONE.add((slug, day))
    except Exception as e:
        logger.error(f"data-feed: snapshot write failed: {_feed_err(e)}")


def data_feed_response(event, s3=None, now=None):
    """GET ?view=data-feed&token=... -> CSV, 404 (bad/missing token or no config), 429, 503."""
    qp = event.get('queryStringParameters') or {}
    partner = feed_partner_for(qp.get('token'))
    if not partner:
        logger.info("data-feed: rejected request")
        return _feed_not_found()
    if not feed_rate_ok(partner):
        logger.warning(f"data-feed: rate limit hit for {partner}")
        return {'statusCode': 429,
                'headers': {'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store',
                            'Retry-After': '3600'},
                'body': 'Too many requests'}
    s3 = s3 or boto3.client('s3')
    try:
        rows = feed_rows(s3)
    except Exception as e:
        logger.error(f"data-feed: data unavailable for {partner}: {type(e).__name__}")
        return {'statusCode': 503,
                'headers': {'Content-Type': 'text/plain; charset=utf-8', 'Cache-Control': 'no-store'},
                'body': 'Temporarily unavailable'}
    body = feed_csv(rows)
    _feed_log(s3, partner, event, len(rows), body, now or datetime.now(timezone.utc))
    logger.info(f"data-feed: served {partner} rows={len(rows)}")
    return {'statusCode': 200,
            'headers': {'Content-Type': 'text/csv; charset=utf-8',
                        'Content-Disposition': f'inline; filename="{FEED_FILENAME}"',
                        'Cache-Control': 'no-store'},
            'body': body}


def _feed_read_log(s3, day):
    try:
        text = s3.get_object(Bucket=FEED_BUCKET, Key=f"{FEED_LOG_PREFIX}{day}.jsonl")['Body'].read().decode('utf-8')
    except Exception as e:
        if not _dg_missing(e):
            logger.error(f"data-feed: log read failed: {_feed_err(e)}")
        return []
    out = []
    for ln in text.splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def data_feed_admin_response(event, s3=None, now=None):
    """GET ?view=data-feed-admin&admin_key=... -> JSON status (partner names only)."""
    if not _dg_is_admin(event):
        return _feed_not_found()
    s3 = s3 or boto3.client('s3')
    now = now or datetime.now(timezone.utc)
    partners = sorted(set(feed_tokens().values()))
    try:
        current = len(feed_rows(s3))
    except Exception as e:
        logger.error(f"data-feed: admin row count failed: {type(e).__name__}")
        current = None
    today = _feed_read_log(s3, now.strftime('%Y-%m-%d'))
    entries = today
    if len(entries) < 20:
        entries = _feed_read_log(s3, (now - timedelta(days=1)).strftime('%Y-%m-%d')) + entries
    return _dg_json(200, {
        'partners_configured': len(partners),
        'partners': partners,
        'rows_now': current,
        'rows_served_today': today[-1].get('rows') if today else None,
        'fetches_today': len(today),
        'last_entries': entries[-20:],
    })
# --- end partner data feed ---


# RMS disclosure at the foot of the grid and the Compare page (exact wording, never edit).
DISCLAIMER_HTML = """
            <p>DISCLOSURE: Chad Gracia (“Gracia”) is a principal of The Gracia Group, LLC (“Gracia Group”) and a registered agent of Rainmaker Securities, LLC (“RMS”). Gracia Group is a consulting firm and outside business activity of Gracia. Gracia Group is not affiliated with RMS. Rainmaker Securities, LLC (“RMS”) is a FINRA registered broker-dealer and SIPC member. Find this broker-dealer and its agents on BrokerCheck. Our relationship summary can be found on the RMS website.</p>
            <p>RMS is engaged by its clients to make referrals to buyers or sellers of private securities (“Securities”). If such client closes a Securities transaction with a buyer or seller so referred, RMS is entitled to a success fee from the client. Such success fee may be in the form of cash or in warrants to purchase securities of the client or client's affiliate. RMS or RMS representatives may hold equity in its issuer clients or in the issuers of securities purchased or sold by the parties to a transaction.</p>
            <p>This communication is confidential and is addressed only to its intended recipient. This communication does not represent an offer or solicitation to buy or sell Securities. Such an offer must be made via definitive legal documentation by the seller of securities.</p>
            <p>Investments in the Securities are speculative and involve a high degree of risk. An investor in the Securities should have little to no need for liquidity in the foreseeable future and have sufficient finances to withstand the loss of the entire investment.</p>
            <p>RMS does not recommend the purchase or sale of Securities. Potential buyers or sellers of the Securities should seek professional counsel prior to entering into any transaction.</p>
            <p>Chad Gracia is a registered agent of Rainmaker Securities, LLC (“RMS”) and a principal of Gracia Group. RMS is a FINRA registered broker-dealer and SIPC member. Find RMS and its agents on BrokerCheck. The RMS relationship summary can be found on the RMS website.  RMS is not an affiliate of Gracia Group. All securities transactions conducted by Chad Gracia will be conducted via RMS.</p>
        """
# Top nav + deal switcher styles (grid and Compare page).
PAGE_NAV_CSS = """            .topnav {
                display: flex;
                align-items: center;
                flex-wrap: nowrap;
                gap: 12px;
                padding: 10px 0;
                margin-bottom: 10px;
                border-bottom: 1px solid #ddd;
            }
            .nav-brand {
                display: inline-block;
                background-color: #eef2f6;
                border: 1px solid #d7dee6;
                border-radius: 999px;
                padding: 7px 11px;
                font-size: 13.5px;
                font-weight: 700;
                color: var(--accent, #3d5a73);
                text-decoration: none;
                white-space: nowrap;
                flex-shrink: 0;
            }
            .nav-tabs {
                display: flex;
                align-items: center;
                flex-wrap: nowrap;
                gap: 6px;
                flex: 1;
                min-width: 0;
            }
            .nav-tab {
                display: inline-block;
                background-color: #fff;
                border: 1px solid #ddd;
                border-radius: 999px;
                padding: 7px 11px;
                font-size: 13.5px;
                font-weight: 600;
                color: var(--ink);
                text-decoration: none;
                white-space: nowrap;
            }
            /* Allow wrapping below 1080px. The one-row nav (admin search icon + 2-digit auction count) needs ~954px, so it wraps only when it must. */
            @media (max-width: 1080px) {
                .topnav {
                    flex-wrap: wrap;
                }
                .nav-tabs {
                    flex-wrap: wrap;
                    min-width: auto;
                }
            }
            .nav-addorder {
                flex-shrink: 0;
            }
            .nav-tab:hover {
                background-color: #f0f0f0;
            }
            .nav-tab-active,
            .nav-tab-active:hover {
                background-color: #1a1a1a;
                border-color: #1a1a1a;
                color: #fff;
            }
            .nav-tab-disabled {
                color: #999;
                cursor: default;
            }
            .nav-tab-disabled:hover {
                background-color: #fff;
            }
            .btn.nav-signin {
                background-color: #fff;
                color: var(--ink);
                border: 1px solid #ddd;
                border-radius: 999px;
                padding: 8px 16px;
                font-size: 14px;
                font-weight: 600;
                white-space: nowrap;
                margin-bottom: 0;
                margin-left: auto;
            }
            .btn.nav-signin:hover {
                background-color: #f0f0f0;
            }
            .nav-icon-btn {
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 34px;
                height: 34px;
                background-color: #fff;
                border: 1px solid #ddd;
                border-radius: 999px;
                color: var(--ink);
                cursor: pointer;
                padding: 0;
            }
            .nav-icon-btn:hover {
                background-color: #f0f0f0;
            }
            .deal-switcher-overlay {
                display: none;
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0,0,0,0.5);
                z-index: 2000;
                padding-top: 12vh;
            }
            .deal-switcher-overlay.show {
                display: block;
            }
            .deal-switcher-box {
                background-color: #fff;
                margin: 0 auto;
                width: 90%;
                max-width: 560px;
                border-radius: 8px;
                box-shadow: 0 8px 30px rgba(0,0,0,0.25);
                overflow: hidden;
                font-family: Arial, sans-serif;
            }
            .deal-switcher-input {
                width: 100%;
                box-sizing: border-box;
                border: none;
                border-bottom: 1px solid #ddd;
                padding: 16px 18px;
                font-size: 16px;
                font-family: inherit;
                outline: none;
            }
            .deal-switcher-results {
                max-height: 50vh;
                overflow-y: auto;
            }
            .deal-switcher-row {
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 10px;
                padding: 10px 18px;
                cursor: pointer;
                font-size: 14px;
                color: #333;
            }
            .deal-switcher-row.active {
                background-color: #f0f4f8;
            }
            .deal-switcher-label {
                flex: 1;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }
            .deal-switcher-copy {
                flex-shrink: 0;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 26px;
                height: 26px;
                background: none;
                border: none;
                border-radius: 4px;
                cursor: pointer;
                color: #666;
                padding: 0;
            }
            .deal-switcher-copy:hover {
                background-color: #e2e6ea;
                color: #333;
            }
            .deal-switcher-copy svg {
                width: 14px;
                height: 14px;
                fill: none;
                stroke: currentColor;
                stroke-width: 1.3;
            }
            .deal-switcher-empty {
                padding: 16px 18px;
                color: #888;
                font-size: 14px;
            }
            .navacct {
                position: relative;
                margin-left: auto;
            }
            .navacct-trigger {
                display: inline-block;
                background-color: #fff;
                border: 1px solid #ddd;
                border-radius: 999px;
                padding: 8px 16px;
                font-size: 14px;
                font-weight: 600;
                color: var(--ink);
                cursor: pointer;
                white-space: nowrap;
            }
            .navacct-trigger:hover {
                background-color: #f0f0f0;
            }
            .navacct-menu {
                display: none;
                position: absolute;
                right: 0;
                top: 100%;
                margin-top: 6px;
                background: #fff;
                border-radius: 6px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.15);
                min-width: 220px;
                padding: 6px 0;
                z-index: 50;
            }
            .navacct:hover .navacct-menu, .navacct:focus-within .navacct-menu {
                display: block;
            }
            .navacct-item {
                display: block;
                padding: 9px 16px;
                font-size: 13px;
                color: var(--ink);
                text-decoration: none;
                white-space: nowrap;
            }
            .navacct-item:hover {
                background: #f4f4f4;
            }
"""
GA_HEAD_SNIPPET = """<script async src="https://www.googletagmanager.com/gtag/js?id=G-L9JN3TRR2S"></script>
<script>window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','G-L9JN3TRR2S');</script>"""


# --- Compare offers (shared verbatim: chadgracia/trades and chadgracia/CRMDealDetails) ---
# Which live sell offers in a company can be compared. trades renders the page
# (/?view=compare&company=<id>); CRMDealDetails only decides whether to show its button.
# Same qualifying rules as Blockbook's Compare SPVs, plus direct transfers.
CMP_MIN_OFFERS = 2               # the button and the company list need at least this many
CMP_SIDE_FIELD, CMP_SELL = "custom_label_1958", "5011675"
CMP_STRUCTURE_FIELD, CMP_FUND, CMP_DIRECT = "custom_label_3064360", "5077906", "6250090"
CMP_LAYERS_FIELD = "custom_label_3938743"
CMP_LAYERS = {"7000228": "Single layer", "7000229": "2-layer", "7000230": "3-layer"}
CMP_CP_DIRECT_FIELD, CMP_CP_DIRECT_NO = "custom_label_3065662", "5080987"
CMP_LIVE_STAGES = frozenset({"2109142", "111800", "2381534", "2388323"})   # Inquiry, Firm, Matched, Confirm
CMP_INTERMEDIARY_IDS = frozenset({"6577160", "6888332", "6888333"})        # broker Transactor Types


def cmp_stage(deal):
    st = deal.get("deal_stage")
    sid = st.get("id") if isinstance(st, dict) else None
    return str(sid if sid not in (None, "") else deal.get("deal_stage_id") or "")


def cmp_company_id(deal):
    cid = deal.get("company_id")
    if cid in (None, "") and isinstance(deal.get("company"), dict):
        cid = deal["company"].get("id")
    return "" if cid in (None, "") else str(cid)


def cmp_people(deal):
    """Ids (str) of everyone linked to a deal."""
    raw = list(deal.get("people") or []) or list(deal.get("person_ids") or [])
    pc = deal.get("primary_contact")
    raw += [deal.get("primary_contact_id"), pc if isinstance(pc, dict) else None]
    ids = ((p.get("id") if isinstance(p, dict) else p) for p in raw)
    return {str(i) for i in ids if i not in (None, "")}


def cmp_kind(cf):
    """'spv' | 'direct' | '' (forwards and unknown structures are not compared)."""
    s = _cf_option_ids(cf.get(CMP_STRUCTURE_FIELD))
    if CMP_FUND in s or _cf_option_ids(cf.get(CMP_LAYERS_FIELD)) & set(CMP_LAYERS):
        return "spv"
    return "direct" if CMP_DIRECT in s else ""


def cmp_offers(deals, hidden_ids, intermediary_ids):
    """{company id: [raw deals]} of comparable offers, deals sorted by id. hidden_ids =
    deal ids no buyer may see (Private / Interested-only, transfer-blocked, restricted);
    intermediary_ids = people whose deals come through a broker (left out)."""
    out = {}
    for d in deals or []:
        if not isinstance(d, dict) or d.get("is_archived") or str(d.get("id")) in hidden_ids:
            continue
        cf = d.get("custom_fields")
        if not isinstance(cf, dict) or CMP_SELL not in _cf_option_ids(cf.get(CMP_SIDE_FIELD)):
            continue
        if cmp_stage(d) not in CMP_LIVE_STAGES or not cmp_kind(cf) or not cmp_company_id(d):
            continue
        if CMP_CP_DIRECT_NO in _cf_option_ids(cf.get(CMP_CP_DIRECT_FIELD)) or cmp_people(d) & intermediary_ids:
            continue
        out.setdefault(cmp_company_id(d), []).append(d)
    for rows in out.values():
        rows.sort(key=lambda d: (len(str(d.get("id"))), str(d.get("id"))))
    return out
# --- end compare offers shared block ---


# --- Compare offers page (trades-only): /?view=compare[&company=<id or name>][&deal=<id>] ---
# One page for SPV units and direct transfers. Behind the deal gate: a viewer who is not
# cleared gets the company name, the gate box and fixed placeholders, never a term or a
# count. Fails closed: if visibility, broker or restriction data can't be read, no offers.
# Never on the page: seller or firm names, deal value (our commission), partner fee.
CMP_BANDS = ((1_000_000, 5.0), (5_000_000, 4.0), (10_000_000, 3.5), (None, 2.5))   # RMS commission, % (Blockbook's schedule)
CMP_TIERS = (("Standard", 0), ("Preferred", 10), ("Gold", 15), ("Platinum", 20))   # % off the commission rate
CMP_NET_FIELD, CMP_GROSS_FIELD = "custom_label_3064369", "custom_label_3064339"
CMP_MIN_FIELD, CMP_MAX_FIELD = "custom_label_3065488", "custom_label_3064645"
CMP_UPFRONT_FIELD, CMP_MGMT_FIELD, CMP_CARRY_FIELD = "custom_label_3940560", "custom_label_3940558", "custom_label_3940559"
CMP_CLASS_FIELD = "custom_label_3064330"
CMP_CLASSES = {"5077831": "Common", "5077834": "Preferred", "5077912": "Mixed", "5077915": "Any class"}
CMP_EXEMPTION_FIELD = "custom_label_4006089"
CMP_EXEMPTIONS = {"7200027": "3(c)(1)", "7200028": "3(c)(7)"}
CMP_ROLE_NEW = "7020357"          # GP, syndicating a new allocation: valuation is the round estimate
CMP_AGREEMENT_FIELD, CMP_AGREEMENT_SIGNED = "custom_label_3714334", {"6354277", "6354274"}
CMP_LR_PPS_FIELD, CMP_LR_VAL_FIELD = "custom_label_3064363", "custom_label_3790429"   # company; $ and $B
CMP_BUY = "5077819"
CMP_INTRO_FIELD = "custom_label_4008329"
CMP_INTRO_ACTIVE = {"7207579", "7207580", "7207581", "7207582", "7207583", "7207584"}   # Introduced .. Wired, Stalled
CMP_BEATS_PER_DAY = 5


class CmpUnavailable(Exception):
    pass


def cmp_num(cf, field, positive=False):
    """Number in a custom field, else None. An explicit 0 counts unless positive."""
    v = _cf_scalar(cf, field)
    if isinstance(v, dict):
        v = v.get("value") or v.get("amount") or v.get("number")
    try:
        n = float(str(v).replace(",", "").replace("$", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None
    if n != n or n in (float("inf"), float("-inf")) or n < 0 or (positive and n == 0):
        return None
    return n


def cmp_load():
    """({company id: [deals]}, {deal id: raw}, companies, restricted {id: name}). Raises
    CmpUnavailable when anything that decides what a buyer may see can't be read."""
    try:
        raw, companies = _feed_raw_maps()
        overrides = _load_visibility_overrides()
        restricted = cmp_restricted(companies)
    except Exception as e:
        raise CmpUnavailable(type(e).__name__)
    if dg_people() is None or _people_slim_cache.get("intermediary_ids") is None:
        raise CmpUnavailable("people index")
    if not companies:
        raise CmpUnavailable("companies")
    hidden = set(transferability_unavailable_ids())
    for did, d in raw.items():
        vis = overrides.get(did)
        if vis is None:
            vis = vis_normalize(_cf_scalar(d.get("custom_fields") or {}, VISIBILITY_FIELD))
        if vis in VIS_HIDDEN_FROM_LISTS or cmp_company_id(d) in restricted:
            hidden.add(did)
    offers = cmp_offers(raw.values(), hidden, _people_slim_cache["intermediary_ids"])
    offers = {c: v for c, v in offers.items() if not cmp_company_name(c, companies).endswith("$")}
    return offers, raw, companies, restricted


def cmp_restricted(companies):
    """{company id (str): name}: the shared restricted list plus the flag on the company itself."""
    out = {str(k): v for k, v in restricted_companies().items()}
    out.update({str(k): c.get("name") or "" for k, c in companies.items() if rs_flagged(c.get("custom_fields"))})
    return out


def cmp_company_name(cid, companies):
    try:
        return str((companies.get(int(cid)) or {}).get("name") or "").strip()
    except (TypeError, ValueError):
        return ""


def cmp_find_company(param, companies):
    """Company id (str) for ?company=<id or exact name>, else ''."""
    p = " ".join(str(param or "").split())
    if p.isdigit():
        return p if int(p) in companies else ""
    low = p.lower()
    return next((str(cid) for cid, c in companies.items() if low and str(c.get("name") or "").strip().lower() == low), "")


def cmp_ref_valuation(vals):
    """Valuation the exit multiples apply to: the most common one offered (ties: lowest)."""
    vals = [round(v, 4) for v in vals if v]
    return max(sorted(set(vals)), key=vals.count) if vals else None


def cmp_rows(deals, company):
    """(rows for the page's script, reference valuation in $B or None). Valuation: an SPV's
    Est. Valuation, else its price against the last round; a direct offer's price against
    the last round, else Est. Valuation. A gross price already includes our commission."""
    ccf = (company or {}).get("custom_fields") or {}
    pps, lrv = cmp_num(ccf, CMP_LR_PPS_FIELD, True), cmp_num(ccf, CMP_LR_VAL_FIELD, True)
    updated_map = _load_pipeline_updated_at()
    rows, spv_n, dir_n = [], 0, 0
    for d in deals:
        cf = d["custom_fields"]
        kind = cmp_kind(cf)
        if kind == "spv":
            spv_n += 1
            label = f"SPV {spv_n}"
        else:
            dir_n += 1
            label = f"Direct {dir_n}"
        net, gross = cmp_num(cf, CMP_NET_FIELD, True), cmp_num(cf, CMP_GROSS_FIELD, True)
        est = cmp_num(cf, EST_VAL_FIELD, True)
        if kind == "spv":
            price, basis = (net, "net") if net else (gross, "gross") if gross else (None, "")
        else:
            price, basis = (gross, "gross") if gross else (net, "net") if net else (None, "")
        from_price = price / pps * lrv if price and pps and lrv else None
        val = (est or from_price) if kind == "spv" else (from_price or est)
        used_price = bool(val) and val is from_price
        up, mg, ca = (cmp_num(cf, f) for f in (CMP_UPFRONT_FIELD, CMP_MGMT_FIELD, CMP_CARRY_FIELD))
        blanks = sum(x is None for x in (up, mg, ca))
        layers = _cf_option_ids(cf.get(CMP_LAYERS_FIELD))
        cls = next((CMP_CLASSES[i] for i in sorted(_cf_option_ids(cf.get(CMP_CLASS_FIELD))) if i in CMP_CLASSES), "")
        rows.append({
            "id": str(d.get("id")), "label": label, "kind": kind, "cls": cls,
            "price": round(price, 2) if price else None, "basis": basis, "val": val,
            "round": kind == "spv" and CMP_ROLE_NEW in _cf_option_ids(cf.get(SELLER_ROLE_FIELD)),
            # Commission goes on top unless the entry price already includes it.
            "comm": not (basis == "gross" and (used_price or (kind == "direct" and not val))),
            "up": up if kind == "spv" else 0, "mg": mg if kind == "spv" else 0, "ca": ca if kind == "spv" else 0,
            "fees": "" if kind == "direct" or not blanks else "none" if blanks == 3 else "partial",
            "min": cmp_num(cf, CMP_MIN_FIELD, True), "max": cmp_num(cf, CMP_MAX_FIELD, True),
            "layers": next((CMP_LAYERS[i] for i in sorted(layers) if i in CMP_LAYERS), ""),
            "ex": next((CMP_EXEMPTIONS[i] for i in _cf_option_ids(cf.get(CMP_EXEMPTION_FIELD)) if i in CMP_EXEMPTIONS), "")
                  if kind == "spv" else "",
            "unconf": _unconfirmed_since(d.get("id"), updated_map) or "",
            "bsa": not (_cf_option_ids(cf.get(CMP_AGREEMENT_FIELD)) & CMP_AGREEMENT_SIGNED),
            "rel": False,
        })
    ref = (cmp_ref_valuation([r["val"] for r in rows if not r["unconf"]])
           or cmp_ref_valuation([r["val"] for r in rows]) or lrv)
    # Priced direct offers with no last-round share price: comparable with each other
    # by price alone, never with an SPV.
    loose = [r for r in rows if r["kind"] == "direct" and r["price"] and not r["val"]]
    base = min((r["price"] for r in loose), default=None)
    for r in loose:
        r["rel"], r["val"] = True, (ref or 1.0) * r["price"] / base
    return rows, ref


def cmp_viewer_pids(event):
    """Pipeline people (str ids) behind this request: signed-in email and personal link."""
    people = dg_people()
    if people is None:
        raise CmpUnavailable("people index")
    email = (_read_identity_email(event) or "").strip().lower()
    pids = {str(p) for p in (people[0].get(email) or ())} if email else set()
    vp = dg_view_pid(event)
    return pids | ({str(vp)} if vp else set())


def cmp_live_intro(raw_deals, cid, pids):
    """True when the viewer (or a colleague at the same company) is the buyer on a live
    introduction for this company: they may not shop the other offers meanwhile."""
    if not pids:
        return False
    recs = (dg_people() or ({}, {}, None))[1]
    firms = {(recs.get(p) or ("",) * 4)[3].strip().lower() for p in pids} - {""}

    def mine(p):
        return p in pids or (recs.get(p) or ("",) * 4)[3].strip().lower() in firms
    mine_deals = [d for d in raw_deals if cmp_company_id(d) == cid and isinstance(d.get("custom_fields"), dict)
                  and any(mine(p) for p in cmp_people(d))]
    selling = any(CMP_SELL in _cf_option_ids(d["custom_fields"].get(CMP_SIDE_FIELD)) for d in mine_deals)
    for d in mine_deals:
        cf = d["custom_fields"]
        if (CMP_BUY not in _cf_option_ids(cf.get(CMP_SIDE_FIELD)) or d.get("is_archived")
                or not _cf_option_ids(cf.get(CMP_INTRO_FIELD)) & CMP_INTRO_ACTIVE):
            continue
        pc = d.get("primary_contact_id") or (d.get("primary_contact") or {}).get("id")
        if mine(str(pc)) if pc else not selling:
            return True
    return False


def _cmp_page(event, title, body, is_admin, status=200):
    ga = '' if is_admin else GA_HEAD_SNIPPET
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">{ga}
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="robots" content="noindex">
<title>{html_mod.escape(title)}</title>
<link rel="icon" type="image/png" href="https://pre-ipo.graciagroup.com/favicon.png">
<link rel="stylesheet" href="https://s3.us-east-1.amazonaws.com/main.css/master.css">
<style>body{{max-width:1200px;margin:0 auto;padding:20px}}
{PAGE_NAV_CSS}{CMP_CSS}</style></head><body>
{_render_top_nav(event, is_admin)}
<main class="cmp">{body}</main>
<hr><div id="disclaimer">{DISCLAIMER_HTML}</div>
{_render_deal_switcher_modal(is_admin)}
</body></html>"""
    return {'statusCode': status, 'body': page,
            'headers': {'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'private, no-store',
                        'X-Robots-Tag': 'noindex'}}


def _cmp_message(event, name, text, is_admin, extra='', status=200):
    esc = html_mod.escape
    title = f"Compare {name} offers" if name else "Compare offers"
    return _cmp_page(event, title, f'<h1>{esc(title)}</h1><p class="cmp-lead">{esc(text)}</p>{extra}', is_admin, status)


def compare_page(event):
    qp = event.get('queryStringParameters') or {}
    is_admin = _dg_is_admin(event)
    gated, state, preview = dg_decide(event, qp, is_admin)
    if preview:
        is_admin = False
    if gated:
        logger.info(f"deal-gate: terms withheld ({state})")
        if state == 'pending' and not preview:
            dg_queue_signup(event)
    esc = html_mod.escape
    all_link = '<p><a class="cmp-btn" href="/?view=compare">Compare another company</a></p>'
    try:
        if gated:       # company names only: no deal or people data is read for the page
            try:
                offers, raw, companies = {}, {}, _feed_raw_maps()[1]
                restricted = cmp_restricted(companies)
            except Exception as e:
                raise CmpUnavailable(type(e).__name__)
        else:
            offers, raw, companies, restricted = cmp_load()
        param = (qp.get('company') or '').strip()
        cid = cmp_find_company(param, companies) if param else ''
        name = cmp_company_name(cid, companies) if cid else ''
        if cid and (cid in restricted or name.lower() in restricted_names()):
            return _cmp_message(event, name, "This company is restricted. No offers are shown.", is_admin, all_link)
        if param and not cid:
            return _cmp_message(event, '', "We couldn't find that company.", is_admin, all_link, 404)
        pids = set() if (is_admin or preview or gated) else cmp_viewer_pids(event)
        if gated:
            tok = dg_box_token(event, preview, qp) if state in ('pending', 'blocked') else None
            box = dg_gate_box(state, DG_SITE + dg_current_path(event, '/'), tok)
            ph = ''.join(f'<li class="cmp-row"><div class="cmp-rank">{i}</div><div class="cmp-main"><b>{dg_ph("Offer")}</b>'
                         f'<div class="cmp-terms">{dg_ph("Xxxxxx xxxx xxxxxx")}</div></div>'
                         f'<div class="cmp-fig"><strong>{dg_ph("0.00x")}</strong></div></li>' for i in (1, 2, 3))
            h = f"Compare {name} offers" if name else "Compare offers"
            return _cmp_page(event, h, f'<h1>{esc(h)}</h1><p class="cmp-lead">SPVs and direct transfers side by side, '
                             f'with every fee counted.</p>{box}<ol class="cmp-list" aria-hidden="true">{ph}</ol>', False)
        if not cid:
            items = sorted(((cmp_company_name(c, companies), c, v) for c, v in offers.items() if len(v) >= CMP_MIN_OFFERS),
                           key=lambda t: t[0].lower())

            def counts(v):
                s = sum(cmp_kind(d["custom_fields"]) == "spv" for d in v)
                n = len(v) - s
                return " · ".join(x for x in (f"{s} SPV{'s' * (s != 1)}" if s else "", f"{n} direct" if n else "") if x)
            lis = ''.join(f'<li data-n="{esc(n.lower(), quote=True)}"><a href="/?view=compare&amp;company={c}">'
                          f'<b>{esc(n)}</b><span>{counts(v)}</span></a></li>' for n, c, v in items if n)
            return _cmp_page(event, "Compare offers", '<h1>Compare offers</h1><p class="cmp-lead">Companies with more than '
                             'one live offer. Pick one to see which works out best for your size.</p>'
                             '<input id="cmp-find" type="search" placeholder="Find a company" aria-label="Find a company">'
                             f'<ul class="cmp-index">{lis}</ul><script>{CMP_INDEX_JS}</script>', is_admin)
        if cmp_live_intro(raw.values(), cid, pids):
            return _cmp_message(event, name, f"You're already in a deal on {name}. Other offers are hidden while it's in "
                                "progress. Contact Chad about your current deal.", is_admin, all_link)
        deals = offers.get(cid) or []
        if not deals:
            return _cmp_message(event, name, "There are no live offers to compare right now.", is_admin, all_link)
        rows, ref = cmp_rows(deals, companies.get(int(cid)))
    except CmpUnavailable as e:
        logger.error(f"compare: unavailable ({e})")
        return _cmp_message(event, '', "Offers are being updated. Please check back shortly.", is_admin, '', 503)
    here = str(qp.get('deal') or '')
    data = {"rows": rows, "ref": ref, "company": cid, "bands": CMP_BANDS, "tiers": CMP_TIERS,
            "deal": here if any(r["id"] == here for r in rows) else ""}
    blob = json.dumps(data).replace("<", "\\u003c").replace("\u2028", "").replace("\u2029", "")
    body = (CMP_BODY_HTML.replace("__NAME__", esc(name))
            + f'<script type="application/json" id="cmp-data">{blob}</script><script>{CMP_JS}</script>')
    return _cmp_page(event, f"Compare {name} offers", body, is_admin)


def compare_beat(event, s3=None, ses=None, now=None):
    """POST /?view=compare-beat: a cleared viewer asks Chad to beat an outside offer. One
    plain email to Chad, at most CMP_BEATS_PER_DAY per viewer per day. Writes nothing to
    Pipeline."""
    now = time.time() if now is None else now
    if not _dg_same_site(event):
        return _dg_json(403, {'error': 'Forbidden'})
    is_admin = _dg_is_admin(event)
    if dg_decide(event, {}, is_admin)[0]:
        return _dg_json(403, {'error': 'Forbidden'})
    p = _dg_body_params(event)
    fields = {}
    for k, cap in (('up', 50), ('mg', 50), ('ca', 50), ('cm', 50), ('val', 100000), ('amount', 1e10), ('exit', 1000), ('years', 100)):
        n = cmp_num({'x': p.get(k)}, 'x')
        if n is None and p.get(k) not in (None, '', 'null') or (n is not None and n > cap):
            return _dg_json(400, {'error': 'Please check the numbers.'})
        fields[k] = n
    name = dg_clean_field(p.get('name'), 40)
    if not name:
        return _dg_json(400, {'error': 'Please name the offer.'})
    try:
        offers, raw, companies, restricted = cmp_load()
        cid = cmp_find_company(p.get('company'), companies)
        if cid not in offers or cid in restricted:
            return _dg_json(404, {'error': 'No live offers for this company.'})
        pids = set() if is_admin else cmp_viewer_pids(event)
        if cmp_live_intro(raw.values(), cid, pids):
            return _dg_json(409, {'error': "You're already in a deal on this company. Contact Chad about it."})
    except CmpUnavailable:
        return _dg_json(503, {'error': 'Could not send right now. Please try again.'})
    email = _read_identity_email(event) or ''
    who = 'admin' if is_admin else (email or ','.join(sorted(pids)))
    if not who:
        return _dg_json(403, {'error': 'Please sign in first.'})
    s3 = s3 or boto3.client('s3')
    day = datetime.fromtimestamp(now, timezone.utc).strftime('%Y%m%d')
    if not _dg_rate_hit(s3, f"{DG_REQUESTS_PREFIX}comparebeat/{day}/{_dg_hash(who)}.json", CMP_BEATS_PER_DAY):
        return _dg_json(429, {'error': 'Already sent. Chad will be in touch.'})
    recs = dg_people()[1]
    co = cmp_company_name(cid, companies)

    def show(k, unit):
        return "not given" if fields[k] is None else f"{fields[k]:g}{unit}"
    lines = [f"Buyer: {', '.join(recs[x][2] for x in sorted(pids) if x in recs) or who}"]
    if email:
        lines.append(f"Email: {email}")
    lines += [f"Pipeline: https://app.pipelinecrm.com/people/{x}" for x in sorted(pids)]
    lines += ["", "OUTSIDE OFFER (entered by the buyer, not verified)", f"Name: {name}",
              f"Upfront {show('up', '%')} / management {show('mg', '%')} a year / carry {show('ca', '%')}",
              f"Their broker's commission: {show('cm', '%')}",
              f"Valuation: {'same as ours' if fields['val'] is None else '$%gB' % fields['val']}",
              "", f"Compared at ${fields['amount'] or 0:,.0f}, {fields['exit'] or 0:g}x exit, {fields['years'] or 0:g} years.",
              f"Compare page: {DG_SITE}/?view=compare&company={cid}"]
    try:
        (ses or boto3.client('ses', region_name='us-east-1')).send_email(
            Source=DG_EMAIL_FROM, Destination={'ToAddresses': [DG_EMAIL_REPLY_TO]},
            Message={'Subject': {'Data': f"{co}: buyer asks you to beat outside terms", 'Charset': 'UTF-8'},
                     'Body': {'Text': {'Data': "\n".join(lines) + "\n", 'Charset': 'UTF-8'}}})
    except Exception as e:
        logger.warning(f"compare: beat email failed ({type(e).__name__})")
        return _dg_json(502, {'error': 'Could not send right now. Please try again.'})
    return _dg_json(200, {'ok': True})


CMP_INDEX_JS = """(function(){var q=document.getElementById('cmp-find');q.addEventListener('input',function(){
var s=q.value.trim().toLowerCase();document.querySelectorAll('.cmp-index li').forEach(function(l){
l.hidden=s&&l.getAttribute('data-n').indexOf(s)<0;});});})();"""

CMP_CSS = """
.cmp{--ink:#1f2328;--mut:#5b6472;--line:#dcd8ce;--acc:var(--accent,#3a5a75);--soft:#faf8f3;color:var(--ink);margin:28px 0 40px;font-size:15px;line-height:1.5}
.cmp [hidden]{display:none!important}
.cmp h1{font-size:30px;line-height:1.2;margin:0 0 6px;text-wrap:balance}
.cmp-lead{color:var(--mut);margin:0 0 22px;max-width:64ch}
.cmp-ctl{display:flex;flex-wrap:wrap;gap:18px 28px;align-items:flex-end;padding:18px 20px;background:var(--soft);border:1px solid var(--line);border-radius:10px}
.cmp-ctl fieldset,.cmp-ctl label{border:0;margin:0;padding:0;display:flex;flex-direction:column;gap:6px;font-size:13px;color:var(--mut);min-width:0}
.cmp-ctl legend{padding:0;margin-bottom:6px}.cmp-ctl label,.cmp-ctl legend,.cmp-add label,.cmp-ctl select,.cmp-ctl input{font-weight:400}
.cmp input[type=text],.cmp input[type=search],.cmp select{font:inherit;font-size:16px;height:40px;padding:0 12px;border:1px solid #bdb8ab;border-radius:7px;background:#fff;color:var(--ink);box-sizing:border-box}
.cmp input:focus-visible,.cmp select:focus-visible,.cmp button:focus-visible,.cmp a:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
#cmp-amt{width:132px;font-variant-numeric:tabular-nums}
.cmp-seg{display:inline-flex;border:1px solid #bdb8ab;border-radius:7px;overflow:hidden;background:#fff}
.cmp-seg button{font:inherit;font-size:14px;height:38px;padding:0 13px;border:0;border-left:1px solid #dcd8ce;background:none;color:var(--ink);cursor:pointer;white-space:nowrap}
.cmp-seg button:first-child{border-left:0}
.cmp-seg button[aria-pressed=true]{background:var(--acc);color:#fff}
.cmp-sum{margin:22px 0 12px;font-size:17px;max-width:70ch}
.cmp-list{list-style:none;margin:0;padding:0}
.cmp-row{display:grid;grid-template-columns:44px minmax(0,1fr) 210px 104px;gap:8px 20px;align-items:center;padding:18px 16px;border-bottom:1px solid var(--line)}
.cmp-row:first-child{border-top:1px solid var(--line)}
.cmp-row.top{background:var(--soft)}
.cmp-row.mine{background:#eef3f7}
.cmp-rank{font-size:22px;font-weight:600;color:var(--mut);text-align:center;font-variant-numeric:tabular-nums}
.top .cmp-rank{color:var(--acc)}
.cmp-main b{font-size:16px}
.cmp-tag{display:inline-block;margin-left:8px;font-size:12.5px;color:var(--mut)}
.cmp-tag.best{color:#fff;background:var(--acc);border-radius:4px;padding:1px 7px}
.cmp-terms{color:var(--mut);font-size:14px;margin-top:3px}
.cmp-terms span{white-space:nowrap}
.cmp-note{font-size:13px;color:#8a4b12;margin-top:3px}
.cmp-fig strong{font-size:21px;font-variant-numeric:tabular-nums}
.cmp-fig small{display:block;color:var(--mut);font-size:13px;font-variant-numeric:tabular-nums}
.cmp-bar{height:5px;border-radius:3px;background:#e6e2d8;margin:5px 0}
.cmp-bar i{display:block;height:100%;border-radius:3px;background:var(--acc)}
.cmp-act{text-align:right;font-size:14px}.cmp-act a{color:var(--acc)}
.cmp-act button{text-align:inherit;font:inherit;font-size:14px;color:var(--acc);background:none;border:0;padding:4px 0;cursor:pointer;text-decoration:underline}
.cmp h2{font-size:16px;margin:28px 0 8px}
.cmp-off .cmp-row{padding:13px 16px;grid-template-columns:minmax(0,1fr) 104px}
.cmp-btn{display:inline-flex;align-items:center;min-height:40px;padding:0 16px;border:1px solid var(--acc);border-radius:7px;background:#fff;color:var(--acc);font:inherit;font-size:14px;font-weight:600;text-decoration:none;cursor:pointer}
.cmp-add{margin:22px 0}
.cmp-add form{display:flex;flex-wrap:wrap;gap:12px 14px;align-items:flex-end;margin-top:12px;padding:16px;border:1px solid var(--line);border-radius:10px}
.cmp-add label{display:flex;flex-direction:column;gap:5px;font-size:13px;color:var(--mut)}
.cmp-add input{width:128px}.cmp-add label:first-child input{width:200px}
.cmp-msg{font-size:14px;color:#8a4b12;flex-basis:100%;margin:0}
.cmp-legal{margin:20px 0 0;padding:14px 18px;border:1px solid #b9a27a;border-radius:8px;background:#fff;font-size:15px;max-width:none}
.cmp-legal p{margin:0}.cmp-legal p+p{margin-top:4px}
.cmp-info{margin-top:28px;padding-top:4px;border-top:1px solid var(--line);font-size:14px;max-width:80ch}.cmp-info p{margin:0 0 10px}
.cmp-fine{font-size:13px;color:var(--mut);max-width:76ch}
.cmp-index{list-style:none;padding:0;margin:18px 0;columns:2;column-gap:32px}
.cmp-index li{break-inside:avoid;border-bottom:1px solid var(--line)}
.cmp-index a{display:flex;justify-content:space-between;gap:12px;padding:12px 4px;color:var(--ink);text-decoration:none}
.cmp-index a:hover b{text-decoration:underline}.cmp-index span{color:var(--mut);font-size:14px;white-space:nowrap}
#cmp-find{width:100%;max-width:360px}
@media (max-width:760px){.cmp-terms span{white-space:normal}.cmp h1{font-size:25px}.cmp-ctl{padding:16px;gap:16px}
.cmp-row{grid-template-columns:30px minmax(0,1fr);padding:16px 8px;align-items:start}.cmp-fig,.cmp-act{grid-column:2}.cmp-act{text-align:left}
.cmp-off .cmp-row{grid-template-columns:minmax(0,1fr)}.cmp-off .cmp-act{grid-column:1}.cmp-index{columns:1}}
"""

CMP_BODY_HTML = """<h1>Compare __NAME__ offers</h1>
<p class="cmp-lead">Set your size and preferences. The page estimates how each offer's fees and our commission would affect the result under assumptions you choose.</p>
<noscript><p>This page needs JavaScript to compare offers.</p></noscript>
<div class="cmp-ctl">
<label>You invest<input id="cmp-amt" type="text" inputmode="decimal" autocomplete="off" value="$100,000"></label>
<fieldset id="cmp-kind-f"><legend>Structure</legend><div class="cmp-seg" id="cmp-kind"></div></fieldset>
<label id="cmp-cls-f">Share class<select id="cmp-cls"></select></label>
<label id="cmp-lay-f">SPV layers<select id="cmp-lay"><option value="">Any</option><option value="1">Single layer only</option></select></label>
<fieldset><legend>Assumed exit value</legend><div class="cmp-seg" id="cmp-x"></div></fieldset>
<label>Assumed years to exit<select id="cmp-y"></select></label>
<label>Your client tier<select id="cmp-t"></select></label>
</div>
<div class="cmp-legal" role="note"><p><strong>Hypothetical illustration. For educational and informational purposes only.</strong></p>
<p>These figures are mathematical estimates based on the assumptions you choose. They do not reflect actual investment results, do not predict how any investment will perform and are not guarantees of future results. Real returns may be much lower, and you could lose your entire investment.</p></div>
<p class="cmp-sum" id="cmp-sum" aria-live="polite"></p>
<ol class="cmp-list" id="cmp-list"></ol>
<div id="cmp-off" class="cmp-off"></div>
<div class="cmp-add"><button type="button" class="cmp-btn" id="cmp-add">Add an offer you've seen elsewhere</button>
<form id="cmp-form" hidden autocomplete="off">
<label>Name<input name="name" type="text" maxlength="40"></label>
<label>Upfront fee %<input name="up" type="text" inputmode="decimal"></label>
<label>Management fee % a year<input name="mg" type="text" inputmode="decimal"></label>
<label>Carry %<input name="ca" type="text" inputmode="decimal"></label>
<label>Broker commission %<input name="cm" type="text" inputmode="decimal"></label>
<label>Valuation, $B (optional)<input name="val" type="text" inputmode="decimal"></label>
<button class="cmp-btn" type="submit">Compare it</button>
<p class="cmp-msg" id="cmp-msg" hidden></p></form>
<p class="cmp-fine">Offers you add stay in this browser. We only see one if you ask us to beat it.</p></div>
<section class="cmp-info" aria-labelledby="cmp-info-h"><h2 id="cmp-info-h">Important information about these estimates</h2>
<p><strong>How the estimate is calculated.</strong> Your investment buys in at the offer's valuation. The calculation applies the exit value you chose, then subtracts the seller's upfront fee, yearly management fee and carry. The result is divided by everything you pay, including our commission. For SPVs, our commission is added on top. A direct transfer has no fund fees, and a gross price already includes our commission. <span id="cmp-ref"></span></p>
<p><strong>Assumptions and limits.</strong> You choose the exit value and timing. They are not forecasts, and the page makes no statement about how likely they are. Many private companies never reach an exit, or exit below their last valuation. The calculation assumes one full exit on the date you choose and fees charged as listed. It leaves out taxes, future dilution, issuer transfer fees, other vehicle expenses, and the preference that preferred shares may have over common shares. Results will vary with each use and over time.</p>
<p><strong>Where the terms come from.</strong> Prices, valuations and fees come from sellers or public sources and may be incomplete, out of date or not independently verified. Actual fees may vary during onboarding. The final offering documents control.</p>
<p><strong>Which offers are included.</strong> Only current offers available through us are compared, plus any you add yourself. Other investments not shown may have similar or better characteristics. The order comes only from the calculation. It is not a recommendation or an opinion on the quality of any offer. We receive a commission if you complete a transaction.</p>
<p><strong>Not advice or an offer.</strong> Nothing here is investment, legal or tax advice, or an offer to buy or sell securities. Private company investments are speculative and illiquid and are only for investors who can afford a total loss. Please consult your own advisers before investing.</p></section>
"""

CMP_JS = r"""
// @@CORE_BEGIN
function cmpRate(amount, bands, discount){
  for(var i=0;i<bands.length;i++){ if(bands[i][0]===null||amount<=bands[i][0]) return bands[i][1]*(1-discount/100)/100; }
  return 0;
}
function cmpCalc(r, s){
  // s: amount, exit, years, ref, rate. Returns what goes in, what comes back, and the ratio.
  var i=s.amount, ratio=(s.ref&&r.val)?s.ref/r.val:1;
  var exit=i*(1-(r.up||0)/100)*s.exit*ratio, mgmt=i*(r.mg||0)/100*s.years;
  var carry=(r.ca||0)/100*Math.max(exit-mgmt-i,0);
  var paid=i*(1+(r.cm!==undefined?(r.cm||0)/100:(r.comm?s.rate:0)));
  var back=Math.max(exit-mgmt-carry,0);
  return {paid:paid, back:back, mult:back/paid};
}
function cmpStatus(r, s){
  if(r.mine) return '';
  if(r.unconf) return 'unconf';
  if(r.fees==='none') return 'fees';
  if(r.kind==='direct'&&!r.price&&!r.val) return 'price';
  if(r.rel&&s.kind!=='direct') return 'rel';
  if(r.min&&s.amount<r.min) return 'min';
  if(r.max&&s.amount>r.max) return 'max';
  return '';
}
function cmpRank(rows, s){
  var on=[], off=[];
  rows.forEach(function(r){
    if(!r.mine){
      if(s.kind!=='all'&&r.kind!==s.kind) return;
      if(s.cls&&r.cls!==s.cls&&r.cls!=='Any class'&&r.cls!=='Mixed'&&r.cls!=='') return;
      if(s.single&&r.kind==='spv'&&r.layers!=='Single layer') return;
    }
    var st=cmpStatus(r,s), o={r:r, st:st, c:cmpCalc(r,s)};
    (st?off:on).push(o);
  });
  on.forEach(function(o){o.k=Math.round(o.c.mult*1000);});
  on.sort(function(a,b){return b.k-a.k||a.c.paid-b.c.paid;});
  on.forEach(function(o){o.rank=1+on.filter(function(x){return x.k>o.k;}).length;});
  var ord={min:0,max:0,rel:1,price:2,fees:2,unconf:3};
  off.sort(function(a,b){return ord[a.st]-ord[b.st];});
  return {on:on, off:off};
}
function cmpMoneyIn(t){
  var m=/^(\d+(?:\.\d*)?|\.\d+)([km]?)$/.exec(String(t||'').toLowerCase().replace(/[$,\s]/g,''));
  if(!m) return null;
  var v=Math.round(parseFloat(m[1])*({k:1e3,m:1e6}[m[2]]||1));
  return v>0?v:null;
}
// @@CORE_END
(function(){
  var D=JSON.parse(document.getElementById('cmp-data').textContent), $=function(i){return document.getElementById(i);};
  var kinds={}; D.rows.forEach(function(r){kinds[r.kind]=(kinds[r.kind]||0)+1;});
  var from=D.rows.filter(function(r){return r.id===D.deal;})[0], both=kinds.spv&&kinds.direct;
  var KEY='gg-compare', MKEY='gg-compare-mine:'+D.company;
  function load(k,d){try{return JSON.parse(localStorage.getItem(k))||d;}catch(e){return d;}}
  function save(k,v){try{localStorage.setItem(k,JSON.stringify(v));}catch(e){}}
  var p=load(KEY,{}), mine=load(MKEY,[]); if(!Array.isArray(mine)) mine=[];
  var s={amount:p.amount>0?p.amount:100000, kind:both?'all':(kinds.spv?'spv':'direct'), cls:'', single:false,
         exit:[0.5,1,2,5,10].indexOf(p.exit)>=0?p.exit:2, years:p.years>=1&&p.years<=10?p.years:5,
         tier:D.tiers[p.tier]?p.tier:0, ref:D.ref||1};
  if(from&&kinds[from.kind]>1&&both) s.kind=from.kind;
  if(from&&from.min>s.amount) s.amount=from.min;
  function esc(t){return String(t).replace(/[&<>"']/g,function(c){return '&#'+c.charCodeAt(0)+';';});}
  function usd(v){return '$'+Math.round(v).toLocaleString('en-US');}
  function short(v){function f(n,u){return '$'+String(Math.round(n*100)/100)+u;}
    return v>=1e6?f(v/1e6,'M'):v>=1e3?f(v/1e3,'K'):usd(v);}
  function bn(v){return v>=1?'$'+(Math.round(v*100)/100)+'B':'$'+Math.round(v*1000)+'M';}
  function pct(v){return v===null||v===undefined?'unknown':(Math.round(v*100)/100)+'%';}
  function seg(el,opts,get,set){el.innerHTML=opts.map(function(o){return '<button type="button" data-v="'+o[0]+'">'+o[1]+'</button>';}).join('');
    el.addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;set(b.getAttribute('data-v'));draw();});
    el._sync=function(){[].forEach.call(el.children,function(b){b.setAttribute('aria-pressed',String(b.getAttribute('data-v')===String(get())));});};}
  seg($('cmp-kind'),[['all','All'],['spv','SPVs'],['direct','Direct']],function(){return s.kind;},function(v){s.kind=v;});
  seg($('cmp-x'),[[0.5,'0.5x'],[1,'1x'],[2,'2x'],[5,'5x'],[10,'10x']],function(){return s.exit;},function(v){s.exit=+v;});
  $('cmp-kind-f').hidden=!both;
  var cls=[]; D.rows.forEach(function(r){if((r.cls==='Common'||r.cls==='Preferred')&&cls.indexOf(r.cls)<0)cls.push(r.cls);});
  $('cmp-cls').innerHTML='<option value="">Any</option>'+cls.sort().map(function(c){return '<option>'+c+'</option>';}).join('');
  $('cmp-cls-f').hidden=cls.length<2;
  var lay={}; D.rows.forEach(function(r){if(r.kind==='spv')lay[r.layers]=1;});
  var layMix=lay['Single layer']&&Object.keys(lay).length>1;
  for(var y='',n=1;n<=10;n++) y+='<option>'+n+'</option>';
  $('cmp-y').innerHTML=y;
  $('cmp-t').innerHTML=D.tiers.map(function(t,i){return '<option value="'+i+'">'+t[0]+'</option>';}).join('');
  $('cmp-y').value=s.years; $('cmp-t').value=s.tier; $('cmp-amt').value=usd(s.amount);
  $('cmp-ref').textContent=D.ref?'Exit values are multiples of '+bn(D.ref)+', a typical valuation among these offers.':'';
  function amt(final){var v=cmpMoneyIn($('cmp-amt').value);if(v){s.amount=v;draw();}if(final)$('cmp-amt').value=usd(s.amount);}
  $('cmp-amt').addEventListener('input',function(){amt(false);}); $('cmp-amt').addEventListener('change',function(){amt(true);});
  $('cmp-cls').addEventListener('change',function(){s.cls=this.value;draw();});
  $('cmp-lay').addEventListener('change',function(){s.single=!!this.value;draw();});
  $('cmp-y').addEventListener('change',function(){s.years=+this.value;draw();});
  $('cmp-t').addEventListener('change',function(){s.tier=+this.value;draw();});
  function terms(r){
    var t=[];
    if(r.mine){t.push((r.val?bn(r.val):'same')+' valuation');}
    else if(r.kind==='direct'){
      if(r.price) t.push('$'+r.price.toFixed(2)+' a share'+(r.basis==='net'?' plus commission':''));
      if(r.val&&!r.rel) t.push((r.price?'about ':'')+bn(r.val)+' valuation');
    } else t.push(r.val?(r.round?'round est. ':'')+bn(r.val)+' valuation':'valuation not given');
    if(r.mine||r.kind==='spv') t.push(r.fees==='none'?'fees not given':'fees '+pct(r.up)+' upfront, '+pct(r.mg)+' a year, '+pct(r.ca)+' carry');
    if(!r.mine) t.push(r.cls||'class not given'); if(r.layers) t.push(r.layers); if(r.ex) t.push(r.ex);
    if(r.min||r.max) t.push(r.min&&r.max&&r.min!==r.max?short(r.min)+' to '+short(r.max):r.min&&r.max?short(r.min):r.min?'from '+short(r.min):'up to '+short(r.max));
    return '<div class="cmp-terms">'+t.map(function(x){return '<span>'+esc(x)+'</span>';}).join(' · ')+'</div>';
  }
  function name(r){return '<b>'+esc(r.mine?r.name:r.kind==='spv'?r.label:r.label+' transfer')+'</b>'+(r.id&&r.id===D.deal?'<span class="cmp-tag">The deal you were viewing</span>':'')+(r.mine?'<span class="cmp-tag">Added by you</span>':'');}
  function notes(r){var o='';
    if(r.fees==='partial') o+='<div class="cmp-note">Some fees not confirmed. Missing ones count as 0%.</div>';
    if(!r.mine&&!r.val) o+='<div class="cmp-note">Compared as if at the same valuation as the others.</div>';
    if(!r.mine&&r.bsa) o+='<div class="cmp-note" style="color:#5b6472">You’d sign a buy-side agreement with us to proceed.</div>';
    return o;}
  function link(r,t){return '<a href="/deal/'+encodeURIComponent(r.id)+'">'+t+'</a>';}
  function draw(){
    s.rate=cmpRate(s.amount,D.bands,D.tiers[s.tier][1]);
    save(KEY,{amount:s.amount,exit:s.exit,years:s.years,tier:s.tier});
    $('cmp-kind')._sync(); $('cmp-x')._sync(); $('cmp-lay-f').hidden=!layMix||s.kind==='direct';
    if(s.kind==='direct'){s.single=false;$('cmp-lay').value='';}
    var res=cmpRank(D.rows.concat(mine),s), on=res.on, top=on.length?on[0].c.mult:1;
    $('cmp-list').innerHTML=on.map(function(o){var r=o.r,c=o.c,best=o.rank===1,i=mine.indexOf(r);
      var act=r.mine?(best?(r.sent?'Sent to Chad':'<button type="button" data-beat="'+i+'">Ask Chad to beat this</button>'):'')+' <button type="button" data-del="'+i+'">Remove</button>':link(r,'View deal');
      return '<li class="cmp-row'+(best?' top':'')+(r.mine?' mine':'')+'"><div class="cmp-rank">'+o.rank+'</div><div class="cmp-main">'+name(r)+(best&&!r.mine&&on.length>1?'<span class="cmp-tag best">Highest estimate</span>':'')+terms(r)+notes(r)+'</div>'+
        '<div class="cmp-fig"><strong>'+c.mult.toFixed(2)+'x</strong><div class="cmp-bar"><i style="width:'+Math.max(2,Math.round(100*c.mult/(top||1)))+'%"></i></div><small>'+'Estimate: '+usd(c.paid)+' in, '+usd(c.back)+' back</small></div><div class="cmp-act">'+act+'</div></li>';}).join('');
    var why={min:function(r){return 'Minimum is '+short(r.min)+'.';},max:function(r){return 'Maximum is '+short(r.max)+'.';},
      fees:function(){return 'The seller hasn’t given fees yet.';},price:function(){return 'No asking price. The seller is open to bids.';},
      rel:function(){return 'No last-round share price on file, so it can only be compared with other direct transfers.';},unconf:function(r){return r.unconf+'. Ask us if it’s still available.';}};
    $('cmp-off').innerHTML=res.off.length?'<h2>Not ranked</h2><ol class="cmp-list">'+res.off.map(function(o){return '<li class="cmp-row"><div class="cmp-main">'+name(o.r)+terms(o.r)+'<div class="cmp-note">'+esc(why[o.st](o.r))+'</div></div><div class="cmp-act">'+link(o.r,o.st==='price'?'Make a bid':o.st==='fees'?'Ask about fees':'View deal')+'</div></li>';}).join('')+'</ol>':'';
    var ours=on.filter(function(o){return !o.r.mine;}), t='';
    if(!ours.length&&res.off.length&&res.off.every(function(o){return o.st==='unconf';})) t='None of these offers has been confirmed recently, so none is ranked. Ask us about any of them.';
    else if(!ours.length) t='None of our offers fit these settings. Try a different size, class or structure.';
    else if(on[0].r.mine) t=on[0].r.name+' has a higher estimate than our offers under these assumptions.';
    else { var b=on[0], nx=on[1];
      t=(b.r.kind==='spv'?b.r.label:b.r.label+' transfer')+(nx?(nx.rank===1?' ties with another offer for the highest estimate':' has the highest estimate'):' is the only offer that fits')+' for '+usd(s.amount)+', assuming a '+s.exit+'x exit in '+s.years+(s.years===1?' year':' years')+'.';
      if(nx&&nx.rank>1){var g=(b.c.mult-nx.c.mult)*s.amount; if(g>=1) t+=' The estimate is '+usd(g)+' higher per '+usd(s.amount)+' spent than the next one.';} }
    $('cmp-sum').textContent=t;
  }
  var form=$('cmp-form'), msg=$('cmp-msg');
  function say(t){msg.textContent=t;msg.hidden=!t;}
  $('cmp-add').addEventListener('click',function(){form.hidden=!form.hidden;if(!form.hidden)form.elements.name.focus();});
  form.addEventListener('submit',function(e){e.preventDefault();
    var o={mine:true,kind:'mine',name:form.elements.name.value.trim().slice(0,40)}, bad=!o.name;
    ['up','mg','ca','cm','val'].forEach(function(k){var t=form.elements[k].value.replace(/[%$,\sbB]/g,''), v=t===''?(k==='val'?null:0):Number(t);
      if(!isFinite(v)||v<0||(k!=='val'&&v>50)||(k==='val'&&v===0)) bad=true; o[k]=v;});
    if(bad) return say('Give it a name, and enter fees as percentages from 0 to 50.');
    if(mine.length>=5) return say('You can add up to five. Remove one first.');
    say(''); mine.push(o); save(MKEY,mine); form.reset(); form.hidden=true; draw();});
  $('cmp-list').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;
    if(b.hasAttribute('data-del')){mine.splice(+b.getAttribute('data-del'),1);save(MKEY,mine);return draw();}
    if(!b.hasAttribute('data-beat'))return;
    var r=mine[+b.getAttribute('data-beat')]; b.disabled=true; b.textContent='Sending';
    fetch('/?view=compare-beat',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({company:D.company,name:r.name,up:r.up,mg:r.mg,ca:r.ca,cm:r.cm,val:r.val===null?'':r.val,amount:s.amount,exit:s.exit,years:s.years})})
      .then(function(x){return x.json().then(function(j){if(x.ok){r.sent=true;save(MKEY,mine);draw();}else{b.textContent=(j&&j.error)||'Not sent. Try again.';b.disabled=false;}});})
      .catch(function(){b.textContent='Not sent. Try again.';b.disabled=false;});});
  draw();
})();
"""
# --- end compare offers page ---


def lambda_handler(event, context):
    # Partner data feed: handled before the event log line so nothing about the
    # request (token included, though it is redacted anyway) reaches the logs.
    _feed_view = (event.get('queryStringParameters') or {}).get('view')
    if _feed_view in ('data-feed', 'data-feed-admin'):
        if _get_http_method(event) not in ('GET', 'HEAD'):
            return _feed_not_found()
        if _feed_view == 'data-feed':
            return data_feed_response(event)
        return data_feed_admin_response(event)
    logger.info('Event received: %s', json.dumps(dg_redacted_event(event), default=str))
    logger.info("Lambda function started")

    # Only the partner-desk reply form POSTs to this function.
    http_method = _get_http_method(event)
    if (http_method == 'POST'
            and (event.get('queryStringParameters') or {}).get('view') == 'partner-desk'):
        _pd_handle_reply(event)
        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'text/html; charset=utf-8'},
            'body': PARTNER_DESK_HTML.replace('__PD_TOP__', PARTNER_DESK_THANKS).replace('__PD_FORM__', '  <p class="small">Answer received — see confirmation at the top of this page.</p>'),
        }
    _dg_view = (event.get('queryStringParameters') or {}).get('view')
    if http_method == 'POST' and _dg_view == 'view-link-request':
        return _dg_view_link_request(event)
    if http_method == 'POST' and _dg_view == 'deal-gate':
        return _dg_admin_page(event, post=True)
    if http_method == 'POST' and _dg_view == 'self-confirm':
        return _dg_self_confirm(event)
    if http_method == 'POST' and _dg_view == 'access-details':
        return _dg_access_details(event)
    if http_method == 'POST' and _dg_view == 'compare-beat':
        return compare_beat(event)
    if http_method == 'POST':
        return _json_response(405, {'error': 'Method not allowed'})
    if _dg_view in ('view-link-request', 'self-confirm', 'access-details', 'compare-beat'):   # GET does nothing
        return _json_response(405, {'error': 'Method not allowed'})

    # Personal view-only link (?v=) on any page: set gg_view, 302 without v.
    _dg_redirect = dg_link_redirect(event, '/')
    if _dg_redirect:
        return _dg_redirect
    if _dg_view == 'deal-gate':
        return _dg_admin_page(event)
    if _dg_view == 'view-link':
        return _dg_view_link_api(event)
    if _dg_view == 'compare':
        return compare_page(event)

    # If we're returning from Cognito with ?code=<auth_code> in the query
    # string, set the auth cookie and 302 back to the clean URL so reloads
    # don't keep the code in the address bar (and the auth modal stays
    # suppressed on subsequent visits via the cookie the client-side JS
    # already checks).
    query_params = event.get('queryStringParameters') or {}

    # Admin-only batch backfill of served-deals.json from Pipeline (sitemap source).
    if query_params.get('view') == 'sitemap-backfill':
        if not (_is_admin_key(query_params.get('admin_key'))
                or _is_admin_key(_get_cookie(event, 'admin_key'))):
            return {'statusCode': 403,
                    'headers': {'Content-Type': 'text/plain; charset=utf-8'},
                    'body': 'Forbidden'}
        try:
            _bf_added, _bf_total, _bf_done = _sitemap_backfill(
                restart=query_params.get('restart') == '1')
        except Exception as e:
            logger.error(f"sitemap backfill failed: {e}")
            return {'statusCode': 500,
                    'headers': {'Content-Type': 'text/plain; charset=utf-8'},
                    'body': f'Backfill error: {e}'}
        _bf_key = (query_params.get('admin_key')
                   if _is_admin_key(query_params.get('admin_key')) else ADMIN_KEY)
        _bf_href = ('?view=sitemap-backfill&admin_key='
                    + urllib.parse.quote(_bf_key, safe=''))
        _bf_tail = ('<p>Backfill complete.</p>' if _bf_done
                    else '<p><a href="' + html_mod.escape(_bf_href)
                    + '">Continue &rarr;</a></p>')
        return {'statusCode': 200,
                'headers': {'Content-Type': 'text/html; charset=utf-8'},
                'body': ('<!doctype html><html><body><p>Added ' + str(_bf_added)
                         + ' deals this batch. Total in list: ' + str(_bf_total)
                         + '.</p>' + _bf_tail + '</body></html>')}

    # Public deal sitemap. Not linked from any page.
    if query_params.get('view') == 'sitemap-deals':
        if _SITEMAP_CACHE['xml'] is None or time.time() - _SITEMAP_CACHE['ts'] > 3600:
            try:
                _SITEMAP_CACHE['xml'] = _build_sitemap_xml()
                _SITEMAP_CACHE['ts'] = time.time()
            except Exception as e:
                logger.error(f"sitemap-deals build failed: {e}")
                return {'statusCode': 503,
                        'headers': {'Content-Type': 'text/plain; charset=utf-8'},
                        'body': 'Sitemap temporarily unavailable'}
        return {'statusCode': 200,
                'headers': {'Content-Type': 'application/xml; charset=utf-8'},
                'body': _SITEMAP_CACHE['xml']}

    # Admin-only global deal index for the header quick-switcher. Same
    # admin_key gate (query param or cookie) as every other admin route in
    # this file, but unlike those this one explicitly 403s a non-admin
    # caller since it's consumed by fetch() rather than folded into a page
    # render that simply omits admin-only markup.
    _raw_path = (event.get('rawPath')
                 or (event.get('requestContext') or {}).get('http', {}).get('path') or '')
    if _raw_path.rstrip('/').endswith('/api/admin/deal-index') or query_params.get('view') == 'admin-deal-index':
        _idx_is_admin = (_is_admin_key(query_params.get('admin_key'))
                         or _is_admin_key(_get_cookie(event, 'admin_key')))
        if not _idx_is_admin:
            return _json_response(403, {'error': 'Forbidden'})
        try:
            _idx_deals = tr_filter_deals(_load_deals_from_s3(), admin=True)
        except Exception as e:
            logger.error(f"deal-index load failed: {e}")
            return _json_response(500, {'error': 'Failed to load deals'})
        _idx_rows = [{
            'id': d.get('id'),
            'company': d.get('company'),
            'side': 'Sell' if (d.get('type') or '').strip() == 'Sell Order' else 'Buy',
            'size_min': _to_float(d.get('min_deal_size')),
            'size_max': _to_float(d.get('max_deal_size')),
            'status': d.get('stage'),
            'updated': d.get('updated'),
        } for d in _idx_deals]
        return _json_response(200, _idx_rows)

    # Public deal index for the quick-switcher, open to every visitor. Only
    # deals the public indications grid already renders (all of
    # pipeline_deals.json) and only the grid's own text for them. Cached per
    # container for 5 minutes.
    if query_params.get('view') == 'public-deal-index':
        if time.time() - _PUBLIC_DEAL_INDEX_CACHE['ts'] > 300:
            try:
                _pub_deals = tr_filter_deals(_load_deals_from_s3())
            except Exception as e:
                logger.error(f"public deal-index load failed: {e}")
                return _json_response(500, {'error': 'Failed to load deals'})
            _PUBLIC_DEAL_INDEX_CACHE['rows'] = sorted(({
                'id': d.get('id'),
                'company': d.get('company'),
                'side': 'Sell' if (d.get('type') or '').strip() == 'Sell Order' else 'Buy',
                'net': format_currency(_price_or_none(d.get('net')), include_cents=True) if _price_or_none(d.get('net')) is not None else '',
                'min_size': format_currency(d.get('min_deal_size')),
                'max_size': format_currency(d.get('max_deal_size')),
            } for d in _pub_deals), key=lambda r: (r['company'] or '').lower())
            _PUBLIC_DEAL_INDEX_CACHE['ts'] = time.time()
        _pub_admin = (_is_admin_key(query_params.get('admin_key'))
                      or _is_admin_key(_get_cookie(event, 'admin_key')))
        _pub_gated, _, _pub_preview = dg_decide(event, query_params, _pub_admin)
        if _pub_gated:
            _pub_resp = _json_response(200, [{'id': r.get('id'), 'company': r.get('company'),
                                              'side': r.get('side')}
                                             for r in _PUBLIC_DEAL_INDEX_CACHE['rows']])
        else:
            _pub_resp = _json_response(200, _PUBLIC_DEAL_INDEX_CACHE['rows'])
        if _pub_preview or dg_switch_enabled():
            _pub_resp['headers']['Cache-Control'] = 'private, no-store'
        return _pub_resp

    # Admin-only Transferability check (read-only JSON).
    if query_params.get('view') == 'transferability':
        if not (_is_admin_key(query_params.get('admin_key'))
                or _is_admin_key(_get_cookie(event, 'admin_key'))):
            return _json_response(403, {'error': 'Forbidden'})
        try:
            return _json_response(200, _tr_admin_check(
                query_params.get('company') or 'Hadrian',
                query_params.get('deal_id') or '55718581'))
        except Exception as e:
            logger.error(f"transferability check failed: {e}")
            return _json_response(500, {'error': str(e)})

    # Admin-only custom field label list (read-only JSON).
    if query_params.get('view') == 'fields':
        _nc = {'Content-Type': 'application/json', 'Cache-Control': 'private, no-store'}
        if not (_is_admin_key(query_params.get('admin_key'))
                or _is_admin_key(_get_cookie(event, 'admin_key'))):
            return {'statusCode': 403, 'headers': _nc, 'body': json.dumps({'error': 'Forbidden'})}
        _ftype = (query_params.get('type') or 'deal').strip().lower()
        if _ftype not in _FIELDS_LABEL_PATHS:
            return {'statusCode': 400, 'headers': _nc,
                    'body': json.dumps({'error': 'type must be deal, person or company'})}
        try:
            _fbody = _fields_admin_list(_ftype, query_params.get('q'))
            return {'statusCode': 200, 'headers': _nc, 'body': json.dumps(_fbody)}
        except urllib.error.HTTPError as e:
            logger.error(f"fields view: Pipeline HTTP {e.code}")
            _ferr = f"Pipeline HTTP {e.code}"
        except Exception as e:
            logger.error(f"fields view: Pipeline request failed ({type(e).__name__})")
            _ferr = f"Pipeline request failed ({type(e).__name__})"
        return {'statusCode': 502, 'headers': _nc, 'body': json.dumps({'error': _ferr})}

    # TEMP DIAGNOSTIC ROUTE — remove after Explore Similar Companies is built.
    if query_params.get('industries') and _is_admin_key(query_params.get('admin_key')):
        _diag_deals = _load_deals_from_s3()
        _diag_rows = []
        _diag_seen = set()
        for _diag_d in _diag_deals:
            _diag_co = _diag_d.get('company')
            if _diag_co in _diag_seen:
                continue
            _diag_seen.add(_diag_co)
            _diag_rows.append({'company': _diag_co, 'company_industry': _diag_d.get('company_industry')})
        _diag_rows.sort(key=lambda r: (r['company'] or '').lower())
        return {'statusCode': 200,
                'headers': {'Content-Type': 'application/json'},
                'body': json.dumps({'count': len(_diag_rows), 'companies': _diag_rows}, indent=2)}

    # TEMP TEST ROUTE — remove after web-bid testing.
    if query_params.get('mint'):
        _mint_email = _read_identity_email(event)
        if not _mint_email:
            return {'statusCode': 200, 'headers': {'Content-Type': 'text/html'},
                    'body': '<p style="font-family:sans-serif;padding:40px">Not logged in. Open the trades page, sign in, then reload this ?mint=1 URL.</p>'}
        _mint_tok = _make_handoff_token(_mint_email)
        _wb = 'https://7u6sphgup5gjuywcvpuwzhruiq0asgdz.lambda-url.us-east-1.on.aws'
        _mint_link = f"{_wb}/?bid=138490563&name=Positron&sso={urllib.parse.quote(_mint_tok, safe='')}"
        return {'statusCode': 200, 'headers': {'Content-Type': 'text/html'},
                'body': f'<p style="font-family:sans-serif;padding:40px">Logged in as {_mint_email}.<br><br><a href="{_mint_link}">Open web-bid test link (Positron)</a></p>'}

    if query_params.get('view') == 'partner-desk':
        if query_params.get('hashes') == '1':
            _pd_sets = (_partner_desk_hash_sets() if PD_CHECKER_ENABLED
                        else {'emails': '[]', 'domains': '[]'})
            return {
                'statusCode': 200,
                'headers': {'Content-Type': 'application/json', 'Cache-Control': 'max-age=300'},
                'body': json.dumps({'emails': json.loads(_pd_sets['emails']),
                                    'domains': json.loads(_pd_sets['domains'])}),
            }
        _pd_email = html_mod.escape((query_params.get('b') or '').strip(), quote=True)
        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'text/html; charset=utf-8'},
            'body': PARTNER_DESK_HTML.replace('__PD_TOP__', '').replace('__PD_FORM__', PARTNER_DESK_FORM.replace('__PD_EMAIL__', _pd_email)),
        }

    # Admin: mint a Syndicate Dashboard magic link for any email, no login
    # required on this browser -- admin_key is the sole gate, same shared
    # key as the diagnostic route above.
    if query_params.get('mint_for') and _is_admin_key(query_params.get('admin_key')):
        _mf_email = query_params.get('mint_for').strip().lower()
        _mf_token = _make_handoff_token(_mf_email)
        _mf_link = f"{SELLER_DASH_URL}&sso={urllib.parse.quote(_mf_token, safe='')}"
        _mf_link_safe = html_mod.escape(_mf_link, quote=True)
        return {'statusCode': 200, 'headers': {'Content-Type': 'text/html'},
                'body': f'''<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Syndicate Dashboard link</title></head>
<body style="font-family:sans-serif;padding:40px">
  <p>Magic link for {html_mod.escape(_mf_email)} (valid 1 hour):</p>
  <p>
    <input id="mf-link" type="text" readonly value="{_mf_link_safe}"
           style="width:90%;max-width:640px;padding:8px;font-family:monospace">
    <button onclick="navigator.clipboard.writeText(document.getElementById('mf-link').value)">Copy</button>
  </p>
  <p><a href="{_mf_link_safe}">{html_mod.escape(_mf_link)}</a></p>
</body></html>'''}

    if query_params.get('view') == 'pd-backfill':
        if not _is_admin_key(query_params.get('key')):
            return {'statusCode': 404, 'headers': {'Content-Type': 'text/plain; charset=utf-8'}, 'body': 'Not found'}
        return _pd_backfill_page(query_params.get('apply') == '1')

    if query_params.get('view') == 'pd-analyze':
        if not _is_admin_key(query_params.get('key')):
            return {'statusCode': 404, 'headers': {'Content-Type': 'text/plain; charset=utf-8'}, 'body': 'Not found'}
        try:
            report = _pd_analyze_report()
        except Exception as e:
            logger.error(f"pd-analyze failed: {e}")
            report = f"pd-analyze failed: {e}"
        return {
            'statusCode': 200,
            'headers': {'Content-Type': 'text/plain; charset=utf-8'},
            'body': report,
        }

    if query_params.get('signout') == '1':
        return {
            'statusCode': 303,
            'headers': {'Location': '/'},
            'cookies': [
                'gg_id=; Max-Age=0; Path=/; Secure; SameSite=Lax',
                'gg_id=; Max-Age=0; Domain=.graciagroup.com; Path=/; Secure; SameSite=Lax',
                'CognitoIdentityServiceProvider=; Max-Age=0; Path=/; Secure; SameSite=Lax',
            ],
            'body': '',
        }

    if query_params.get('code'):
        clean_path = (
            event.get('rawPath')
            or (event.get('requestContext') or {}).get('http', {}).get('path')
            or '/'
        )
        logger.info("Cognito auth code received; redirecting to clean URL %s", clean_path)
        cookies = ['CognitoIdentityServiceProvider=1; Max-Age=31536000; Path=/; Secure; SameSite=Lax']
        email = None
        try:
            email = _exchange_code_for_email(query_params.get('code'))
            if email and IDENTITY_SECRET:
                cookies.append(_make_identity_cookie(email))
                logger.info("Identity captured for Cognito login")
        except Exception as e:
            logger.warning(f"Identity capture failed (non-fatal): {e}")

        # Server-side GA4 login/sign_up, before any redirect so every
        # landing destination counts.
        if email:
            _ga_name = 'sign_up' if _cognito_is_new_user(email) else 'login'
            logger.info("GA4 auth event: %s", _ga_name)
            _ga_send_event(event, _ga_name)
            if _ga_name == 'sign_up':
                _save_signup_attribution(event, email)

        # Optional post-login bounce: `state` carries a base64url-encoded destination
        # URL (minted by a caller like CRMDealDetails) that wants the viewer sent
        # back there, with a fresh SSO handoff token, instead of the dashboard here.
        if query_params.get('state') and email:
            try:
                _raw_state = query_params['state']
                _dest = base64.urlsafe_b64decode(
                    _raw_state + '=' * (-len(_raw_state) % 4)
                ).decode()
                _allowed_prefixes = (
                    'https://trades.graciagroup.com/',
                    'https://desk.graciagroup.com/',
                    'https://7u6sphgup5gjuywcvpuwzhruiq0asgdz.lambda-url.us-east-1.on.aws/',
                )
                if _dest.startswith(_allowed_prefixes):
                    _state_tok = _make_handoff_token(email)
                    _state_sep = '&' if '?' in _dest else '?'
                    _state_redirect = f"{_dest}{_state_sep}sso={urllib.parse.quote(_state_tok, safe='')}"
                    return {
                        'statusCode': 302,
                        'headers': {'Location': _state_redirect},
                        'cookies': cookies,
                        'body': '',
                    }
            except Exception as e:
                logger.warning(f"State redirect failed (non-fatal): {e}")

        # A 302 can't run JS, so carry an auth marker through the redirect. The
        # rendered dashboard fires the GA4 event when it sees ?auth=1, then strips
        # the marker client-side so a refresh can't re-fire it.
        auth_sep = '&' if '?' in clean_path else '?'
        return {
            'statusCode': 302,
            'headers': {'Location': f'{clean_path}{auth_sep}auth=1'},
            'cookies': cookies,
            'body': '',
        }

    # GET path: render the HTML dashboard as before.
    _grid_is_admin = (_is_admin_key(query_params.get('admin_key'))
                      or _is_admin_key(_get_cookie(event, 'admin_key')))
    # Deal gate: withhold deal terms from viewers who are not cleared (switch
    # ON), or as an admin preview (&gate_preview=...), which renders as that viewer.
    dg_gated, dg_state, dg_preview = dg_decide(event, query_params, _grid_is_admin)
    if dg_preview:
        _grid_is_admin = False
    if dg_gated:
        logger.info(f"deal-gate: terms withheld ({dg_state})")
        if dg_state == 'pending' and not dg_preview:
            dg_queue_signup(event)
    try:
        deals = tr_filter_deals(_load_deals_from_s3(), admin=_grid_is_admin)
    except Exception as e:
        logger.error(f"Error reading data from S3: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {'Content-Type': 'text/html'},
            'body': f"<h1>Error</h1><p>An error occurred while reading data: {str(e)}</p>"
        }

    # Sort by company alpha, then updated
    deals = sorted(
    deals,
    key=lambda deal: (
        deal.get('company', '').lower(),                      # A–Z
        -datetime.strptime(deal.get('updated', '1900-01-01 00:00:00'), "%Y-%m-%d %H:%M:%S").timestamp()  # Newest first
    )
    )

    # Get a unique list of companies, prioritizing highlighted ones first
    highlighted_set = {deal['company'] for deal in deals if deal['company'] and deal.get('highlighted') == 'Yes'}
    non_highlighted_set = {deal['company'] for deal in deals if deal['company'] and deal.get('highlighted') != 'Yes'}

    # Merge in Directory-flagged companies (from directory_companies.json). These may
    # have NO deals at all (demand-only names) and still appear as grid buttons.
    dir_highlight_names, dir_list_names, dir_pricing = _load_directory_companies()
    for nm in dir_highlight_names:
        highlighted_set.add(nm)
        non_highlighted_set.discard(nm)   # Highlight wins if also present elsewhere
    for nm in dir_list_names:
        if nm not in highlighted_set:     # don't demote a highlighted company
            non_highlighted_set.add(nm)

    # RMS-restricted companies never appear as buttons, with or without deals.
    _rs_names = restricted_names()
    if _rs_names:
        highlighted_set = {n for n in highlighted_set if str(n).strip().lower() not in _rs_names}
        non_highlighted_set = {n for n in non_highlighted_set if str(n).strip().lower() not in _rs_names}

    # Companies that have ANY deal in the current book (buy or sell).
    _companies_with_deals = {deal['company'] for deal in deals if deal['company']}
    # Deal-less companies route to the web-bid form instead of filtering.
    _dealless_names = (highlighted_set | non_highlighted_set) - _companies_with_deals
    # name -> company_id from the directory pricing map.
    _name_to_id = {v.get('name'): cid for cid, v in dir_pricing.items() if v.get('name')}
    # Mint one handoff token for the logged-in user (None if not logged in).
    _wb_email = _read_identity_email(event)
    _wb_token = _make_handoff_token(_wb_email) if _wb_email else None
    _WEB_BID_URL = 'https://7u6sphgup5gjuywcvpuwzhruiq0asgdz.lambda-url.us-east-1.on.aws'

    def _company_btn(company):
        # Deal-less company with a known id -> link to web-bid; else default filter.
        cid = _name_to_id.get(company)
        if company in _dealless_names and cid:
            href = f"{_WEB_BID_URL}/?bid={urllib.parse.quote(str(cid))}&name={urllib.parse.quote(company)}"
            if _wb_token:
                href += f"&sso={urllib.parse.quote(_wb_token, safe='')}"
            return f"<button class='company-btn' id=\"{company}\" onclick=\"window.location.href='{href}'\">{company}</button>"
        return f"<button class='company-btn' id=\"{company}\" onclick=\"toggleCompanyFilter('{company}')\">{company}</button>"

    highlighted_companies = sorted(highlighted_set)
    non_highlighted_companies = sorted(non_highlighted_set)

    # Merge lists: highlighted first, then non-highlighted
    companies = highlighted_companies + non_highlighted_companies

    
    # Build the table rows
    # Admin status is decided here only and rendered into the page as a bare
    # boolean: the admin_key query parameter, or the HttpOnly admin_key cookie
    # the server sets (below) once the parameter has been seen.
    _admin_param_ok = _is_admin_key(query_params.get('admin_key'))
    _is_admin = _admin_param_ok or _is_admin_key(_get_cookie(event, 'admin_key'))
    if dg_preview:
        _is_admin = False

    # ?company=<restricted name> (old links, mailers): say so instead of an unfiltered grid.
    _rs_banner_html = ''
    if (query_params.get('company') or '').strip().lower() in _rs_names:
        _rs_banner_html = ('<div class="restricted-banner" style="max-width:900px;margin:16px auto;padding:14px 18px;'
                           'border:1px solid #b91c1c;border-left:4px solid #b91c1c;border-radius:6px;'
                           'background:#fdf2f2;color:#7f1d1d;font-size:15px"><strong>'
                           + html_mod.escape(query_params['company'].strip())
                           + ' is restricted.</strong> Rainmaker Securities does not trade this company.</div>')

    _updated_map = _load_pipeline_updated_at()
    _vis_map = visibility_map_safe() if _is_admin else {}

    table_rows = ""
    for deal in deals:
        stage_tooltips = {
            "Firm": "Details confirmed",
            "Inquiry": "Awaiting data",
            "Confirm": "Will confirm after bid/ask"
        }
        
        stage_html = f'<span class="stage-cell" data-tooltip="{stage_tooltips[deal["stage"]]}">{{deal["stage"]}}</span>'
        
        company_cell = deal['company']
        _unconf = _unconfirmed_since(deal['id'], _updated_map)
        if _unconf:
            company_cell += f' <span class="unconfirmed-icon" title="{_unconf}">⏱</span>'
        _vis_tag = VIS_ADMIN_TAGS.get(_vis_map.get(str(deal['id'])))
        if _vis_tag:
            company_cell += (f' <span class="vis-tag" title="Visibility: {_vis_tag} (hidden from public lists)"'
                             f' style="font-size:10px;padding:1px 5px;border-radius:3px;'
                             f'border:1px solid currentColor;opacity:.75;white-space:nowrap;">{_vis_tag}</span>')

        # Layer annotation folded into the Structure column, e.g. "Fund (2L)".
        # Shown for any deal (buy or sell) that carries a recognized layers value;
        # buy orders that don't reference layers simply omit it.
        layers_val = deal.get('layers') or ''
        layer_label = {'spv on cap table': '1L', '2-layer spv': '2L', '3-layer spv': '3L'}.get(layers_val.strip().lower(), '')
        layer_badge_html = f' <span class="layer-badge" title="{layers_val}">({layer_label})</span>' if layer_label else ''
        
        # Calculate valuations
        net_price = _price_or_none(deal['net'])
        gross_price = _price_or_none(deal['gross'])
        net_valuation = calculate_valuation(net_price, deal['company_lr_pps'], deal['company_lr_val'])
        gross_valuation = calculate_valuation(gross_price, deal['company_lr_pps'], deal['company_lr_val'])
        net_display = format_currency(net_price, include_cents=True) if net_price is not None else ''
        net_valuation_text = format_valuation(net_valuation).strip()  # Remove any extra whitespace
        gross_display = format_currency(gross_price, include_cents=True) if gross_price is not None else ''
        gross_valuation_text = format_valuation(gross_valuation).strip()
        if net_price is None and gross_price is None:
            # No price yet: show the deal's Est. Valuation (buy or sell) in the Gross cell.
            _ev = (_updated_map.get(str(deal['id'])) or {}).get('est_val')
            if _ev:
                gross_display = est_val_cell_html(_ev)

        _r_sc = deal['structure_class']
        _r_mf_attr, _r_carry_attr, _r_layers_attr = deal['management_fee'], deal['carry'], deal.get('layers') or ''
        _r_struct = f"{deal['structure']}{layer_badge_html}"
        _r_min = format_currency(deal['min_deal_size'])
        _r_max = format_currency(deal['max_deal_size'])
        _r_mf, _r_carry = deal['management_fee'], deal['carry']
        if dg_gated:
            # Deal gate: fixed placeholders; the real values never reach the page.
            _r_sc, _r_mf_attr, _r_carry_attr, _r_layers_attr = '', '', '', ''
            _r_struct = dg_ph(DG_PH_TEXT)
            net_display = gross_display = dg_ph(DG_PH_PRICE)
            net_valuation_text = gross_valuation_text = ''
            _r_min = _r_max = dg_ph(DG_PH_SIZE)
            _r_mf = _r_carry = dg_ph(DG_PH_PCT)


        # Nudge/LOI links carry NUDGE_KEY / LOI_PAGE_KEY, so they are only
        # rendered for admins; non-admin HTML never contains them.
        admin_links = (f'''<br class="nudge-br" style="display:none;"><a class="nudge-bell" data-deal-id="{deal['id']}" style="display:none;margin-top:4px;text-decoration:none;" href="https://ak5zolfpynhrimrsuw5rbjchwu0ktexz.lambda-url.us-east-1.on.aws/?deal_id={deal['id']}&key={NUDGE_KEY}" target="_blank" rel="noopener" title="Nudge client to update or cancel" onclick="if(!confirm('Send an update request to this client?'))return false;localStorage.setItem('nudge_'+this.getAttribute('data-deal-id'),Date.now());this.style.display='none';var br=this.previousElementSibling;if(br&&br.tagName==='BR')br.style.display='none';return true;">🔔</a><a class="loi-send" data-deal-id="{deal['id']}" style="display:none;margin-left:7px;text-decoration:none;" href="{LOI_SEND_URL}?send=1&deal_id={deal['id']}&key={LOI_PAGE_KEY}" target="_blank" rel="noopener" title="Email this client a Letter of Intent link" onclick="if(!confirm('Email an LOI link to this client?'))return false;localStorage.setItem('loi_'+this.getAttribute('data-deal-id'),Date.now());this.style.display='none';return true;">✍️</a>''' if _is_admin else "")

        table_rows += f"""
        <tr class="deal-row {deal['type'].lower()} {_r_sc}" data-deal-id="{deal['id']}" data-management-fee="{_r_mf_attr}" data-carry="{_r_carry_attr}" data-stage="{deal['stage']}" data-data-room="{deal['data_room']}" data-highlighted="{deal['highlighted']}" data-layers="{_r_layers_attr}" data-company="{deal['company']}" data-unconfirmed="{'Yes' if _unconf else 'No'}">
            <td><a href="https://trades.graciagroup.com/deal/{deal['id']}">{deal['id']}</a><br><button type="button" class="copy-id" data-copy-id="{deal['id']}" title="Copy deal ID" aria-label="Copy deal ID {deal['id']}"><svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"></rect><path d="M10.5 3.5v-1a1 1 0 0 0-1-1h-7a1 1 0 0 0-1 1v7a1 1 0 0 0 1 1h1"></path></svg></button></td>
            <td>{deal['type']}</td>
            <td>{company_cell}</td>
            <td>{_r_struct}</td>
            <td class="price-cell" data-valuation="{net_valuation_text}">{net_display}</td>
            <td class="price-cell" data-valuation="{gross_valuation_text}">{gross_display}</td>
            <td>{_r_min}</td>
            <td>{_r_max}</td>
            <td>{format_currency(deal['company_lr_pps'], include_cents=True)}</td>
            <td>{format_currency(deal['company_lr_val'], include_cents=True)}</td>
            <td>{_r_mf}</td>
            <td>{_r_carry}</td>
            <td style="text-align:center;">{get_last_updated_date(deal)}{admin_links}</td>
        </tr>
        """

    # Create buttons for companies
    highlighted_company_buttons = " ".join([_company_btn(company) for company in highlighted_companies])

    non_highlighted_company_buttons = " ".join([_company_btn(company) for company in non_highlighted_companies])


    top_nav_html = _render_top_nav(event, _is_admin, active='indications')
    deal_switcher_html = _render_deal_switcher_modal(_is_admin)
    _dg_hide = ' style="display:none"' if dg_gated else ''
    _dg_sc_tok = None
    if dg_gated and dg_state in ('pending', 'blocked'):
        _dg_sc_tok = dg_box_token(event, dg_preview, query_params)
    _dg_box_html = dg_gate_box(dg_state, DG_SITE + dg_current_path(event, '/'), _dg_sc_tok) if dg_gated else ''
    _dg_admin_html = DG_ADMIN_BOX if _is_admin else ''

    # GA4 auth event. The Cognito return leg redirects to ?auth=1 (see above), so this
    # renders only on the pageview immediately following authentication, never on an
    # ordinary dashboard load. Two scripts, both required:
    #   1. Runs BEFORE the gtag config below, so the auto page_view reports the clean
    #      URL rather than one carrying ?auth=1. It deletes only the auth parameter,
    #      leaving ?company=/?side=/?admin_key= intact for the client JS that reads
    #      them from location.search later in the page.
    #   2. Fires the event itself, after gtag() is defined.
    # The event is 'login' for everyone: this Lambda has no user store (it only reads
    # deal data from S3) and the Cognito id_token carries no first-login claim, so a
    # new registration is indistinguishable from a returning sign-in here.
    if query_params.get('auth') == '1':
        ga_auth_strip_js = """<script>
          (function () {
            try {
              var u = new URL(window.location.href);
              if (!u.searchParams.has('auth')) return;
              u.searchParams.delete('auth');
              history.replaceState(null, '', u.pathname + u.search + u.hash);
            } catch (e) {}
          })();
        </script>"""
        # login/sign_up is now sent server-side from the ?code= branch.
        ga_auth_event_js = ''
    else:
        ga_auth_strip_js = ''
        ga_auth_event_js = ''

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        {ga_auth_strip_js}
        <!-- Google tag (gtag.js) -->
        <script async src="https://www.googletagmanager.com/gtag/js?id=G-L9JN3TRR2S"></script>
        <script>
          window.dataLayer = window.dataLayer || [];
          function gtag(){{dataLayer.push(arguments);}}
          gtag('js', new Date());
          gtag('config', 'G-L9JN3TRR2S');
        </script>
        {ga_auth_event_js}
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Indications · Gracia Group</title>
        <link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>📈</text></svg>">
        <link rel="icon" type="image/png" href="https://pre-ipo.graciagroup.com/favicon.png">
        <link rel="apple-touch-icon" href="https://pre-ipo.graciagroup.com/favicon.png">
        <link rel="stylesheet" href="https://s3.us-east-1.amazonaws.com/main.css/master.css">
        <style>
            body {{
                font-family: Arial, sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
            }}
            .header {{
                display: block;  /* stack title above filters (override master.css flex) */
                background-color: #f8f9fa;
                padding: 10px 20px;
                border-radius: 5px;
                margin-bottom: 20px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}
            .title-row {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 24px;
                flex-wrap: wrap;
                margin-bottom: 4px;
            }}
            .title-row h1 {{
                margin: 0;
            }}
            .filter-section {{
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 10px 0;
                margin-bottom: 10px;
            }}
            .filter-group {{
                display: flex;
                align-items: center;
                gap: 6px;
                padding: 2px 22px;
                border-left: 1px solid var(--border-strong, #cdc9c0);
            }}
            .filter-group:first-child {{
                padding-left: 0;
                border-left: none;
            }}
            .filter-label {{
                font-weight: bold;
                margin-right: 5px;
                position: relative;
                top: -1px;
            }}
            .fund-group {{
                display: inline-flex;
                align-items: center;
            }}
            .fund-group .checkbox-label {{
                margin-right: 0;
            }}
            .sub-filter {{
                margin-left: 6px;
            }}
            .sub-filter.disabled {{
                opacity: 0.45;
            }}
            .unconfirmed-icon {{
                margin-left: 4px;
                color: #b45309;
                font-size: 12px;
                vertical-align: middle;
                cursor: help;
            }}
            .layer-badge {{
                color: #6b7280;
                font-weight: 600;
                white-space: nowrap;
            }}
            h1 {{
                color: #2c3e50;
                margin: 0 0 4px 0;
                font-size: 28px;
                font-weight: 700;
                letter-spacing: -0.01em;
            }}
            .subtitle {{
                margin: 0 0 16px 0;
                padding-bottom: 12px;
                border-bottom: 2px solid #e0e0e0;
                font-style: italic;
                font-size: 15px;
                color: #6b7280;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin-bottom: 20px;
            }}

            th, td {{
                border: 1px solid #ddd;
                padding: 12px 6px;
                text-align: left;
            }}

            tr:nth-child(even) {{
                background-color: #f9f9f9;
            }}

            thead {{
                position: sticky;
                top: 0;
                z-index: 10;
            }}

            thead tr {{
                background-color: #f8f9ff;
            }}

            thead th {{
                background-color: #f8f9ff;
                border-bottom: 3px double #ddd;
                position: sticky;
                top: 0;
                font-weight: bold;
                color: #2c3e50;
            }}

            tr:hover {{
                background-color: #f5f5f5;
            }}

            .copy-id {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                width: 22px;
                height: 22px;
                margin-top: 5px;
                padding: 0;
                background-color: #fff;
                border: 1px solid #ccc;
                border-radius: 4px;
                color: #6b7280;
                cursor: pointer;
                line-height: 0;
            }}

            .copy-id svg {{
                width: 13px;
                height: 13px;
                fill: none;
                stroke: currentColor;
                stroke-width: 1.5;
                stroke-linecap: round;
                stroke-linejoin: round;
            }}

            .copy-id:hover {{
                border-color: var(--accent, #3d5a73);
                color: var(--accent, #3d5a73);
            }}

            .copy-id.copied {{
                border-color: #16a34a;
                color: #16a34a;
            }}

            .stage-cell {{
                position: relative;
                cursor: help;
            }}

            .stage-cell:hover::after {{
                content: attr(data-tooltip);
                position: absolute;
                bottom: 100%;
                left: 50%;
                transform: translateX(-50%);
                padding: 5px 10px;
                background-color: var(--accent, #3d5a73);
                color: white;
                border-radius: 4px;
                font-size: 14px;
                white-space: nowrap;
                z-index: 20;
            }}
            
            .topbar {{
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 10px;
                margin-bottom: 10px;
            }}
{PAGE_NAV_CSS}            .navacct-static {{
                color: var(--text-secondary, #666);
                font-weight: 600;
                cursor: default;
            }}
            .navacct-static:hover {{
                background: none;
            }}
            .navacct-disabled {{
                color: #999;
                cursor: default;
            }}
            .navacct-disabled:hover {{
                background: none;
            }}
            .btn {{
                display: inline-block;
                padding: 10px 20px;
                line-height: 1.2;
                font-size: 15px;
                text-decoration: none;
                border-radius: 5px;
                transition: background-color 0.3s, box-shadow 0.3s;  /* Added shadow transition */
                margin-bottom: 10px;
                border: none;  /* Remove border */
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);  /* Add subtle shadow */
            }}

            .btn:hover {{
                box-shadow: 0 4px 8px rgba(0,0,0,0.2);  /* Slightly stronger shadow on hover */

            }}
            .company-buttons {{
                margin-bottom: 20px;
            }}
            .company-btn {{
                background-color: #CCDBEA;
                border: none;
                color: var(--ink);
                font-weight: 500;
                padding: 6px 14px;
                margin: 3px;
                border-radius: 999px;
                font-size: 14px;
                cursor: pointer;
                transition: background-color 0.15s, color 0.15s;
            }}
            .company-btn:hover {{
                background-color: #B7CBE1;
            }}
            #highlightedCompanies, #nonHighlightedCompanies {{
                margin-left: -3px;
            }}
            .company-btn.active {{
                background-color: #44576B; /* selected */
                color: white; /* Keep text readable */
            }}

            #disclaimer {{
                font-size: 0.9em;
                color: #666;
                margin-top: 30px;
            }}
            .checkbox-label {{
                display: inline-flex;
                align-items: center;
                margin-right: 15px;
                cursor: pointer;
                white-space: nowrap;
            }}
            .checkbox-label input {{
                margin-right: 5px;
            }}
            input[type="checkbox"] {{
                accent-color: var(--accent, #3d5a73);
            }}
            .slider-group .checkbox-label,
            .bottom-filter-group .checkbox-label {{
                margin-right: 0;
            }}

            .filter-row {{
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 16px;
                width: 100%;
            }}

            .slider-group {{
                display: flex;
                align-items: center;
                gap: 16px;
                flex-shrink: 0;
                border: 1px solid #ddd;
                padding: 10px;
                border-radius: 4px;
            }}
            .right-filters {{
                display: flex;
                align-items: center;
                gap: 16px;
            }}

            .bottom-filter-group {{
                border: 1px solid #ddd;
                padding: 10px;
                border-radius: 4px;
                white-space: nowrap;
            }}

            .spacer {{
                display: none;
            }}
            .data-room-group {{
                position: absolute;
                left: 50%;
                transform: translateX(-50%);
                border: 1px solid #ddd;
                padding: 10px;
                border-radius: 4px;
            }}

            .highlighted-group {{
                margin-left: auto;
                border: 1px solid #ddd;
                padding: 10px;
                border-radius: 4px;
            }}

            .price-cell {{
                position: relative;
                cursor: help;
                color: #333;  /* Reset the text color to dark gray/black */
            }}

            .price-cell:hover::after {{
                content: attr(data-valuation);
                position: absolute;
                bottom: 100%;
                left: 50%;
                transform: translateX(-50%);
                padding: 5px 10px;
                background-color: var(--accent, #3d5a73);
                color: white;  /* This is for the tooltip text */
                border-radius: 4px;
                font-size: 14px;
                white-space: nowrap;
                z-index: 20;
            }}

            .stage-cell {{
                position: relative;
                cursor: help;
                color: #333;  /* Reset the text color to dark gray/black */
            }}

            .stage-cell:hover::after {{
                content: attr(data-tooltip);
                position: absolute;
                bottom: 100%;
                left: 50%;
                transform: translateX(-50%);
                padding: 5px 10px;
                background-color: var(--accent, #3d5a73);
                color: white;  /* This is for the tooltip text */
                border-radius: 4px;
                font-size: 14px;
                white-space: nowrap;
                z-index: 20;
            }}
            .ticket-size-filter {{
                margin-bottom: 20px;
                padding: 15px;
                background-color: #f8f9fa;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }}

            .slider-container {{
                display: flex;
                align-items: center;
                gap: 15px;
            }}

            #ticketSlider {{
                flex: 1;
                max-width: 300px;
            }}
            .company-filter {{
                background-color: #f8f9fa;
                padding: 14px 20px;
                border-radius: 5px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                margin-bottom: 15px; /* Add space below the company buttons */
            }}
            .table-toolbar {{
                display: flex;
                justify-content: flex-end;
                align-items: center;
                flex-wrap: wrap;
                gap: 8px;
                margin: 0 0 8px 0;
            }}
            .toolbar-btn {{
                font-family: var(--font-ui);
                background: #2e9d6a;
                border: 1px solid #2e9d6a;
                color: #fff;
                font-size: 13px;
                font-weight: 500;
                padding: 6px 14px;
                border-radius: 999px;
                cursor: pointer;
                transition: background-color 0.15s, border-color 0.15s;
            }}
            .toolbar-btn:hover {{
                background-color: #237a52;
                border-color: #237a52;
            }}
            .company-filter > strong {{
                display: block;
                margin-bottom: 8px;
            }}
            .company-btn.show-all-btn {{
                background-color: transparent;
                border: 1px solid var(--border-strong);
                color: var(--text-secondary);
            }}
            .company-btn.show-all-btn:hover {{
                background-color: rgba(0,0,0,0.04);
            }}

            .toggle-btn {{
                display: inline-flex; /* Aligns with highlighted buttons */
                align-items: center; /* Centers text vertically */
                background-color: #e8f5e9; /* Light green background */
                border: 1px solid #4CAF50; /* Subtle green border */
                padding: 5px 10px;
                margin: 2px; /* Keeps spacing consistent with company buttons */
                border-radius: 3px;
                cursor: pointer;
                transition: background-color 0.3s, border 0.3s;
                white-space: nowrap; /* Prevents text wrapping */
                font-weight: bold; /* Makes text slightly stronger */
                color: #2c3e50; /* Dark text for readability */
            }}

            .toggle-btn:hover {{
                background-color: #d4edda; /* Slightly darker green on hover */
                border-color: #388E3C; /* Darker green border */
            }}


            .deal-count {{
                font-size: 28px;
                color: #2c3e50;
                font-weight: normal;
                margin-left: 5px;
                display: inline-block;
            }}

            .highlighted-group {{
                display: flex;
                align-items: center;
            }}
            .modal {{
                display: none;
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0,0,0,0.5);
                z-index: 1000;
                opacity: 0;
                transition: opacity 0.3s ease-in-out;
            }}

            .modal-content {{
                background-color: white;
                margin: 15% auto;
                padding: 30px;
                width: 80%;
                max-width: 500px;
                border-radius: 8px;
                text-align: center;
                position: relative;
                transform: translateY(-20px);
                transition: transform 0.3s ease-in-out;
            }}

            .modal-buttons {{
                margin-top: 25px;
            }}

            .modal-btn {{
                padding: 12px 25px;
                border-radius: 5px;
                border: none;
                cursor: pointer;
                font-size: 16px;
                margin: 0 10px;
            }}

            .primary-btn {{
                background-color: var(--accent, #3d5a73);
                color: white;
            }}

            .modal.show {{
                display: block;
                opacity: 1;
            }}

            .modal.show .modal-content {{
                transform: translateY(0);
            }}

        </style>
        <!-- Core application scripts -->
        <script>
            var selectedCompanies = [];

            function formatDollarAmount(amount) {{
                if (amount >= 1000000) {{
                    return '$' + (amount / 1000000) + 'M';
                }} else {{
                    return '$' + (amount / 1000) + 'K';
                }}
            }}

            function toggleCompanyFilter(company) {{
                var index = selectedCompanies.indexOf(company);
                if (index > -1) {{
                    selectedCompanies.splice(index, 1);
                    document.getElementById(company).classList.remove('active');
                }} else {{
                    selectedCompanies.push(company);
                    document.getElementById(company).classList.add('active');
                }}
                filterTable();
                updateDealCount();
            }}

            function toggleNonHighlighted() {{
                var section = document.getElementById("nonHighlightedCompanies");
                var button = document.querySelector(".show-all-btn");

                if (section.style.display === "none") {{
                    section.style.display = "block";
                    button.innerHTML = "Hide All Companies ▲";
                }} else {{
                    section.style.display = "none";
                    button.innerHTML = "Show All Companies ▼";
                }}
            }}

            function updateDealCount() {{
                const visibleRows = Array.from(document.getElementsByClassName('deal-row')).filter(row => row.style.display !== 'none');
                const countElement = document.getElementById('dealCount');
                countElement.textContent = `(${{visibleRows.length}} deals)`;
            }}

            function filterTable() {{
                var buyChecked = document.getElementById('buyFilter').checked;
                var sellChecked = document.getElementById('sellFilter').checked;
                var directChecked = document.getElementById('directFilter').checked;
                var spvChecked = document.getElementById('spvFilter').checked;
                var forwardChecked = document.getElementById('forwardFilter').checked;
                var managementFeeChecked = document.getElementById('managementFeeFilter').checked;
                var carryChecked = document.getElementById('carryFilter').checked;
                var dataRoomChecked = document.getElementById('dataRoomFilter').checked;
                var highlightedChecked = document.getElementById('highlightedFilter').checked;
                var unconfirmedChecked = document.getElementById('unconfirmedFilter').checked;
                var multiLayerOk = document.getElementById('multiLayerFilter').checked;
                document.getElementById('multiLayerFilter').disabled = !spvChecked;
                document.getElementById('multiLayerWrap').classList.toggle('disabled', !spvChecked);

                var ticketBuckets = [];
                var ticketCheckboxes = document.getElementsByClassName('ticket-filter');
                for (var t = 0; t < ticketCheckboxes.length; t++) {{
                    if (ticketCheckboxes[t].checked) {{
                        var hiAttr = ticketCheckboxes[t].getAttribute('data-hi');
                        ticketBuckets.push({{
                            lo: parseFloat(ticketCheckboxes[t].getAttribute('data-lo')) || 0,
                            hi: (hiAttr === null || hiAttr === '') ? Infinity : parseFloat(hiAttr)
                        }});
                    }}
                }}
                
                var rows = document.getElementsByClassName('deal-row');
                
                for (var i = 0; i < rows.length; i++) {{
                    var row = rows[i];
                    var type = row.classList.contains('buy') ? 'buy' : 'sell';
                    var company = row.getAttribute('data-company');
                    var isDirect = row.classList.contains('direct');
                    var isSPV = row.classList.contains('fund');
                    var isForward = row.classList.contains('forward');
                    var managementFee = parseFloat(row.getAttribute('data-management-fee')) || 0;
                    var carry = parseFloat(row.getAttribute('data-carry')) || 0;
                    var stage = row.getAttribute('data-stage');
                    var hasDataRoom = row.getAttribute('data-data-room') === 'Yes';
                    var isHighlighted = row.getAttribute('data-highlighted') === 'Yes';
                    var layers = (row.getAttribute('data-layers') || '').toLowerCase();
                    var isMultiLayer = layers.indexOf('2-layer') !== -1 || layers.indexOf('3-layer') !== -1;
                    var showLayer = multiLayerOk || !isMultiLayer;

                    var showBroker = true;  // 'Available for Brokers' filter removed

                    var showType = (buyChecked && type === 'buy') || (sellChecked && type === 'sell');
                    // Rows with no structure class are structure-agnostic and always pass this filter.
                    var noStructure = !isDirect && !isSPV && !isForward;
                    var showStructure = noStructure || (directChecked && isDirect) || (spvChecked && isSPV) || (forwardChecked && isForward);
                    var showFees = (managementFeeChecked || managementFee === 0) && (carryChecked || carry === 0);
                    var showUnconfirmed = unconfirmedChecked || row.getAttribute('data-unconfirmed') !== 'Yes';
                    
                    var dealMin = parseFloat(row.cells[6].innerText.replace(/[^0-9.-]+/g,'')) || 0;
                    var dealMax = parseFloat(row.cells[7].innerText.replace(/[^0-9.-]+/g,''));
                    if (isNaN(dealMax) || dealMax <= 0) {{
                        dealMax = Infinity;
                    }}
                    var showTicketSize = false;
                    for (var b = 0; b < ticketBuckets.length; b++) {{
                        if (dealMin < ticketBuckets[b].hi && dealMax >= ticketBuckets[b].lo) {{
                            showTicketSize = true;
                            break;
                        }}
                    }}
                    
                    var show = showType && showStructure && showFees && showUnconfirmed && 
                              showTicketSize && 
                              (!dataRoomChecked || hasDataRoom) &&
                              (!highlightedChecked || isHighlighted) &&
                              showBroker &&
                              showLayer;
                    
                    if (selectedCompanies.length > 0 && selectedCompanies.indexOf(company) === -1) {{
                        show = false;
                    }}

                    row.style.display = show ? '' : 'none';
                }}
                updateDealCount();
            }}

            // Deep-link support: ?company=NAME&side=bid|offer
            document.addEventListener('DOMContentLoaded', function () {{
                var dlParams = new URLSearchParams(window.location.search);
                var dlCompany = dlParams.get('company');
                var dlSide = (dlParams.get('side') || '').toLowerCase();
                var dlTouched = false;
                var dlFiltered = false;

                if (dlSide === 'bid' || dlSide === 'offer') {{
                    var dlBuyBox = document.getElementById('buyFilter');
                    var dlSellBox = document.getElementById('sellFilter');
                    if (dlBuyBox && dlSellBox) {{
                        dlBuyBox.checked = (dlSide === 'bid');
                        dlSellBox.checked = (dlSide === 'offer');
                        dlTouched = true;
                    }}
                }}

                if (dlCompany) {{
                    var dlBtn = document.getElementById(dlCompany);
                    if (dlBtn) {{
                        var dlHidden = document.getElementById('nonHighlightedCompanies');
                        if (dlHidden && dlHidden.contains(dlBtn) && dlHidden.style.display === 'none') {{
                            toggleNonHighlighted();
                        }}
                        if (selectedCompanies.indexOf(dlCompany) === -1) {{
                            toggleCompanyFilter(dlCompany);  // runs filterTable()
                            dlTouched = false;
                            dlFiltered = true;
                        }}
                        dlBtn.scrollIntoView({{block: 'center', behavior: 'smooth'}});
                    }}
                }}

                // Apply the default checkbox state once on load so the starting
                // count matches what any later filter click shows.
                if (!dlFiltered) {{
                    filterTable();
                    updateDealCount();
                }}
            }});

            var COPY_ICON_SVG = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"></rect><path d="M10.5 3.5v-1a1 1 0 0 0-1-1h-7a1 1 0 0 0-1 1v7a1 1 0 0 0 1 1h1"></path></svg>';
            var CHECK_ICON_SVG = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3 8.5l3.5 3.5L13 5"></path></svg>';

            function copyTextToClipboard(text) {{
                if (navigator.clipboard && window.isSecureContext) {{
                    return navigator.clipboard.writeText(text);
                }}
                return new Promise(function (resolve, reject) {{
                    var ta = document.createElement('textarea');
                    ta.value = text;
                    ta.setAttribute('readonly', '');
                    ta.style.position = 'fixed';
                    ta.style.top = '-1000px';
                    document.body.appendChild(ta);
                    ta.select();
                    var ok = false;
                    try {{ ok = document.execCommand('copy'); }} catch (e) {{ ok = false; }}
                    document.body.removeChild(ta);
                    ok ? resolve() : reject(new Error('Copy failed'));
                }});
            }}

            document.addEventListener('click', function (event) {{
                var btn = event.target.closest ? event.target.closest('.copy-id') : null;
                if (!btn) return;
                event.preventDefault();
                var dealId = btn.getAttribute('data-copy-id');
                copyTextToClipboard(dealId).then(function () {{
                    btn.classList.add('copied');
                    btn.innerHTML = CHECK_ICON_SVG;
                    btn.title = 'Copied ' + dealId;
                    clearTimeout(btn._copyTimer);
                    btn._copyTimer = setTimeout(function () {{
                        btn.classList.remove('copied');
                        btn.innerHTML = COPY_ICON_SVG;
                        btn.title = 'Copy deal ID';
                    }}, 1500);
                }}).catch(function () {{
                    btn.title = 'Copy failed';
                }});
            }});

            document.addEventListener('DOMContentLoaded', function () {{
                    function getCookie(name) {{
                        const value = `; ${{document.cookie}}`;
                        const parts = value.split(`; ${{name}}=`);
                        if (parts.length === 2) return parts.pop().split(';').shift();
                    }}

                    const params = new URLSearchParams(window.location.search);
                    const isAdmin = {'true' if _is_admin else 'false'};

                    if (isAdmin) {{
                        document.querySelectorAll('.nudge-bell').forEach(function(b) {{
                            var ts = localStorage.getItem('nudge_' + b.getAttribute('data-deal-id'));
                            if (ts && (Date.now() - parseInt(ts, 10)) < 2592000000) return;
                            b.style.display = 'inline-block';
                            var br = b.previousElementSibling;
                            if (br && br.tagName === 'BR') br.style.display = 'inline';
                        }});
                        document.querySelectorAll('.loi-send').forEach(function(a) {{
                            var ts = localStorage.getItem('loi_' + a.getAttribute('data-deal-id'));
                            if (ts && (Date.now() - parseInt(ts, 10)) < 2592000000) return;
                            a.style.display = 'inline-block';
                            var td = a.closest('td');
                            var br = td ? td.querySelector('.nudge-br') : null;
                            if (br) br.style.display = 'inline';
                        }});
                    }}

                    const cognitoCookie = getCookie('CognitoIdentityServiceProvider');
                    const hasAuthCode = params.get('code');

                    if (!isAdmin && !cognitoCookie && !hasAuthCode) {{
                        const modal = document.getElementById('authModal');
                        if (modal) {{
                            modal.classList.add('show', 'modal-force');
                            const tableElement = document.querySelector('table');
                            if (tableElement) {{
                                tableElement.style.display = 'none';
                            }}
                        }}
                    }}

                    updateDealCount();
                }});
        </script>

        <!-- PDF Generation Libraries and Script -->
        <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf-autotable/3.5.31/jspdf.plugin.autotable.min.js"></script>
        <script>
            window.jsPDF = window.jspdf.jsPDF;

            function downloadPDF() {{
                const doc = new jsPDF('l', 'pt', 'a4'); // Landscape mode, points, A4 size
                const pageWidth = doc.internal.pageSize.width;
                const margin = 10; // Reduce margin to maximize width
                
                // Generate filename based on active filters
                let filename = 'GraciaGroup';
                
                // Add deal type to filename if filtered
                const buyChecked = document.getElementById('buyFilter').checked;
                const sellChecked = document.getElementById('sellFilter').checked;
                if (buyChecked && !sellChecked) {{
                    filename += '-bids';
                }} else if (sellChecked && !buyChecked) {{
                    filename += '-offers';
                }}
                
                // Add structure to filename if filtered
                const directChecked = document.getElementById('directFilter').checked;
                const spvChecked = document.getElementById('spvFilter').checked;
                const forwardChecked = document.getElementById('forwardFilter').checked;
                
                let structures = [];
                if (directChecked) structures.push('direct');
                if (spvChecked) structures.push('spv');
                if (forwardChecked) structures.push('forward');
                
                // Only add structures if not all are checked (which means no filtering)
                if (structures.length > 0 && structures.length < 3) {{
                    filename += '-' + structures.join('-');
                }}

                // Add company filter if any
                if (selectedCompanies.length > 0) {{
                    if (selectedCompanies.length <= 3) {{
                        // If 3 or fewer companies, include their names
                        filename += '-' + selectedCompanies.join('-').replace(/\s+/g, '_');
                    }} else {{
                        // If more than 3, just indicate the count
                        filename += `-${{selectedCompanies.length}}companies`;
                    }}
                }}
                
                // Add date for versioning
                const today = new Date();
                const dateStr = today.toISOString().split('T')[0]; // YYYY-MM-DD format
                filename += `-${{dateStr}}`;
                
                // Clean up filename - replace spaces and special characters
                filename = filename.replace(/[^\w-]/g, '_').toLowerCase();

                function addHeaderAndFooter() {{
                    doc.setFontSize(10);
                    doc.setTextColor(52, 152, 219);
                    doc.text('Prepared by Chad Gracia • cgracia@rainmakersecurities.com • +1-917-549-8969', margin, 20);
                    
                    doc.setFontSize(8);
                    doc.setTextColor(127, 140, 141);
                    doc.text('To see full interactive report, visit: https://trades.graciagroup.com/', margin, doc.internal.pageSize.height - 20);
                }}

                try {{
                    doc.setFont("helvetica");
                    doc.setFontSize(22);
                    doc.setTextColor(44, 62, 80);
                    doc.text('Private Secondary Indications', margin, 50);
                    
                    doc.setFontSize(12);
                    doc.setTextColor(127, 140, 141);
                    doc.text(`Generated: ${{new Date().toLocaleString()}}`, margin, 70);

                    const visibleRows = Array.from(document.querySelectorAll('.deal-row'))
                        .filter(row => row.style.display !== 'none')
                        .map(row => Array.from(row.cells).map((cell, i) => {{
                            // Deal ID and Updated carry extra controls (copy
                            // button; nudge/LOI links). Take only the leading
                            // text so those never land in the export. Read the
                            // first child rather than splitting innerText:
                            // innerText collapses to textContent while the
                            // table is display:none for signed-out visitors,
                            // which used to leak the 🔔/✍️ glyphs through.
                            if (i === 0 || i === 12) {{
                                var lead = cell.firstChild ? cell.firstChild.textContent : cell.innerText;
                                return (lead || '').trim();
                            }}
                            return cell.innerText;
                        }}));

                    const columns = [
                        'Deal ID', 'Type', 'Company', 'Structure', 'Net', 'Gross', 
                        'Min Size', 'Max Size', 'LR PPS',
                        'LR Val (Bn)', 'Man. Fee', 'Carry', 'Updated'
                    ];
                    
                    doc.autoTable({{
                        startY: 100,
                        head: [columns],
                        body: visibleRows,
                        styles: {{
                            fontSize: 9,
                            cellPadding: 4,
                        }},
                        headStyles: {{
                            fillColor: [44, 62, 80],
                            fontSize: 10,
                            halign: 'center',
                            textColor: [255, 255, 255] // White text on dark header
                        }},
                        margin: {{ left: 20, right: 20 }}, // Keeps table within margins
                        tableWidth: "auto", // Automatically adjusts column widths
                        didDrawPage: function(data) {{
                            addHeaderAndFooter();
                        }}
                    }});

                    doc.addPage();
                    doc.setFontSize(14);
                    doc.setTextColor(44, 62, 80);
                    doc.text('DISCLAIMER', margin, 50);
                    
                    doc.setFontSize(10);
                    doc.setTextColor(127, 140, 141);
                    const disclaimer = document.getElementById('disclaimer').innerText;
                    const splitDisclaimer = doc.splitTextToSize(disclaimer, pageWidth - (margin * 2));
                    doc.text(splitDisclaimer, margin, 70);

                    addHeaderAndFooter();
                    
                    doc.save(`${{filename}}.pdf`);
                    
                }} catch (error) {{
                    console.error("Error generating PDF:", error);
                }}
            }}

        </script>
    </head>
    <body>
        {top_nav_html}{_rs_banner_html}

        <div class="header">
            <div class="title-row">
                <h1>Indications for Accredited Investors <span id="dealCount" class="deal-count"></span></h1>
            </div>
            <p class="subtitle">Search our full book of live private securities opportunities.</p>
            <div class="filter-section">
                <div class="filter-group">
                    <span class="filter-label">Type:</span>
                    <label class="checkbox-label"><input type="checkbox" id="buyFilter" checked onchange="filterTable()">Show Bids</label>
                    <label class="checkbox-label"><input type="checkbox" id="sellFilter" checked onchange="filterTable()">Show Offers</label>
                </div>
                <div class="filter-group"{_dg_hide}>
                    <span class="filter-label">Structure:</span>
                    <label class="checkbox-label"><input type="checkbox" id="directFilter" checked onchange="filterTable()"> Direct</label>
                    <label class="checkbox-label"><input type="checkbox" id="forwardFilter" checked onchange="filterTable()"> Forward</label>
                    <span class="fund-group">
                        <label class="checkbox-label"><input type="checkbox" id="spvFilter" checked onchange="filterTable()"> Fund</label>
                        <span class="sub-filter" id="multiLayerWrap">(<label class="checkbox-label"><input type="checkbox" id="multiLayerFilter" checked onchange="filterTable()"> Multi-Layer</label>)</span>
                    </span>
                </div>
                <div class="filter-group"{_dg_hide}>
                    <span class="filter-label">Fees:</span>
                    <label class="checkbox-label"><input type="checkbox" id="managementFeeFilter" checked onchange="filterTable()"> Management</label>
                    <label class="checkbox-label"><input type="checkbox" id="carryFilter" checked onchange="filterTable()"> Carry</label>
                </div>
            </div>
        </div>
        <div class="ticket-size-filter">
            <div class="filter-row">
                <div class="slider-group"{_dg_hide}>
                    <span class="filter-label">Ticket Size:</span>
                    <label class="checkbox-label"><input type="checkbox" class="ticket-filter" data-lo="0" data-hi="250000" checked onchange="filterTable()"> &lt;$250K</label>
                    <label class="checkbox-label"><input type="checkbox" class="ticket-filter" data-lo="250000" data-hi="500000" checked onchange="filterTable()"> $250K–$500K</label>
                    <label class="checkbox-label"><input type="checkbox" class="ticket-filter" data-lo="500000" data-hi="1000000" checked onchange="filterTable()"> $500K–$1M</label>
                    <label class="checkbox-label"><input type="checkbox" class="ticket-filter" data-lo="1000000" data-hi="5000000" checked onchange="filterTable()"> $1M–$5M</label>
                    <label class="checkbox-label"><input type="checkbox" class="ticket-filter" data-lo="5000000" data-hi="" checked onchange="filterTable()"> $5M+</label>
                </div>
                <div class="right-filters">
                    <div class="bottom-filter-group">
                        <label class="checkbox-label"><input type="checkbox" id="dataRoomFilter" onchange="filterTable()"> Data Room</label>
                    </div>
                    <div class="spacer"></div>
                    <div class="bottom-filter-group">
                        <label class="checkbox-label"><input type="checkbox" id="highlightedFilter" onchange="filterTable()"> Highlighted Deals</label>
                    </div>
                    <div class="spacer"></div>
                    <div class="bottom-filter-group">
                        <label class="checkbox-label"><input type="checkbox" id="unconfirmedFilter" checked onchange="filterTable()"> Show unconfirmed</label>
                    </div>
                </div>
            </div>
            </div>
        </div>

        <div class="company-filter">
            <strong>Highlighted Companies:</strong>

            <!-- Always visible: Highlighted Companies -->
            <div id="highlightedCompanies">
                {highlighted_company_buttons}
                <button class="company-btn show-all-btn" onclick="toggleNonHighlighted()">Show All Companies ▼</button>
            </div>

            <div id="nonHighlightedCompanies" style="display: none;">
                {non_highlighted_company_buttons}
            </div>

        </div>

        {_dg_admin_html}{_dg_box_html}<div class="table-toolbar">
            <button class="toolbar-btn" onclick="location.reload()">Show All</button>
            <button class="toolbar-btn" onclick="downloadPDF()">Download Selected Deals</button>
        </div>

        <table id="dealsTable">
            <thead>
                <tr>
                    <th>Deal ID</th>
                    <th>Type</th>
                    <th>Company</th>
                    <th>Structure</th>
                    <th>Net</th>
                    <th>Gross</th>
                    <th title="Minimum allocation size">Min Size</th>
                    <th title="Maximum allocation size">Max Size</th>
                    <th title="Last round price per share">LR PPS</th>
                    <th title="Last round valuation, in $ billions">LR Val (Bn)</th>
                    <th>Man. Fee</th>
                    <th>Carry</th>
                    <th>Updated</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
        
        <div id="disclaimer">{DISCLAIMER_HTML}</div>
        <div id="authModal" class="modal">
            <div class="modal-content">
                <h2>Private Secondary Indications</h2>
                <p>This platform provides research and pricing for accredited investors.</p>
                <div class="modal-buttons">
                    <a href="https://us-east-1dsttcaqx7.auth.us-east-1.amazoncognito.com/login?client_id=71vrglkidm13jb73u7nje3d1t2&response_type=code&scope=openid+email&redirect_uri=https://trades.graciagroup.com" 
                        class="modal-btn primary-btn">Sign In or Register</a>
                </div>
            </div>
        </div>
        {deal_switcher_html}
    </body>
    </html>
    """
    
    _page_response = {
        'statusCode': 200,
        'headers': {'Content-Type': 'text/html'},
        'body': html_content
    }
    if _admin_param_ok:
        _page_response['cookies'] = [
            f"admin_key={ADMIN_KEY}; Max-Age=31536000; Path=/; Secure; HttpOnly; SameSite=Lax"
        ]
    if dg_preview or dg_switch_enabled():
        _page_response['headers']['Cache-Control'] = 'private, no-store'
    return _page_response


# --- First touch (shared verbatim: chadgracia/trades and chadgracia/CRMDealDetails) ---
# Remembers how a visitor first found us, in a first-party cookie readable across
# *.graciagroup.com: gg_ft = <channel>~<host>~<path>~<YYYYMMDD>. No personal data and nothing
# stored server-side; trades reads it once, when a brand-new login is created.
# chadgracia/web-builder writes the same cookie from src/components/Analytics.astro.
FT_COOKIE = "gg_ft"
FT_AI_HOSTS = ("chatgpt.com", "chat.openai.com", "claude.ai", "perplexity.ai", "gemini.google.com",
               "copilot.microsoft.com", "copilot.com", "grok.com", "x.ai", "meta.ai", "chat.deepseek.com",
               "chat.mistral.ai", "you.com", "notebooklm.google.com")
FT_MAIL_HOSTS = ("mail.google.com", "outlook.live.com", "outlook.office.com", "outlook.office365.com",
                 "mail.yahoo.com", "lambda-url.us-east-1.on.aws")   # last one = our mailer click page
FT_SEARCH_RE = re.compile(r"(^|\.)(google|bing|duckduckgo|yahoo|ecosia|yandex|baidu|startpage|qwant|kagi"
                          r"|search\.brave)\.[a-z.]{2,6}$")


def _ft_host_in(host, hosts):
    return any(host == h or host.endswith("." + h) for h in hosts)


def ft_channel(referrer, utm_source=""):
    """(channel, host) for a referrer URL + utm_source; (None, '') = says nothing new."""
    try:
        host = (urllib.parse.urlsplit(str(referrer or "")).hostname or "").lower()
    except ValueError:
        host = ""
    utm = re.sub(r"[^a-z0-9.-]", "", str(utm_source or "").lower())[:40]
    if host.startswith("www."):
        host = host[4:]
    if _ft_host_in(host, FT_AI_HOSTS) or _ft_host_in(utm, FT_AI_HOSTS):
        return "ai", host if _ft_host_in(host, FT_AI_HOSTS) else utm
    if _ft_host_in(host, FT_MAIL_HOSTS) or utm in ("mailer", "newsletter", "email"):
        return "email", host or utm
    if _ft_host_in(host, ("linkedin.com", "lnkd.in")) or "linkedin" in utm:
        return "linkedin", "linkedin.com"
    if FT_SEARCH_RE.search(host):
        return "search", host
    if _ft_host_in(host, ("amazoncognito.com",)):
        return None, ""
    if host == "graciagroup.com":
        return "website", host
    if _ft_host_in(host, ("graciagroup.com",)):
        return None, ""
    if host:
        return "referral", re.sub(r"[^a-z0-9.-]", "", host)[:60]
    return "direct", ""


def ft_parse(raw):
    """gg_ft value -> {channel, host, page, first_seen}, or None when missing / malformed."""
    p = str(raw or "").split("~")
    if len(p) != 4 or not re.fullmatch(r"[a-z]{2,12}", p[0]) or not re.fullmatch(r"\d{8}", p[3]) \
            or not re.fullmatch(r"[a-z0-9.-]{0,60}", p[1]) or not re.fullmatch(r"/[A-Za-z0-9/_.-]{0,80}", p[2]):
        return None
    return {"channel": p[0], "host": p[1], "page": p[2], "first_seen": f"{p[3][:4]}-{p[3][4:6]}-{p[3][6:]}"}


def ft_cookie(event):
    """Set-Cookie string for this page view, or None. First known channel wins; a stored
    'direct' is replaced once by a later visit that does say where it came from."""
    event = event if isinstance(event, dict) else {}
    qp = event.get("queryStringParameters") or {}
    method = ((event.get("requestContext") or {}).get("http") or {}).get("method") or "GET"
    if method != "GET" or any(k in qp for k in ("code", "view", "admin_key", "auth", "sso")):
        return None
    raw = [c for c in (event.get("cookies") or [])]
    hdrs = {str(k).lower(): v for k, v in (event.get("headers") or {}).items()}
    raw += str(hdrs.get("cookie") or "").split(";")
    old = next((ft_parse(c.strip()[len(FT_COOKIE) + 1:]) for c in raw
                if c.strip().startswith(FT_COOKIE + "=")), None)
    if old and old["channel"] != "direct":
        return None
    channel, host = ft_channel(hdrs.get("referer"), qp.get("utm_source"))
    if channel is None or (old and channel == "direct"):
        return None
    deal = str(qp.get("deal_id") or "")
    path = f"/deal/{deal}" if deal.isdigit() else str(event.get("rawPath") or "/")
    path = re.sub(r"[^A-Za-z0-9/_.-]", "", path)[:80]
    val = f"{channel}~{host}~{path if path.startswith('/') else '/' + path}~{time.strftime('%Y%m%d', time.gmtime())}"
    return f"{FT_COOKIE}={val}; Max-Age=15552000; Domain=.graciagroup.com; Path=/; Secure; SameSite=Lax"


def ft_apply(event, response):
    """Add the first-touch cookie to a normal HTML page. Never raises, never touches the body."""
    try:
        if isinstance(response, dict) and response.get("statusCode") == 200 \
                and "text/html" in str((response.get("headers") or {}).get("Content-Type", "")):
            c = ft_cookie(event)
            if c:
                return dict(response, cookies=list(response.get("cookies") or []) + [c])
    except Exception as e:
        logger.warning(f"first touch skipped ({type(e).__name__})")
    return response
# --- end first touch shared block ---


_handle_request = lambda_handler


def lambda_handler(event, context):
    """AWS entry point: the page itself, plus the first-touch cookie."""
    return ft_apply(event, _handle_request(event, context))
