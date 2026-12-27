# Project rules for Claude

- Always commit and push directly to `main`. Do not create review branches.

## RMS Restricted companies (Dec 27 2026, Chad: can't be seen by anyone, admins included)
- Pipeline company field RMS Restricted `custom_label_4011458` = `7217010`, read from companies.json (hourly, same pass as Transferability) plus `restricted-issuers.json` (daily, daily-brief). `tr_filter_deals` drops their deals for public AND admin, so the grid, both deal indexes and the feed follow; also dropped from the company buttons and the sitemap output (kept in served-deals.json). `?company=<restricted>` shows a "<name> is restricted" banner. Never print the full restricted list on a public page. Tests: `tests/test_restricted.py`.

## Unconfirmed rule (_load_pipeline_updated_at / _unconfirmed_since)
- MUST stay identical to `unconfirmed_status()` in chadgracia/CRMDealDetails so the grid's
  amber clock and the deal page agree. Change both together.
- Data: per-deal record from `s3://full-pipeline-cache/deals.json` (Last Confirmed
  `custom_label_4012491`, `updated_at` as aware UTC datetime — Pipeline "YYYY/MM/DD HH:MM:SS +0000"
  or ISO, None if missing/unparseable — Refresh, Seller Role, stage), cached 10 min.
- Never Unconfirmed: Hold stage 2094373, deals missing from deals.json, Refresh
  `custom_label_3994687` = 0. Threshold = Refresh days, else 30 for Seller Role 7020357, else 60.
- Effective date = the newer of Last Confirmed and the UTC date of `updated_at` (any Pipeline
  edit counts as confirmation). Unconfirmed = no effective date, or older than the threshold.
  Tooltip: "Unconfirmed · last confirmed <Mon D, YYYY>" (effective date) or
  "Unconfirmed · not recently confirmed".
- Restore exception: stale-deal-scanner logs to `s3://full-pipeline-cache/obsolete-review/log.json`
  (`{"entries": [{deal_id, action, at}]}`), loaded in the same 10-min cache. Per deal take the
  LATEST entry (newest `at`; tie/unreadable → later in list). If it is `"restored"`, `updated_at`
  counts only when > 15 min after its `at` (unreadable `at` → ignore `updated_at`); otherwise
  Last Confirmed alone. Missing/unreadable/malformed log = no restores. Never raises.
- Tests: `python3.12 -m unittest discover -s tests` (tests/test_unconfirmed.py).

## Deal gate (shared block, identical in chadgracia/trades and chadgracia/CRMDealDetails)
- Code between `# --- Deal gate (shared verbatim ...` and `# --- end deal gate shared block ---`
  is the same in both repos; change both together. Tests: `tests/test_deal_gate.py`.
- Switch: `s3://full-pipeline-cache/deal-gate.json` `{"enabled": bool, "updated_at": iso}`, cached 60 s;
  missing/unreadable keeps the container's last value, else OFF. Switch OFF = non-admin output
  unchanged (golden files in `tests/fixtures/` were rendered by the pre-gate code; keep them passing).
  Admin page + On/Off: trades `/?view=deal-gate`. Admin preview anywhere: `&gate_preview=anon|pending|blocked|cleared|confirm|confirmed`.
- Emails: `_person_emails` (same helper in both repos) reads all three Pipeline slots: email, email2,
  home_email (+ any other email* field), lowercased and trimmed. people-slim carries email2 / home_email once
  syndicate-dash's rebuild_slim has rebuilt it (trades admin page row "People with a second or home email").
- Viewer state from people-slim.json (`_people_slim_status_index`, never people.json), loaded only
  when the request carries gg_id / gg_view / gp. Investor Level `custom_label_3923758` (ids hardcoded):
  cleared ONLY Substantive 7162165, Accredited Investor 6950563, Qualified Client 7209227, Qualified Purchaser
  6950564; blocked Non-Accredited 6950562; pending everything else (Hold 7161646, Self-Confirmed 7223459,
  Unknown 6950561, blank, other ids, unmatched gg_id email). Index unreadable: identified viewer = cleared.
- A valid personal link (gg_view / gp) clears whatever the level, unless that record is hard-blocked or
  Non-Accredited. `s3://full-pipeline-cache/deal-gate/approved.json` `{pid: iso}` (written by daily-brief Approve):
  a pid approved in the last 3 h is cleared unless hard-blocked (cached 60 s, missing = {}).
- Details form ("Request access to deal terms" / "Securities rules limit deal pricing to accredited investors. Tell us
  who you are and we'll confirm your access within one business day.") replaces the confirm button: shown to a signed-in pending
  viewer with no CRM record or a blank / Unknown / Hold record (`dg_self_confirm_token` -> ("details", adf1 token
  bound to `dg_email_tag(email)`)). First / Last name (required), Country (`DG_COUNTRIES` select), Employer
  (optional), LinkedIn profile (optional; `dg_normalize_linkedin`: linkedin.com only -> https://www.linkedin.com/...,
  max 200, else saved blank; queue + Chad email only, never Pipeline), radio "I am an accredited investor" (yes) / "I'm not sure" (unsure). POST trades `/?view=access-details`
  (`_dg_access_details`): same-site, honeypot, 10/IP/hour, 5/address/day, signed form token; email from the
  session only; anonymous/cleared/blocked = 403. Fields capped at 80 chars, control chars stripped
  (`dg_clean_field`), escaped on render. Saves first_name, last_name, country, employer, accredited, details_at,
  from (path) on the queue item (`dg_queue_details`; declined addresses not re-added). Pipeline (existing person
  only): first/last name only where blank or a placeholder (`dg_name_is_placeholder`); an accredited "yes" on a
  blank / Unknown / Hold record = Investor Level Self-Confirmed 7223459 + note, exactly like the confirm button.
  No snapshot match -> ONE live Pipeline lookup by exact email (`_dg_live_person_id`, 3 s timeout, read-only)
  and a match is treated like a snapshot match; daily-brief later links / fills placeholder names once for items
  still without person_id. Never creates people or companies. One email to Chad per address per 24 h (`deal-gate/requests/accessdetails/sent/`),
  Review link only when trades has BRIEF_PAGE_URL + BRIEF_PAGE_KEY. Otherwise never clears the gate. Exception, domain auto-approval (`_dg_auto_approve`, trades-only): an accredited "yes" from a requester with a CRM record whose corporate email domain (`dg_auto_domain`: not FREE_EMAIL_DOMAINS, Rainmaker, public-suffix-only, single-label or IP) is shared by another people-slim record with Investor Level Substantive / Accredited Investor / Qualified Client / Qualified Purchaser (none of Hold / Non-Accredited / Self-Confirmed) and Transactor Type VC/PE Fund 6484808 / Institution 6484812 / Hedge Fund 7037492 / Family Office 6484811 / Syndicator 6859893 (never Natural Person 6484810 or a broker type) (`dg_auto_can_vouch`; index `dg_vouch_by_domain` built in the people-slim pass), and whose live record is not Intermediary-Co-Broker 6577160, Source = RMS (field "Source" resolved live, unresolvable = no auto) or Non-Accredited: trades POSTs act=auto_approve to daily-brief's access-queue endpoint (BRIEF_PAGE_URL + BRIEF_PAGE_KEY; unset = off), which does Pipeline Substantive FIRST, then a note "Deal access auto-approved: email domain <d> matches <name> (person id <id>), Investor Level <level>.", approved.json, queue.json "auto_approved" (never "items") and its existing approval email. Only on ok: not queued, level cached Substantive, Chad gets "Auto-approved: Access request: ..." with the voucher line (no 24 h limit). Any failure = queued exactly as before. Afterwards the viewer
  sees "Thanks, <first>. We'll review your details and email you within one business day." (yes) or "...Please
  complete the Investor Qualification Form so we can review your access. We'll email you once it's reviewed." (unsure), from the queue item (cached 60 s) or the `gg_ad` cookie (answer only, 7 d).
  The old `POST /?view=self-confirm` route still works; Self-Confirmed viewers without details see `DG_SC_THANKS_TEXT`.
  Previews: `&gate_preview=confirm` (form), `confirmed`, `details-yes`, `details-unsure`.
- Approve link: Chad's "Access request" email (never intermediary / auto-approved ones) ends with "Approve or decline:"
  -> daily-brief `?view=access-approve&t=<token>` (`_dg_approve_token`: HMAC with VIEW_LINK_SECRET, same per address).
  Only sha256(token) is stored, as `link_hash` + `link_at` on the queue item. Opening it must never approve by itself
  (mail scanners open links); the page's buttons POST.
- Access queue `s3://full-pipeline-cache/deal-gate/queue.json` `{"items": {email: {email, person_id, reason,
  first_at, last_at}}, "declined": {email: iso}}`: written via the shared `dg_queue_add` / `dg_queue_signup` by
  trades (self-confirm; first gated grid load) AND CRMDealDetails (first gated deal-page load): switch ON, a
  signed-in viewer with no record or a Hold record = "signup", once per email; never anonymous; declined emails
  only return by self-confirming. Fail-soft, one log line, no address logged.
  daily-brief reads it and Approves (Substantive + approved.json, then ONE "Your access is approved" email to
  that address from MAILER_FROM with a link to the saved /deal/<id> or the grid) / Declines (Hold + declined, no email).
- Hard block (beats every Investor Level, cleared matches, personal links and self-confirm; viewer just sees
  the neutral "access is being reviewed" box): a people-slim record is hard-blocked (rec[5]) if any email is
  @rainmakersecurities.com / @rainmakerapac.com (or subdomain) or in `DG_HARD_EMAILS` (= daily-brief
  MAILER_BLOCK_EMAILS), or Transactor Type `custom_label_3759163` has 6577160 / 6888332 / 6888333.
  There is NO Source = RMS rule (removed; Chad handles RMS-sourced contacts manually).
  The gg_id email itself is checked against the email rules even with no record or an unreadable index.
  `dg_record_state` -> "hard"; `dg_combine`: any "hard" -> "blocked".
- Broker override: Partner Desk Response `custom_label_4011837` = Partner – Registered 7218528 (set by Chad only;
  PD_WRITABLE / PD_OPTION_MAP can never write it) on a matched record = "partner" state: cleared whatever the level,
  lifts the hard block (email rules and broker Transactor Types), personal links too (record field rec[6]). No other
  Partner Desk Response value changes anything. Admin row "Broker access (Partner – Registered)".
- Hard-blocked viewers (not Non-Accredited) see the Partner Desk box: "Brokers and advisers" / "Brokers, advisers and
  finders see deal terms through our Partner Desk." + "Open the Partner Desk" (DG_PD_URL); preview `&gate_preview=broker`.
  Non-Accredited keeps the neutral message.
- Access form third answer "I represent clients (broker, adviser or finder)" (accredited = "intermediary"): saved in
  queue.json section "intermediaries" (never the investor "items"; any investor item for the address is removed, never
  "declined"), no Investor Level, email subject "Access request (intermediary): <first> <last>", thank-you with the
  Partner Desk button. Every queue writer (trades, daily-brief) keeps the other sections of queue.json.
- Personal links: env `VIEW_LINK_SECRET` (empty = links off). `?v=<pid>.<exp>.<sig>` (sig over
  `view1|pid|exp`, 183 d) -> 302 + cookie `gg_view` (sig over `viewc1|pid|exp`, 183 d; Max-Age 183 d).
  `dg_verify_token` also refuses any token whose remaining life exceeds its prefix's policy TTL (+300 s), so
  pre-change 12-month gg_view cookies no longer work. gg_view is VIEW-ONLY: never signed in, never gg_id,
  never an SSO token.
- Redirects: every deal-gate redirect is absolute on DG_SITE and drops DG_STRIP_PARAMS. Deal pages sit behind
  API Gateway "Trades" (HTTP proxy -> Function URL): the Lambda sees rawPath "/" and ?deal_id=, so
  CRMDealDetails passes `public_path="/deal/{id}"`, `drop=("deal_id",)` to dg_link_redirect / dg_current_path.
  Never rebuild a public URL from the event path in CRMDealDetails.
- Anonymous gate box: "Deal terms are shown to investors we work with"; "Already a client? Enter your email for
  a one-click link." + Send link; "New here? Create a login and we'll review your access." + Request access button
  (`.gate-btn`, Cognito sign-up URL); after Send link: "If that address is on file, a link is on its way. Not a
  client yet?" + the same button.
- Gated output uses fixed placeholders in `<span class="gated">`; real values must not appear anywhere
  in the response. Request logs go through `dg_redacted_event` (no cookies, body, or link/key params; header values
  such as Referer pass through `dg_redact_url`, which blanks DG_STRIP_PARAMS values).
- trades-only: `POST /?view=view-link-request` (email-me-a-link, SES, limits in
  `full-pipeline-cache/deal-gate/requests/`), `POST /?view=self-confirm`, admin JSON `/?view=view-link`.

## Compare offers (`/?view=compare[&company=<id or name>][&deal=<id>]`)
- One page for SPV units and direct transfers, behind the deal gate. Not cleared = company name, gate box and fixed placeholders only; no
  terms and no count. Fails closed (503) when deals, companies, visibility overrides or people-slim can't be read. noindex, no-store.
- Shared block `cmp_*` between `# --- Compare offers (shared verbatim ...` and `# --- end compare offers shared block ---` is the same in trades
  and CRMDealDetails (button only); change both together. Offers = live Sell deals (Inquiry, Firm, Matched, Confirm), SPV or Direct (never
  forwards), not Private / Interested-only, not transfer-blocked, not restricted, not through a broker. Button and company list need `CMP_MIN_OFFERS` (2).
- Ranking (in `CMP_JS`, between @@CORE_BEGIN / @@CORE_END, node-tested): money back / everything paid. Our commission goes on top (Blockbook's bands
  and tier discounts) unless the entry price is a Gross price, which already includes it. Fee maths = Blockbook `compare_net_multiple`.
- Disclosures (Chad, Dec 27 2026; modelled on FINRA Rules 2210(d)(1)(F) and 2214, compliance approval pending): the "Hypothetical illustration" box stays ABOVE
  the results and "Important information" stays open below them. Wording stays neutral ("highest estimate", never "best"); a loss case (0.5x) is offered.
- Never on the page: seller / firm names, deal value, partner fee. A buyer (or colleague) on a live introduction for the company sees no other offers.
- Blockbook (syndicate-dash) sends signed-in buyers here; its own `?view=compare` is for sellers and admin.
- `POST /?view=compare-beat`: cleared viewers only, one email to Chad, 5 per viewer per day, no Pipeline writes. Tests: `tests/test_compare.py`.

## Partner data feed (`?view=data-feed&token=`, `?view=data-feed-admin`)
- Private CSV for approved data partners (PM Insights / MSCI template + DealID, DealURL). Handled at the top of
  `lambda_handler`, before the event log line. Tokens ONLY from env `DATA_FEED_TOKENS` (`{token: partner}`),
  `hmac.compare_digest`; missing / bad / empty / malformed = plain 404 "Not found". Log partner name only, never the token.
- Rows: `tr_filter_deals(_load_deals_from_s3(), admin=False)` (same source + filters as a cleared grid viewer), grid
  stages Firm/Inquiry/Confirm only, raw Hold stage dropped, plus companies in `full-pipeline-cache/restricted-issuers.json`
  (missing file = none; any other read error = 503, fails closed). Fields from cached deals.json / companies.json
  (`feed_row`); never Pipeline at request time. Sort IssuerName, IndicationType, DealID.
- 120 fetches / partner / hour per container -> 429. Compliance log `data-feed-log/<UTC date>.jsonl` (ts, partner, ip,
  user_agent, rows) and first-of-day CSV `data-feed-snapshots/<partner-slug>/<date>.csv`; failures never break the response.
- Admin JSON: partner names, rows_now, rows_served_today, last 20 log entries (ADMIN_KEY; anything else = 404).
- IAM: Get/Put on `full-pipeline-cache/data-feed-log/*`, `data-feed-snapshots/*`; Get on `restricted-issuers.json`.
- Tests: `tests/test_data_feed.py`.

## First touch (gg_ft cookie) — shared with trades, CRMDealDetails and web-builder
- `ft_*` block at the end of `lambda_function.py` is verbatim the same in trades and CRMDealDetails; web-builder has a JS twin
  in `src/components/Analytics.astro`. Change all three together. `<channel>~<host>~<path>~<YYYYMMDD>`, no personal data.
- `lambda_handler` = `ft_apply(event, _handle_request(...))`: adds the cookie to normal HTML pages, never changes the body.
  Page tests call `_handle_request`; the cookie is covered by `tests/test_first_touch.py`.
- On a brand-new login trades writes `full-pipeline-cache/deal-gate/requests/attribution/<sha256(email)>.json`; pipeline-agent
  reads it to set the lead's Source (`_record_signup_source`), only when Source is blank.

## SECURITY RULES — MANDATORY (read before any change)

This repo is PUBLIC, and so are its GitHub Actions logs. Secrets have leaked from Chad's repos 5-6 times. Never again.

1. No secret value ever goes in code, tests, docs, comments, commit messages, PR text or logs. That includes API keys, admin keys, HMAC/signing secrets, tokens, passwords, and any URL containing `key=`, `token=` or `sso=`. Secrets come from `os.environ[...]` (Lambda environment variables) or `s3://pipeline-token/` only. Tests use obvious fakes like `"test-key"`.
2. Every `aws lambda ...` command in a workflow must end with `> /dev/null`. Lambda API responses include every environment variable, and the logs are public. Never print the environment (`printenv`, `env`, `set -x`, or `print(os.environ)`).
3. Never log or print a secret, even partially, or a request URL that carries one.
4. `.github/scripts/secret_guard.py` runs automatically before every `git commit` and `git push` (via `.claude/settings.json`), and again in CI. If it blocks you, remove the secret and move the value to an environment variable. NEVER bypass, weaken, delete or skip the guard, and never use `--no-verify` or `secret-guard: allow` to get past it without Chad's explicit approval.
5. A new secret needs Chad to add a Lambda environment variable first. Tell him the exact variable name. Code that reads it ships after that.
6. Before finishing, run `python3 .github/scripts/secret_guard.py --tree` and report the result.
7. NEVER build anything that asks for, collects, uploads, stores, emails or processes client identity data — tax IDs, SSNs, passports, driver's licenses, other government IDs, or dates of birth. Chad does not want or need it; identity verification is handled by Rainmaker's own forms. If a task seems to need it, stop and ask Chad.
