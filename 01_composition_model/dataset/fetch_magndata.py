"""
MAGNDATA fetcher for the v1.1 dataset build.

Politely retrieves the MAGNDATA magnetic-structure entries (Bilbao
Crystallographic Server) and distills them into a composition-level CSV for
the v1_dataset_pipeline:

    data/raw/magndata.csv
    columns: label, formula, ordering, ordering_page, ordering_mcif,
             net_uB_per_magatom, transition_temperature_K, incommensurate,
             msg, url

USAGE (run on YOUR machine/cluster — one pass, throttled):
    python fetch_magndata.py --contact you@university.edu --limit 10   # smoke test
    python fetch_magndata.py --contact you@university.edu              # full pull
    python fetch_magndata.py --from-dump path/to/mcifs/                # maintainer dump
    python fetch_magndata.py --selftest                                # offline, no network

POLITENESS CONTRACT (do not weaken):
  * single pass; every page/mcif cached in --cache so re-runs never re-fetch
  * --delay 1.5 s between requests (default; do not go below 1.0)
  * identifies itself via User-Agent with your contact address (--contact)
  * checks robots.txt first; refuses paths disallowed for '*' unless you
    explicitly pass --ignore-robots (only after maintainer permission)
  * prefer the maintainers' bulk export if one is available;
    then use --from-dump on their files instead of crawling

ORDERING CLASSIFICATION (composition-level, conservative, all inputs flagged):
  1. ordering_mcif (PRIMARY): computed from the mcif — moments of the
     asymmetric unit are propagated by the magnetic symmetry operations
     (axial-vector rule m' = theta * det(R) * R * m, plus magnetic
     centerings), summed over the cell with the unit-axis metric, and
     normalized per moment-bearing atom:
         |net|/N_mag >= 0.05 uB  ->  FM if every orbit moment has
                                     cos(angle to net) >= 0.7 else FiM
         |net|/N_mag <  0.05 uB  ->  AFM
  2. ordering_page (ADVISORY): FM/FiM/AFM word harvested from the entry page.
     Page prose can contain phrases like "ferromagnetic layers coupled
     antiferromagnetically" (verified on entry 0.3), so it never overrides
     the computation; disagreements are counted in the funnel.
  3. final `ordering` = mcif computation if available else page word.
  Incommensurate entries (label 1.*) are tagged incommensurate=1 and their
  computed ordering is advisory only (modulated moments); the downstream
  Magnet-NNk gate admits only FM/FiM, so these do not enter silently.

The v1.1 sources.py loader ("magndata") consumes the CSV; ORDERING_RANK
already places MAGNDATA above NEMAD/CURATED.
"""
import argparse
import csv
import hashlib
import math
import os
import re
import ssl
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

# The Bilbao server answers under several hostnames (.eus is the current
# university TLD; .es is legacy). As observed 21 Jul 2026 from two independent
# networks, the HTTPS endpoints present a certificate that does not match the
# hostname, and a browser falls back to PLAIN HTTP ("Not secure", https struck
# through) — i.e. the site is effectively HTTP-only today. We therefore probe
# HTTPS first (in case the cert is ever fixed) and fall back to HTTP, exactly
# as a browser does. Public read-only scientific data; the output is
# sanity-checked downstream (ordering distribution + known anchors).
DEFAULT_HOSTS = [
    "https://www.cryst.ehu.eus/magndata/",
    "http://www.cryst.ehu.eus/magndata/",
    "https://www.cryst.ehu.es/magndata/",
    "http://www.cryst.ehu.es/magndata/",
]
BASE = DEFAULT_HOSTS[0]  # provisional; resolved at runtime


def _match_scheme(url, base):
    """If the working base is plain HTTP, rewrite same-host absolute https://
    links (from the site's own HTML) to http:// so the crawl never jumps back
    onto the broken HTTPS endpoint."""
    if not url or not base.startswith("http://"):
        return url
    b = urllib.parse.urlparse(base)
    u = urllib.parse.urlparse(url)
    if u.scheme == "https" and u.netloc == b.netloc:
        return urllib.parse.urlunparse(("http",) + tuple(u)[1:])
    return url
LABEL_RE = re.compile(r"[?&](?:index|this_label|label)=(\d+\.\d+)")
ANY_LABEL_RE = re.compile(r"\b(\d{1,2}\.\d{1,4})\b")
HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.I)


def log(msg):
    print(f"[magndata] {msg}", flush=True)


# ================================================================ HTTP layer
def make_opener(contact, insecure=False):
    ua = (f"magnetgen-research-fetcher/1.0 (+contact: {contact or 'not-set'}; "
          f"academic single-pass retrieval; throttled)")
    handlers = []
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    op = urllib.request.build_opener(*handlers)
    op.addheaders = [("User-Agent", ua)]
    return op


def resolve_base(opener, override=""):
    """Probe candidate hostnames; return the first that serves the MAGNDATA
    page. Reports every failure so cert problems are visible."""
    hosts = [override] if override else DEFAULT_HOSTS
    errors = []
    for h in hosts:
        try:
            with opener.open(h, timeout=30) as r:
                head = r.read(20000).decode("utf-8", "replace")
            if "magndata" in head.lower() or "magnetic" in head.lower():
                log(f"host resolved: {h}")
                return h
            errors.append(f"{h}: responded but does not look like MAGNDATA")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{h}: {exc}")
    for e in errors:
        log(f"  probe failed -> {e}")
    if any("CERTIFICATE_VERIFY_FAILED" in e for e in errors):
        raise SystemExit(
            "all hosts failed; certificate verification errors detected "
            "(server-side TLS misconfiguration, seen from multiple networks "
            "on 21 Jul 2026). Re-run with --insecure to skip verification "
            "for this public read-only pull, or pass --base <url>.")
    raise SystemExit("all hosts failed; check connectivity or pass --base <url>.")


def robots_allows(opener, base, path, ignore):
    """Fetch robots.txt once; return (allowed, note). Missing/unreadable
    robots.txt => allowed (standard), but noted. Disallow for '*' on our
    path => refuse unless --ignore-robots."""
    try:
        with opener.open(urllib.parse.urljoin(base, "/robots.txt"), timeout=30) as r:
            txt = r.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return True, f"robots.txt not readable ({exc}); proceeding (standard interpretation)"
    active, dis = False, []
    for line in txt.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip().lower(), v.strip()
        if k == "user-agent":
            active = (v == "*")
        elif k == "disallow" and active and v:
            dis.append(v)
    hit = [d for d in dis if path.startswith(d) or d == "/"]
    if hit and not ignore:
        return False, f"robots.txt disallows {hit} for '*' — stopping (use --ignore-robots ONLY with maintainer permission)"
    if hit:
        return True, f"robots.txt disallows {hit} but --ignore-robots set (maintainer permission asserted)"
    return True, "robots.txt permits this path"


class Fetcher:
    def __init__(self, opener, cache_dir, delay):
        self.opener, self.cache, self.delay = opener, cache_dir, delay
        self.n_net, self.n_cache = 0, 0
        os.makedirs(cache_dir, exist_ok=True)
        self._last = 0.0

    def get(self, url):
        # Percent-encode ONLY non-ASCII bytes (some MAGNDATA mcif filenames
        # contain invisible Unicode like U+2062, which breaks urllib's ASCII
        # request line). Every printable-ASCII character — including the
        # parentheses/brackets in organic-compound filenames like
        # tmp/0.70_Na3Co(CO3)2Cl.mcif — must pass through LITERALLY: the
        # server 404s the %28/%29-encoded forms (verified 21 Jul). Identity
        # for all-ASCII URLs, so cache keys from earlier runs are unchanged.
        url = urllib.parse.quote(url, safe="".join(chr(c) for c in range(0x21, 0x7F)))
        key = hashlib.sha1(url.encode()).hexdigest()[:20]
        path = os.path.join(self.cache, key)
        if os.path.exists(path):
            self.n_cache += 1
            with open(path, "rb") as fh:
                return fh.read().decode("utf-8", "replace")
        wait = self.delay - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        last_exc = None
        for attempt in range(3):
            try:
                with self.opener.open(url, timeout=60) as r:
                    data = r.read()
                self._last = time.time()
                self.n_net += 1
                with open(path, "wb") as fh:
                    fh.write(data)
                return data.decode("utf-8", "replace")
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                time.sleep(self.delay * (2 ** attempt))
        raise RuntimeError(f"failed after retries: {url} ({last_exc})")


# ====================================================== structure discovery
def discover_entry_labels(fetcher, base):
    """Find the full-database listing and extract entry labels + a URL
    template, from the live HTML (no hardcoded patterns)."""
    html = fetcher.get(base)
    hrefs = HREF_RE.findall(html)
    candidates = [h for h in hrefs if re.search(r"(show|full|database|db|list)", h, re.I)]
    candidates += ["index.php?show_db=1", "index.html?show_db=1"]  # fallbacks tried last
    for cand in candidates:
        url = _match_scheme(urllib.parse.urljoin(base, cand), base)
        try:
            page = fetcher.get(url)
        except Exception:  # noqa: BLE001
            continue
        pairs = []
        for h in HREF_RE.findall(page):
            m = LABEL_RE.search(h)
            if m:
                pairs.append((m.group(1), h))
        if len(pairs) >= 100:
            seen, labels = set(), []
            for lab, h in pairs:
                if lab not in seen:
                    seen.add(lab)
                    labels.append(lab)
            template = _match_scheme(urllib.parse.urljoin(url, LABEL_RE.sub(
                lambda m: m.group(0).replace(m.group(1), "{label}"), pairs[0][1])), base)
            log(f"index found: {url} -> {len(labels)} labels; entry template: {template}")
            return labels, template
    raise SystemExit(
        "could not discover the full-database listing automatically.\n"
        "Open MAGNDATA in a browser, copy the URL of 'View Full Database', and\n"
        "re-run with --index-url <that url>. If entries also fail, pass\n"
        "--entry-template 'https://...index={label}...' copied from a browser link.")


def find_mcif_url(entry_html, entry_url):
    for h in HREF_RE.findall(entry_html):
        if ".mcif" in h.lower() or "mcif" in h.lower().split("?")[0]:
            return urllib.parse.urljoin(entry_url, h)
    return None


PAGE_ORDERING_PATTERNS = [
    (re.compile(r"\bferrimagnet", re.I), "FiM"),
    (re.compile(r"\bferromagnet", re.I), "FM"),
    (re.compile(r"\bantiferromagnet", re.I), "AFM"),
]


def page_ordering(entry_html):
    """Harvest an explicit FM/FiM/AFM word from the entry page, if any.
    Order matters: 'ferrimagnet' and 'antiferromagnet' both contain
    'ferromagnet' as a substring — check the specific words first and
    strip negations crudely."""
    text = re.sub(r"<[^>]+>", " ", entry_html)
    if PAGE_ORDERING_PATTERNS[0][0].search(text):
        return "FiM"
    # remove 'antiferromagnet*' words entirely, then look for ferromagnet
    stripped = re.sub(r"\bantiferromagnet\w*", " ", text, flags=re.I)
    if re.search(r"\bferromagnet", stripped, re.I):
        return "FM"
    if PAGE_ORDERING_PATTERNS[2][0].search(text):
        return "AFM"
    return ""


# ============================================================== mcif parsing
def _cif_tokens(line):
    out, buf, q = [], "", None
    for ch in line:
        if q:
            if ch == q:
                q = None
            else:
                buf += ch
        elif ch in "'\"":
            q = ch
        elif ch.isspace():
            if buf:
                out.append(buf)
                buf = ""
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


def _num(s):
    try:
        return float(re.sub(r"\(.*?\)", "", s))
    except Exception:  # noqa: BLE001
        return None


def parse_mcif(text):
    """Minimal targeted magCIF reader: cell, formula tags, transition T,
    moment loop, magnetic symops + centerings. Returns dict or raises."""
    d = {"cell": {}, "moments": [], "ops": [], "cents": [], "formula": "",
         "entry_name": "", "ttrans": None, "msg": ""}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        low = s.lower()
        if s.startswith("#") and "database entry" in low:
            m = re.search(r"[Dd]atabase entry:\s*\S+\s+(.+)$", s)
            if m:
                d["entry_name"] = m.group(1).strip()
        if low.startswith("_cell_length_") or low.startswith("_cell_angle_"):
            k = s.split()[0].lower()
            v = _num(s.split()[1]) if len(s.split()) > 1 else None
            d["cell"][k.split("_")[-1]] = v
        elif low.startswith("_chemical_formula_sum"):
            rest = s.split(None, 1)[1] if len(s.split(None, 1)) > 1 else ""
            d["formula"] = rest.strip().strip("'\"")
        elif low.startswith("_transition_temperature"):
            parts = s.split()
            if len(parts) > 1:
                d["ttrans"] = _num(parts[1])
        elif (low.startswith("_space_group_magn.name_bns")
              or low.startswith("_space_group.magn_name_bns")):
            parts = s.split(None, 1)
            if len(parts) > 1:
                d["msg"] = parts[1].strip().strip("'\"")
        elif s == "loop_":
            hdr = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                hdr.append(lines[j].strip().split()[0].lower())
                j += 1
            body = []
            while j < len(lines):
                t = lines[j].strip()
                if not t or t.startswith(("_", "loop_", "#", "data_")):
                    break
                body.append(_cif_tokens(t))
                j += 1
            hj = "|".join(hdr)
            if "_atom_site_moment" in hj and "crystalaxis" in hj:
                def col(frag):
                    for n, h in enumerate(hdr):
                        if frag in h:
                            return n
                    return None
                cl, cx = col(".label") if col(".label") is not None else col("_label"), col("crystalaxis_x")
                cy, cz = col("crystalaxis_y"), col("crystalaxis_z")
                for row in body:
                    if max(cx, cy, cz) < len(row):
                        m = [_num(row[cx]), _num(row[cy]), _num(row[cz])]
                        if None not in m:
                            d["moments"].append({
                                "label": row[cl] if cl is not None and cl < len(row) else "",
                                "m": m})
            elif "symop_magn_operation" in hj or ("symop" in hj and "magn" in hj and "centering" not in hj):
                for row in body:
                    d["ops"].append(row[-1] if len(row) > 1 else row[0])
            elif "symop_magn_centering" in hj:
                for row in body:
                    d["cents"].append(row[-1] if len(row) > 1 else row[0])
            i = j - 1
        i += 1
    if not d["ops"]:
        d["ops"] = ["x,y,z,+1"]
    if not d["cents"]:
        d["cents"] = ["x,y,z,+1"]
    return d


def parse_xyz_op(s):
    """'-y,x-y,z+1/2,+1' -> (R 3x3, theta). Translations irrelevant for
    axial vectors; we only need R and time reversal."""
    parts = [p.strip() for p in s.split(",")]
    theta = 1
    if len(parts) == 4:
        theta = -1 if parts[3].startswith("-") else 1
        parts = parts[:3]
    R = [[0] * 3 for _ in range(3)]
    for r, expr in enumerate(parts):
        expr = expr.replace(" ", "")
        for m in re.finditer(r"([+-]?\d*)([xyz])", expr):
            coef, var = m.group(1), m.group(2)
            c = 1 if coef in ("", "+") else (-1 if coef == "-" else int(coef))
            R[r]["xyz".index(var)] += c
    return R, theta


def _matvec(R, v):
    return [sum(R[i][j] * v[j] for j in range(3)) for i in range(3)]


def _det(R):
    return (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
            - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
            + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))


def metric(cell):
    """UNIT-AXIS metric (cosine matrix). magCIF `_atom_site_moment.crystalaxis_*`
    components are uB projections onto the *unit vectors* along the cell axes,
    so |m|^2 = m^T G m with G_ij = cos(angle between axes i and j) — the cell
    lengths must NOT enter. Applying a symop's fractional-coordinate rotation R
    directly to these components is safe because crystallographic ops only mix
    symmetry-equivalent (equal-length) axes."""
    al, be, ga = (math.radians(cell.get(k, 90.0) or 90.0) for k in ("alpha", "beta", "gamma"))
    return [[1.0, math.cos(ga), math.cos(be)],
            [math.cos(ga), 1.0, math.cos(al)],
            [math.cos(be), math.cos(al), 1.0]]


def gdot(G, u, v):
    return sum(u[i] * G[i][j] * v[j] for i in range(3) for j in range(3))


def classify_mcif(d, net_gate=0.05, fm_cos=0.7):
    """Propagate asymmetric-unit moments through magnetic symops (axial rule)
    and classify FM/FiM/AFM from the cell net moment per moment-bearing atom."""
    if not d["moments"]:
        return "", None
    G = metric(d["cell"])
    orbit = []
    for op_s in d["ops"]:
        R, th = parse_xyz_op(op_s)
        f = th * _det(R)
        for cen_s in d["cents"]:
            Rc, thc = parse_xyz_op(cen_s)
            fc = thc * _det(Rc)
            for site in d["moments"]:
                m1 = _matvec(R, site["m"])
                m2 = _matvec(Rc, m1)
                orbit.append([f * fc * x for x in m2])
    # NOTE: orbit may overcount if ops map a site onto itself; for a NET
    # DIRECTION + per-atom magnitude this cancels (both sums scale equally)
    net = [sum(m[i] for m in orbit) for i in range(3)]
    mags = [math.sqrt(max(gdot(G, m, m), 0.0)) for m in orbit]
    bearing = [(m, mg) for m, mg in zip(orbit, mags) if mg > 1e-3]
    if not bearing:
        return "", None
    net_norm = math.sqrt(max(gdot(G, net, net), 0.0))
    per_atom = net_norm / len(bearing)
    if per_atom < net_gate:
        return "AFM", per_atom
    cosines = [gdot(G, m, net) / (mg * net_norm) for m, mg in bearing]
    return ("FM" if min(cosines) >= fm_cos else "FiM"), per_atom


_FTOK = re.compile(r"([A-Z][a-z]?)([0-9.]*)")
_FPAREN = re.compile(r"\(([^()]*)\)([0-9.]*)")


def _expand_formula_parens(s):
    while "(" in s:
        m = _FPAREN.search(s)
        if not m:
            return s
        inner, mult = m.group(1), float(m.group(2) or 1)
        out, pos = [], 0
        for t in _FTOK.finditer(inner):
            if t.start() != pos:
                return s
            pos = t.end()
            n = float(t.group(2) or 1) * mult
            out.append(f"{t.group(1)}{n:g}" if n != 1 else t.group(1))
        if pos != len(inner):
            return s
        s = s[:m.start()] + "".join(out) + s[m.end():]
    return s


def name_from_mcif_path(path_or_url, label):
    """'…/tmp/0.43_ScMnO3.mcif' -> 'ScMnO3'. The {label}_{name}.mcif filename
    convention is the one universal formula source (verified 21 Jul: present
    even when _chemical_formula_sum and the Database-entry comment name are
    absent). Works on URLs and local dump filenames."""
    if not path_or_url:
        return ""
    base = urllib.parse.unquote(path_or_url).replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"\.m?cif\s*$", "", base, flags=re.I)
    if label and base.startswith(label + "_"):
        return base[len(label) + 1:]
    return base.split("_", 1)[1] if "_" in base else ""


def clean_formula(raw):
    """MAGNDATA formula strings arrive with typographic damage (verified on
    the 21 Jul full pull): digits split by spaces ('Al1 2'), broken decimals
    ('O2 .5'), smart quotes, invisible Unicode (U+2062), spaced polyanion
    groups ('(C O3 )2'), Greek phase tails ('-a l p h a'). Order matters:
    strip format chars/quotes -> kill ALL whitespace -> strip '-alpha'-style
    tails -> expand parentheses -> validate element tokens tile the string.
    Variable-composition notations ('Fe2-xSe2') fail validation and return ''
    (composition-indefinite; dropped downstream with the funnel visible).
    Fractional counts (e.g. Fe2.71GeTe2) are kept — the pipeline integerizes."""
    s = "".join(ch for ch in raw if unicodedata.category(ch) != "Cf")
    s = re.sub(r"[‘’“”'\"´`]", "", s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"-(alpha|beta|gamma|delta|epsilon|prime|[ivx]+)$", "", s, flags=re.I)
    s = _expand_formula_parens(s)
    pos = 0
    for m in _FTOK.finditer(s):
        if m.start() != pos:
            return ""
        pos = m.end()
    if pos != len(s) or pos == 0:
        return ""
    # normalize integer-valued counts ('Pd1' -> 'Pd', 'O6.0' -> 'O6')
    out = []
    for m in _FTOK.finditer(s):
        n = m.group(2)
        if n:
            v = float(n)
            n = ("" if v == 1 else str(int(v))) if v == int(v) else n
        out.append(m.group(1) + n)
    return "".join(out)


# ==================================================================== runs
def run(args):
    opener = make_opener(args.contact, getattr(args, "insecure", False))
    if getattr(args, "insecure", False):
        log("WARNING: TLS certificate verification DISABLED (--insecure) — "
            "acceptable only for this public read-only pull on a server with "
            "known certificate problems.")
    rows, funnel = [], {"entries": 0, "no_mcif": 0, "mcif_fail": 0,
                        "no_moments": 0, "page_vs_mcif_disagree": 0}

    from collections import Counter
    formula_src = Counter()
    if args.from_dump:
        files = sorted(f for f in os.listdir(args.from_dump)
                       if f.lower().endswith((".mcif", ".cif")))
        log(f"dump mode: {len(files)} mcif files from {args.from_dump}")
        source = [(os.path.splitext(f)[0].split("_")[0], None,
                   os.path.join(args.from_dump, f)) for f in files]
    else:
        base = resolve_base(opener, args.base)
        ok, note = robots_allows(opener, base, "/magndata/", args.ignore_robots)
        log(note)
        if not ok:
            sys.exit(2)
        fetcher = Fetcher(opener, args.cache, args.delay)
        if args.index_url or args.entry_template:
            labels = []
            if args.index_url:
                page = fetcher.get(args.index_url)
                labels = sorted({m.group(1) for h in HREF_RE.findall(page)
                                 for m in [LABEL_RE.search(h)] if m})
                log(f"index override: {len(labels)} labels")
            template = args.entry_template
            if not template:
                labels2, template = discover_entry_labels(fetcher, base)
                labels = labels or labels2
        else:
            labels, template = discover_entry_labels(fetcher, base)
        if args.limit:
            labels = labels[:args.limit]
        source = [(lab, template.replace("{label}", lab), None) for lab in labels]

    for k, (label, entry_url, local_path) in enumerate(source, 1):
        funnel["entries"] += 1
        try:
            if local_path:
                with open(local_path, encoding="utf-8", errors="replace") as fh:
                    mcif_text = fh.read()
                p_ord, url_out, mcif_path = "", local_path, local_path
            else:
                html = fetcher.get(entry_url)
                p_ord = page_ordering(html)
                mcif_url = _match_scheme(find_mcif_url(html, entry_url), entry_url)
                if not mcif_url:
                    funnel["no_mcif"] += 1
                    continue
                mcif_text = fetcher.get(mcif_url)
                url_out, mcif_path = entry_url, mcif_url
            d = parse_mcif(mcif_text)
        except Exception as exc:  # noqa: BLE001
            funnel["mcif_fail"] += 1
            log(f"  {label}: FAILED ({exc})")
            continue
        m_ord, per_atom = classify_mcif(d)
        if not m_ord and not p_ord:
            funnel["no_moments"] += 1
        # mcif computation is PRIMARY (smoke test 21 Jul: page text can contain
        # commentary phrases like "ferromagnetic layers coupled antiferro-
        # magnetically" — Ca3LiOsO6 was mislabeled FM by the page word while
        # the symmetry-propagated net moment correctly gave AFM). The page
        # word is advisory; disagreements are counted.
        final = m_ord or p_ord
        if p_ord and m_ord and p_ord != m_ord:
            funnel["page_vs_mcif_disagree"] += 1
        # _chemical_formula_sum is ABSENT in ~46% of mcifs, and for those the
        # Database-entry comment carries no name either (verified on 0.43,
        # 21 Jul). Fallback chain: formula_sum -> comment name -> the mcif
        # FILENAME ({label}_{name}.mcif — universal). Source is counted.
        f_sum = clean_formula(d["formula"])
        f_cmt = clean_formula(d["entry_name"]) if not f_sum else ""
        f_url = (clean_formula(name_from_mcif_path(mcif_path, label))
                 if not (f_sum or f_cmt) else "")
        formula = f_sum or f_cmt or f_url or d["formula"] or d["entry_name"]
        formula_src["sum" if f_sum else "comment" if f_cmt else
                    "filename" if f_url else "UNRESOLVED"] += 1
        rows.append({
            "label": label,
            "formula": formula,
            "ordering": final,
            "ordering_page": p_ord,
            "ordering_mcif": m_ord,
            "net_uB_per_magatom": f"{per_atom:.4f}" if per_atom is not None else "",
            "transition_temperature_K": d["ttrans"] if d["ttrans"] is not None else "",
            "incommensurate": 1 if label.split(".")[0] != "0" else 0,
            "msg": d["msg"],
            "url": url_out,
        })
        if k % 50 == 0:
            log(f"  {k}/{len(source)} done")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else
                           ["label", "formula", "ordering"])
        w.writeheader()
        w.writerows(rows)
    oc = Counter(r["ordering"] for r in rows)
    log(f"wrote {len(rows)} rows -> {args.out}")
    log(f"funnel: {funnel}")
    log(f"formula source: {dict(formula_src)}")
    log(f"ordering counts: {dict(oc)}")
    if not args.from_dump:
        log(f"network requests: {fetcher.n_net} | served from cache: {fetcher.n_cache}")
    if funnel["mcif_fail"] + funnel["no_mcif"] > 0.2 * max(funnel["entries"], 1):
        log("WARNING: >20% of entries failed — check this log "
            "before trusting the CSV.")


# ================================================================= selftest
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and cond

    print("Self-test 1: xyz operation parser")
    R, th = parse_xyz_op("-y,x-y,z+1/2,+1")
    check("R rows", R == [[0, -1, 0], [1, -1, 0], [0, 0, 1]] and th == 1)
    R2, th2 = parse_xyz_op("x+1/2,y,z,-1")
    check("anti-translation theta=-1", R2 == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] and th2 == -1)
    check("det", _det([[0, -1, 0], [1, -1, 0], [0, 0, 1]]) == 1)

    print("Self-test 2: unit-axis metric norms (crystalaxis moment convention)")
    G = metric({"a": 4.0, "b": 4.0, "c": 5.0, "alpha": 90.0, "beta": 90.0, "gamma": 120.0})
    check("hexagonal unit axes at 120deg: |(1,1,0)| = 1",
          abs(math.sqrt(gdot(G, [1, 1, 0], [1, 1, 0])) - 1.0) < 1e-9)
    check("orthogonal: |(0,0,2.2)| = 2.2",
          abs(math.sqrt(gdot(metric({"alpha": 90.0, "beta": 90.0, "gamma": 90.0}),
                             [0, 0, 2.2], [0, 0, 2.2])) - 2.2) < 1e-9)

    print("Self-test 3: classification on synthetic mcifs")
    FM = """_cell_length_a 3.0\n_cell_length_b 3.0\n_cell_length_c 3.0\n_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n_chemical_formula_sum 'Fe O'\n_transition_temperature 900\nloop_\n_space_group_symop_magn_operation.id\n_space_group_symop_magn_operation.xyz\n1 x,y,z,+1\nloop_\n_atom_site_moment.label\n_atom_site_moment.crystalaxis_x\n_atom_site_moment.crystalaxis_y\n_atom_site_moment.crystalaxis_z\nFe1 0.0 0.0 2.2\n"""
    d = parse_mcif(FM)
    o, pa = classify_mcif(d)
    check(f"FM case -> FM @2.2 (got {o} @{pa})", o == "FM" and abs(pa - 2.2) < 1e-6)
    check("formula + Ttrans", clean_formula(d["formula"]) == "FeO" and d["ttrans"] == 900)

    AFM = FM.replace("1 x,y,z,+1", "1 x,y,z,+1\n2 x+1/2,y,z,-1")
    o2, pa2 = classify_mcif(parse_mcif(AFM))
    check(f"anti-translation -> AFM @0 (got {o2} @{pa2})", o2 == "AFM" and pa2 < 1e-9)

    FIM = FM.replace("Fe1 0.0 0.0 2.2", "Fe1 0.0 0.0 3.0\nFe2 0.0 0.0 -1.0")
    o3, pa3 = classify_mcif(parse_mcif(FIM))
    check(f"antialigned sublattices -> FiM @1.0 (got {o3} @{pa3})", o3 == "FiM" and abs(pa3 - 1.0) < 1e-6)

    print("Self-test 3b: formula cleaning on real 21-Jul damage patterns")
    for raw, want in [("U3 Ru4 Al1 2", "U3Ru4Al12"),
                      ("La0 .5Sr0 .5Fe O2 .5F0 .5", "La0.5Sr0.5FeO2.5F0.5"),
                      ("Na3 Co (C O3 )2Cl", "Na3CoC2O6Cl"),
                      ("Mn2 O3 -a l p h a", "Mn2O3"),
                      ("“Dy2 Pd1 Ge6", "Dy2PdGe6"),
                      ("Fe2.71 Ge1 Te2", "Fe2.71GeTe2"),
                      ("La2⁢O3⁢Mn2⁢Se2", "La2O3Mn2Se2"),
                      ("Ca3 Co2 -x Mn x O6", ""),
                      ("Ky Fe2 -x Se2", "")]:
        got = clean_formula(raw)
        check(f"{raw!r} -> {want!r} (got {got!r})", got == want)

    print("Self-test 3c: entry-name fallback when _chemical_formula_sum absent")
    NOSUM = ("#Created by the Bilbao Crystallographic Server\n"
             "# Database entry: 9.99 Fe3O4\n"
             "_cell_length_a 8.0\n_cell_length_b 8.0\n_cell_length_c 8.0\n"
             "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
             "loop_\n_space_group_symop_magn_operation.id\n"
             "_space_group_symop_magn_operation.xyz\n1 x,y,z,+1\n"
             "loop_\n_atom_site_moment.label\n_atom_site_moment.crystalaxis_x\n"
             "_atom_site_moment.crystalaxis_y\n_atom_site_moment.crystalaxis_z\n"
             "Fe1 0.0 0.0 4.0\nFe2 0.0 0.0 -1.0\n")
    dns = parse_mcif(NOSUM)
    check("entry_name captured", dns["entry_name"] == "Fe3O4")
    check("fallback formula", (clean_formula(dns["formula"]) or clean_formula(dns["entry_name"])) == "Fe3O4")

    print("Self-test 3d: formula from mcif filename")
    for src, lab, want in [
            ("https://x/magndata/tmp/0.43_ScMnO3.mcif", "0.43", "ScMnO3"),
            ("https://x/magndata/tmp/0.70_Na3Co(CO3)2Cl.mcif", "0.70", "Na3CoC2O6Cl"),
            ("https://x/tmp/0.1091_La2%E2%81%A2O3%E2%81%A2Mn2%E2%81%A2Se2.mcif",
             "0.1091", "La2O3Mn2Se2"),
            ("/dump/1.23_TbMn2O5.mcif", "1.23", "TbMn2O5")]:
        got = clean_formula(name_from_mcif_path(src, lab))
        check(f"{src.rsplit('/',1)[-1]} -> {want} (got {got})", got == want)

    print("Self-test 4: page-ordering harvest disambiguation")
    check("ferrimagnet wins", page_ordering("<b>ferrimagnetic</b> structure") == "FiM")
    check("antiferromagnet not read as FM", page_ordering("a collinear antiferromagnet") == "AFM")
    check("plain ferromagnet", page_ordering("simple ferromagnet below Tc") == "FM")

    print("Self-test 4b: http scheme matching")
    check("https link on http base rewritten",
          _match_scheme("https://www.cryst.ehu.eus/magndata/mcif/0.1.mcif",
                        "http://www.cryst.ehu.eus/magndata/")
          == "http://www.cryst.ehu.eus/magndata/mcif/0.1.mcif")
    check("other-host https untouched",
          _match_scheme("https://other.org/x", "http://www.cryst.ehu.eus/magndata/")
          == "https://other.org/x")
    check("https base leaves links alone",
          _match_scheme("https://www.cryst.ehu.eus/a", "https://www.cryst.ehu.eus/")
          == "https://www.cryst.ehu.eus/a")

    print("Self-test 4c: URL quoting — non-ASCII only, ASCII literal")
    import urllib.parse as _up
    _safe = "".join(chr(c) for c in range(0x21, 0x7F))
    check("parens/brackets stay literal",
          _up.quote("https://x/tmp/0.70_Na3Co(CO3)2Cl.mcif", safe=_safe)
          == "https://x/tmp/0.70_Na3Co(CO3)2Cl.mcif")
    check("existing %xx not double-encoded",
          _up.quote("https://x/a%28b.mcif", safe=_safe) == "https://x/a%28b.mcif")
    check("U+2062 gets percent-encoded",
          _up.quote("https://x/0.1091_La2⁢O3.mcif", safe=_safe)
          == "https://x/0.1091_La2%E2%81%A2O3.mcif")

    print("Self-test 5: label + mcif-link discovery on synthetic HTML")
    html = "".join(f'<a href="index.php?index=0.{i}">0.{i}</a>' for i in range(1, 120))
    pairs = [(m.group(1), h) for h in HREF_RE.findall(html) for m in [LABEL_RE.search(h)] if m]
    check("119 labels", len(pairs) == 119 and pairs[0][0] == "0.1")
    check("mcif link", find_mcif_url('<a href="mcif/0.1.mcif">get</a>', BASE) == BASE + "mcif/0.1.mcif")

    print("Self-test 6: dump-mode end-to-end")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, "0.99.mcif"), "w") as fh:
            fh.write(FIM)
        ns = argparse.Namespace(from_dump=td, out=os.path.join(td, "o.csv"),
                                cache=td, delay=0, limit=0, contact="t@t",
                                ignore_robots=False, index_url="", entry_template="",
                                base="", insecure=False)
        run(ns)
        row = list(csv.DictReader(open(os.path.join(td, "o.csv"))))[0]
        check("row ordering FiM", row["ordering"] == "FiM" and row["label"] == "0.99")
        check("row formula/T", row["formula"] == "FeO" and row["transition_temperature_K"] == "900.0")

    print("\nSELFTEST:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/magndata.csv")
    ap.add_argument("--cache", default="data/raw/magndata_cache")
    ap.add_argument("--delay", type=float, default=1.5,
                    help="seconds between requests (politeness; keep >= 1.0)")
    ap.add_argument("--limit", type=int, default=0, help="fetch only first N entries (smoke test)")
    ap.add_argument("--contact", default="", help="your email for the User-Agent (please set)")
    ap.add_argument("--base", default="", help="override: base URL of MAGNDATA (skips host probing)")
    ap.add_argument("--insecure", action="store_true",
                    help="skip TLS certificate verification (the Bilbao server has "
                         "presented mismatched certificates; use only for this pull)")
    ap.add_argument("--index-url", default="", help="override: URL of the full-database listing")
    ap.add_argument("--entry-template", default="",
                    help="override: entry URL with {label} placeholder")
    ap.add_argument("--from-dump", default="", help="parse a local directory of .mcif files instead of crawling")
    ap.add_argument("--ignore-robots", action="store_true",
                    help="override a robots.txt disallow — ONLY with maintainer permission")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(selftest())
    if not args.from_dump and not args.contact:
        log("NOTE: --contact not set; please identify yourself to the server operators.")
    if args.delay < 1.0 and not args.from_dump:
        log("delay raised to 1.0 s (politeness floor)")
        args.delay = 1.0
    run(args)


if __name__ == "__main__":
    main()
