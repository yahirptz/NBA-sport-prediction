"""Private, local recordkeeping. Money is stored as integer cents."""
from contextlib import closing, contextmanager
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from hashlib import sha256
import csv
from io import StringIO
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.phase1.storage import timestamp, utc_now


PLATFORMS = {
    "fanduel": ("FanDuel", "sportsbook"), "draftkings": ("DraftKings", "sportsbook"),
    "bet365": ("bet365", "sportsbook"), "chalkboard": ("Chalkboard", "pickem"),
    "underdog": ("Underdog", "pickem"), "prizepicks": ("PrizePicks", "pickem"),
    "betmgm": ("BetMGM", "sportsbook"), "caesars": ("Caesars", "sportsbook"),
    "fanatics": ("Fanatics", "sportsbook"), "other": ("Other", "sportsbook"),
}
KINDS = {"single", "parlay", "pickem"}
PAYMENT_STATES = {"won", "lost", "push", "void", "cashed_out", "manually_settled", "corrected"}
OUTCOMES = {"open", "pending_verification", "won", "lost", "push", "void", "partially_settled"}
TRANSACTIONS = {"deposit", "withdrawal", "transfer", "cash_bonus", "promo_credit", "promo_debit"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS configuration (
    key INTEGER PRIMARY KEY CHECK(key=1), zone TEXT NOT NULL, unit_cents INTEGER NOT NULL CHECK(unit_cents>0),
    spending_limit_cents INTEGER CHECK(spending_limit_cents>0)
);
INSERT OR IGNORE INTO configuration VALUES(1, 'America/Chicago', 500, NULL);
CREATE TABLE IF NOT EXISTS unit_history (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, unit_cents INTEGER NOT NULL CHECK(unit_cents>0)
);
CREATE TABLE IF NOT EXISTS platforms (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN('sportsbook','pickem'))
);
CREATE TABLE IF NOT EXISTS accounts (
    platform TEXT PRIMARY KEY REFERENCES platforms(id), starting_cents INTEGER NOT NULL CHECK(starting_cents>=0),
    opened_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cash_events (
    id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
    platform TEXT NOT NULL REFERENCES accounts(platform), to_platform TEXT REFERENCES accounts(platform),
    amount_cents INTEGER NOT NULL CHECK(amount_cents>0), at TEXT NOT NULL, note TEXT NOT NULL, reference TEXT
);
CREATE TABLE IF NOT EXISTS wagers (
    id TEXT PRIMARY KEY, platform TEXT NOT NULL REFERENCES accounts(platform), sport TEXT NOT NULL,
    kind TEXT NOT NULL, stake_cents INTEGER NOT NULL CHECK(stake_cents>0),
    unit_cents INTEGER NOT NULL CHECK(unit_cents>0), placed_at TEXT NOT NULL, event_date TEXT,
    odds TEXT, multiplier TEXT, payout_terms TEXT, note TEXT NOT NULL, research_link TEXT,
    record_revision INTEGER NOT NULL DEFAULT 1, fingerprint TEXT NOT NULL,
    import_hash TEXT UNIQUE, external_id TEXT UNIQUE
);
CREATE UNIQUE INDEX IF NOT EXISTS distinct_wager ON wagers(fingerprint);
CREATE TABLE IF NOT EXISTS wager_legs (
    wager_id TEXT NOT NULL REFERENCES wagers(id) ON DELETE CASCADE, sequence INTEGER NOT NULL,
    selection TEXT NOT NULL, PRIMARY KEY(wager_id,sequence)
);
CREATE TABLE IF NOT EXISTS wager_edits (
    wager_id TEXT NOT NULL REFERENCES wagers(id) ON DELETE CASCADE, revision INTEGER NOT NULL,
    changed_at TEXT NOT NULL, original TEXT NOT NULL, PRIMARY KEY(wager_id,revision)
);
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY, wager_id TEXT NOT NULL REFERENCES wagers(id) ON DELETE CASCADE,
    record_revision INTEGER NOT NULL, revision TEXT NOT NULL, status TEXT NOT NULL,
    evaluated_at TEXT NOT NULL, legs TEXT NOT NULL, UNIQUE(wager_id,record_revision,revision)
);
CREATE TABLE IF NOT EXISTS payments (
    id INTEGER PRIMARY KEY, wager_id TEXT NOT NULL REFERENCES wagers(id) ON DELETE CASCADE,
    revision TEXT NOT NULL, amount_cents INTEGER CHECK(amount_cents>=0), status TEXT NOT NULL,
    settled_at TEXT NOT NULL, recorded_at TEXT NOT NULL, source TEXT NOT NULL,
    automatic INTEGER NOT NULL, UNIQUE(wager_id,revision)
);
"""
DB_VERSION = 1
WELCOME = {"zone": "America/Chicago", "unit_cents": 500, "spending_limit_cents": None}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decoded(value):
    return json.loads(value) if value is not None else None


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def decimal_value(value):
    if isinstance(value, bool):
        raise ValueError("Enter a finite decimal number.")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("Enter a finite decimal number.") from None
    if not parsed.is_finite() or abs(parsed) > 1_000_000_000:
        raise ValueError("Enter a finite decimal number within the supported range.")
    return parsed


def cents(value):
    parsed = decimal_value(value)
    if parsed < 0:
        raise ValueError("Amounts cannot be negative.")
    return int((100 * parsed).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def dollars(value):
    return Decimal(value).scaleb(-2)


def _clean(value, limit):
    return str(value or "").strip()[:limit]


def _leg(raw, sport):
    from src.phase53.markets import MARKET_DEFINITIONS, PERIODS, OPERATORS

    row = {key: raw[key] for key in (
        "player_id", "player_name", "team_id", "team", "opponent_team_id", "game_id", "tipoff_at", "label",
        "manual", "scoring_profile", "event_date", "tie_rule",
    ) if raw.get(key) is not None}
    market, period = raw.get("market"), raw.get("period", "full_game")
    operator = raw.get("operator", ">=")
    if market not in MARKET_DEFINITIONS or period not in PERIODS or operator not in OPERATORS:
        raise ValueError("Choose a recognized market, period, and direction.")
    threshold = decimal_value(raw.get("threshold"))
    if threshold < 0 and market not in {"spread", "winning_margin", "fantasy_score", "custom"}:
        raise ValueError("This market cannot use a negative line.")
    if any(raw.get(key) is not None and (type(raw[key]) is not int or raw[key] <= 0)
           for key in ("player_id", "team_id", "opponent_team_id")):
        raise ValueError("Choose a valid player or team.")
    if row.get("tipoff_at"):
        row["tipoff_at"] = _stamp(row["tipoff_at"])
    if row.get("event_date"):
        from datetime import date
        row["event_date"] = date.fromisoformat(str(row["event_date"])).isoformat()
    if market == "moneyline" and (operator != ">" or threshold != 0):
        raise ValueError("A moneyline selection requires a team to win.")
    if row.get("tie_rule") not in {None, "push", "loss"}:
        raise ValueError("Choose a supported tie rule from the original ticket.")
    if not row.get("label") and not (row.get("team") or row.get("player_name") or row.get("game_id")):
        raise ValueError("Describe the selection or confirm its game.")
    return row | {"sport": sport, "market": market, "period": period, "operator": operator,
                  "threshold": format(threshold.normalize() if threshold else Decimal(0), "f")}


class BetStore:
    def __init__(self, root, *, now=utc_now, environment="production"):
        if environment not in {"production", "simulation"}:
            raise ValueError("Choose a recognized tracker environment.")
        folder = Path(root) / "phase53"
        self.path = (folder if environment == "production" else folder / environment) / "tracker.sqlite3"
        self.now = now

    @contextmanager
    def _db(self, *, write=False):
        if write:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
            source = str(self.path)
        elif not self.path.is_file():
            yield None
            return
        else:
            source = self.path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(source, timeout=8, uri=not write)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > DB_VERSION:
                raise ValueError("This tracker requires a newer database version.")
            if version == 0:
                if not write:
                    yield None
                    return
                db.executescript(f"BEGIN IMMEDIATE; {SCHEMA} PRAGMA user_version={DB_VERSION}; COMMIT;")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                if write:
                    db.executemany("INSERT OR IGNORE INTO platforms VALUES(?,?,?)",
                                   [(key, *value) for key, value in PLATFORMS.items()])
                yield db

    def configure(self, *, unit=None, zone=None, spending_limit=None, clear_limit=False):
        with self._db(write=True) as db:
            previous = self._settings(db)
            unit_cents = previous["unit_cents"] if unit is None else cents(unit)
            if unit_cents < 1:
                raise ValueError("The unit size must be positive.")
            zone = zone or previous["zone"]
            try:
                ZoneInfo(zone)
            except (ZoneInfoNotFoundError, ValueError):
                raise ValueError("Enter a valid IANA time zone such as America/Chicago.") from None
            limit = None if clear_limit else (previous["spending_limit_cents"] if spending_limit is None
                                             else cents(spending_limit) or None)
            db.execute("UPDATE configuration SET zone=?,unit_cents=?,spending_limit_cents=? WHERE key=1",
                       (zone, unit_cents, limit))
            if unit_cents != previous["unit_cents"] or not db.execute("SELECT 1 FROM unit_history").fetchone():
                db.execute("INSERT INTO unit_history(at,unit_cents) VALUES(?,?)", (_stamp(self.now()), unit_cents))
            return self._settings(db)

    @staticmethod
    def _settings(db):
        return dict(db.execute("SELECT zone,unit_cents,spending_limit_cents FROM configuration").fetchone()) if db else WELCOME.copy()

    def save_platform(self, name, kind, *, platform_id=None):
        name = _clean(name, 80)
        key = platform_id or re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")
        if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", key) or kind not in {"sportsbook", "pickem"}:
            raise ValueError("Enter a platform name and its record type.")
        with self._db(write=True) as db:
            db.execute("INSERT INTO platforms VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name,kind=excluded.kind",
                       (key, name, kind))
        return key

    def open_account(self, platform, starting=0, *, opened_at=None):
        with self._db(write=True) as db:
            if not db.execute("SELECT 1 FROM platforms WHERE id=?", (platform,)).fetchone():
                raise ValueError("Choose a configured platform.")
            db.execute("INSERT OR IGNORE INTO accounts VALUES(?,?,?)",
                       (platform, cents(starting), _stamp(opened_at or self.now())))

    def cash_transaction(self, kind, platform, amount, *, to_platform=None, at=None, note="", reference=None):
        amount = cents(amount)
        if kind not in TRANSACTIONS or amount < 1 or (kind == "transfer") != bool(to_platform) or to_platform == platform:
            raise ValueError("Enter a positive amount and the applicable platform accounts.")
        when = _stamp(at or self.now())
        note, reference = _clean(note, 500), _clean(reference, 100) or None
        fingerprint = _hash([kind, platform, reference] if reference else [kind, platform, to_platform, amount, when])
        with self._db(write=True) as db:
            if any(not db.execute("SELECT 1 FROM accounts WHERE platform=?", (key,)).fetchone()
                   for key in (platform, to_platform) if key):
                raise ValueError("Open the applicable platform accounts first.")
            if row := db.execute("SELECT id,to_platform,amount_cents FROM cash_events WHERE fingerprint=?", (fingerprint,)).fetchone():
                if (row["to_platform"], row["amount_cents"]) != (to_platform, amount):
                    raise ValueError("That cash receipt is already recorded with different terms.")
                return row["id"]
            identity = uuid4().hex
            db.execute("INSERT INTO cash_events VALUES(?,?,?,?,?,?,?,?,?)",
                       (identity, fingerprint, kind, platform, to_platform, amount, when, note, reference))
            return identity

    def delete_transaction(self, identity):
        with self._db(write=True) as db:
            return bool(db.execute("DELETE FROM cash_events WHERE id=?", (identity,)).rowcount)

    @staticmethod
    def _rows(db, query, args=()):
        return [dict(row) for row in db.execute(query, args)]

    def _wagers(self, db, identity=None):
        condition = " WHERE w.id=?" if identity is not None else ""
        args = (identity,) if identity is not None else ()
        data = self._rows(db, "SELECT w.*,p.name AS platform_name FROM wagers w JOIN platforms p ON p.id=w.platform"
                          + condition + " ORDER BY w.placed_at DESC,w.id", args)
        if not data:
            return []
        for row in data:
            bound = (row["id"],)
            row["legs"] = [json.loads(item["selection"]) for item in self._rows(
                db, "SELECT selection FROM wager_legs WHERE wager_id=? ORDER BY sequence", bound)]
            grade = db.execute("SELECT revision,status,evaluated_at,legs FROM evaluations "
                               "WHERE wager_id=? AND record_revision=? ORDER BY id DESC LIMIT 1",
                               (*bound, row["record_revision"])).fetchone()
            row["evaluation"] = (dict(grade) | {"legs": json.loads(grade["legs"])}) if grade else None
            payment = db.execute("SELECT revision,amount_cents,status,settled_at,source,automatic FROM payments "
                                 "WHERE wager_id=? ORDER BY id DESC LIMIT 1", bound).fetchone()
            row["payment"] = dict(payment) if payment and payment["amount_cents"] is not None else None
            row["research_link"] = _decoded(row["research_link"])
            row["payout_terms"] = _decoded(row["payout_terms"])
            row.pop("fingerprint")
        return data

    def wagers(self):
        with self._db() as db:
            return self._wagers(db) if db else []

    def wager(self, identity):
        with self._db() as db:
            return next(iter(self._wagers(db, identity)), None) if db else None

    def import_exists(self, fingerprint):
        with self._db() as db:
            return db is not None and bool(db.execute("SELECT 1 FROM wagers WHERE import_hash=?", (fingerprint,)).fetchone())

    def save_wager(self, record, *, wager_id=None):
        with self._db(write=True) as db:
            return self._save_wager(db, record, wager_id=wager_id)

    def _save_wager(self, db, record, *, wager_id=None):
        from datetime import date

        previous = next(iter(self._wagers(db, wager_id)), None) if wager_id else None
        if wager_id and not previous:
            raise ValueError("The selected wager no longer exists.")
        platform, sport, kind = record["platform"], _clean(record["sport"], 30).upper(), record["kind"]
        if not sport or kind not in KINDS or not db.execute("SELECT 1 FROM accounts WHERE platform=?", (platform,)).fetchone():
            raise ValueError("Choose a sport, wager type, and existing platform account.")
        legs = [_leg(item, sport) for item in record.get("legs", ())]
        if not 1 <= len(legs) <= 30 or (kind == "single" and len(legs) != 1) or (kind == "parlay" and len(legs) < 2):
            raise ValueError("Confirm the number of selections for this wager type.")
        canonical = [(leg["market"], leg["period"], leg["operator"], leg["threshold"], leg.get("game_id"),
                      leg.get("player_id") or leg.get("player_name"), leg.get("team_id") or leg.get("team"),
                      leg.get("label") if not leg.get("game_id") else None) for leg in legs]
        if len(set(canonical)) != len(canonical):
            raise ValueError("The wager lists the same selection more than once.")
        unit = previous["unit_cents"] if previous else self._settings(db)["unit_cents"]
        if not previous and record.get("external_id") and record.get("recorded_unit_cents") is not None:
            unit = record["recorded_unit_cents"]
            if type(unit) is not int or not 1 <= unit <= 100_000_000_000:
                raise ValueError("The original imported unit size is outside the supported range.")
        stake = cents(record["stake"]) if record.get("stake") is not None else cents(
            decimal_value(record["stake_units"]) * dollars(unit))
        if stake < 1:
            raise ValueError("The recorded stake must be positive.")
        placed = _stamp(record.get("placed_at") or self.now())
        if timestamp(placed) > timestamp(self.now()):
            raise ValueError("The recorded placement time cannot be in the future.")
        event_date = date.fromisoformat(str(record["event_date"])).isoformat() if record.get("event_date") else None
        odds = _clean(record.get("odds"), 30) or None
        multiplier = record.get("multiplier")
        if multiplier is not None:
            multiplier = decimal_value(multiplier)
            if multiplier <= 0:
                raise ValueError("The payout multiplier must be positive.")
            multiplier = format(multiplier, "f")
        terms = record.get("payout_terms")
        if terms is not None and (not isinstance(terms, dict) or len(_json(terms)) > 6500):
            raise ValueError("Payout terms must be a bounded, explicit rule record.")
        import_hash = record.get("import_hash") or (previous or {}).get("import_hash")
        if import_hash and not re.fullmatch(r"[0-9a-f]{64}", import_hash):
            raise ValueError("Invalid import fingerprint.")
        external_id = _clean(record.get("external_id") or (previous or {}).get("external_id"), 100) or None
        fingerprint = _hash([platform, sport, kind, stake, placed, event_date, sorted(map(str, canonical)), odds, multiplier])
        identity = wager_id or uuid4().hex
        changed = bool(previous and (
            [previous[k] for k in ("platform", "sport", "kind", "stake_cents", "placed_at", "event_date", "odds", "multiplier", "payout_terms")]
            != [platform, sport, kind, stake, placed, event_date, odds, multiplier, terms] or previous["legs"] != legs))
        revision = previous["record_revision"] + int(changed) if previous else 1
        research_link = (previous or {}).get("research_link")
        if changed:
            db.execute("INSERT INTO wager_edits VALUES(?,?,?,?)", (identity, previous["record_revision"],
                       _stamp(self.now()), _json({k: v for k, v in previous.items() if k not in {"evaluation", "payment"}})))
            self._invalidate_automatic(db, identity, f"edit:{revision}", _stamp(self.now()))
            research_link = None
        columns = ("id", "platform", "sport", "kind", "stake_cents", "unit_cents", "placed_at", "event_date", "odds",
                   "multiplier", "payout_terms", "note", "research_link", "record_revision", "fingerprint", "import_hash", "external_id")
        values = (identity, platform, sport, kind, stake, unit, placed, event_date, odds, multiplier,
                  _json(terms) if terms else None, _clean(record.get("note"), 1000), _json(research_link) if research_link else None,
                  revision, fingerprint, import_hash, external_id)
        updates = ",".join(f"{column}=excluded.{column}" for column in columns[1:])
        try:
            db.execute(f"INSERT INTO wagers ({','.join(columns)}) VALUES({','.join('?' for _ in columns)}) "
                       f"ON CONFLICT(id) DO UPDATE SET {updates}", values)
        except sqlite3.IntegrityError as exc:
            raise ValueError("This wager or imported slip is already recorded.") from exc
        if not previous or changed:
            db.execute("DELETE FROM wager_legs WHERE wager_id=?", (identity,))
            db.executemany("INSERT INTO wager_legs VALUES(?,?,?)", [(identity, i, _json(leg)) for i, leg in enumerate(legs)])
        return self._wagers(db, identity)[0]

    def delete_wager(self, identity):
        with self._db(write=True) as db:
            return bool(db.execute("DELETE FROM wagers WHERE id=?", (identity,)).rowcount)

    def set_research_link(self, identity, link):
        if link is not None and not all(isinstance(link.get(key), str) and link[key] for key in ("run_id", "forecast_id")):
            raise ValueError("Choose an exact verified research link.")
        with self._db(write=True) as db:
            return bool(db.execute("UPDATE wagers SET research_link=? WHERE id=?",
                                   (_json(link) if link else None, identity)).rowcount)

    def _payment(self, db, identity, revision, *, amount, status, settled_at, source, automatic):
        current = db.execute("SELECT * FROM payments WHERE wager_id=? ORDER BY id DESC LIMIT 1", (identity,)).fetchone()
        if automatic and current and not current["automatic"]:
            return False
        candidate = (amount, status, settled_at, source, int(automatic))
        if current and candidate == tuple(current[key] for key in ("amount_cents", "status", "settled_at", "source", "automatic")):
            return False
        if not db.execute("SELECT 1 FROM wagers WHERE id=?", (identity,)).fetchone():
            raise ValueError("The selected wager no longer exists.")
        return bool(db.execute("INSERT OR IGNORE INTO payments(wager_id,revision,amount_cents,status,settled_at,"
                               "recorded_at,source,automatic) VALUES(?,?,?,?,?,?,?,?)",
                               (identity, revision, amount, status, settled_at, _stamp(self.now()), source, int(automatic))).rowcount)

    def _invalidate_automatic(self, db, identity, revision, settled_at):
        prior = db.execute("SELECT automatic,amount_cents FROM payments WHERE wager_id=? ORDER BY id DESC LIMIT 1",
                           (identity,)).fetchone()
        if prior and prior["automatic"] and prior["amount_cents"] is not None:
            self._payment(db, identity, revision, amount=None, status="corrected", settled_at=settled_at,
                          source="automatic_correction", automatic=True)

    def record_return(self, identity, amount, *, status, settled_at=None, source="manual", revision=None):
        amounts = cents(amount)
        when = _stamp(settled_at or self.now())
        if status not in PAYMENT_STATES or timestamp(when) > timestamp(self.now()):
            raise ValueError("Choose a settlement status and a date that has occurred.")
        with self._db(write=True) as db:
            wager = next(iter(self._wagers(db, identity)), None)
            if not wager or when < wager["placed_at"]:
                raise ValueError("Settlement cannot precede the recorded wager.")
            prior = db.execute("SELECT revision FROM payments WHERE wager_id=? ORDER BY id DESC LIMIT 1", (identity,)).fetchone()
            revision = revision or _hash([amounts, status, when, source, prior["revision"] if prior else None])
            return self._payment(db, identity, revision, amount=amounts, status=status, settled_at=when,
                                 source=_clean(source, 80), automatic=False)

    def record_evaluation(self, identity, revision, legs, *, status, evaluated_at=None, automatic_return=None,
                          expected_record_revision=None, expected_evaluation_revision=None):
        if status not in OUTCOMES:
            raise ValueError("Unknown evaluation status.")
        when = _stamp(evaluated_at or self.now())
        with self._db(write=True) as db:
            current = db.execute("SELECT record_revision,placed_at FROM wagers WHERE id=?", (identity,)).fetchone()
            if not current or (expected_record_revision is not None and current["record_revision"] != expected_record_revision):
                return False
            if expected_record_revision is not None:
                previous = db.execute("SELECT revision FROM evaluations WHERE wager_id=? AND record_revision=? ORDER BY id DESC LIMIT 1",
                                      (identity, current["record_revision"])).fetchone()
                if (previous["revision"] if previous else None) != expected_evaluation_revision:
                    return False
            grade = db.execute("INSERT OR IGNORE INTO evaluations(wager_id,record_revision,revision,status,evaluated_at,legs)"
                               " VALUES(?,?,?,?,?,?)", (identity, current["record_revision"], revision, status, when, _json(legs)))
            if not grade.rowcount:
                return False
            if automatic_return:
                paid_at = max(current["placed_at"], _stamp(automatic_return.get("settled_at") or when))
                payout_revision = f'auto:{current["record_revision"]}:{revision}'
                if automatic_return.get("invalidate"):
                    self._invalidate_automatic(db, identity, payout_revision, paid_at)
                else:
                    self._payment(db, identity, payout_revision, amount=cents(automatic_return["amount"]),
                                  status=automatic_return["status"], settled_at=paid_at,
                                  source=automatic_return["source"], automatic=True)
            return True

    def record_manual_leg(self, identity, index, *, status, actual=None):
        from src.phase53.settlement import DEFINITE, _overall

        if status not in DEFINITE:
            raise ValueError("Choose an observed win, loss, push, or void.")
        wager = self.wager(identity)
        if not wager or type(index) is not int or not 0 <= index < len(wager["legs"]):
            raise ValueError("Choose a recorded selection.")
        prior = wager.get("evaluation") or {}
        legs = prior.get("legs") or [{"status": "open"} for _ in wager["legs"]]
        value = format(decimal_value(actual), "f") if actual is not None and str(actual).strip() else None
        previous = legs[index]
        if previous.get("source") == "user_reported_manual_condition" and (previous["status"], previous.get("actual_value")) == (status, value):
            return False
        legs[index] = {"status": status, "actual_value": value, "source": "user_reported_manual_condition",
                       "observed_at": _stamp(self.now())}
        revision = _hash(["manual", prior.get("revision"), legs])
        return self.record_evaluation(identity, revision, legs, status=_overall(legs, wager["kind"]),
                                      expected_record_revision=wager["record_revision"],
                                      expected_evaluation_revision=prior.get("revision"))

    def snapshot(self):
        from src.phase53.analytics import balances

        with self._db() as db:
            data = {"settings": self._settings(db), "platforms": [{"id": key, "name": v[0], "kind": v[1]}
                    for key, v in PLATFORMS.items()], "accounts": [], "transactions": [], "wagers": [], "unit_history": []}
            if db:
                data.update(platforms=self._rows(db, "SELECT * FROM platforms ORDER BY name"),
                            accounts=self._rows(db, "SELECT a.*,p.name FROM accounts a JOIN platforms p ON p.id=a.platform ORDER BY p.name"),
                            transactions=self._rows(db, "SELECT id,kind,platform,to_platform,amount_cents,at,note,reference FROM cash_events ORDER BY at,id"),
                            wagers=self._wagers(db), unit_history=self._rows(db, "SELECT at,unit_cents FROM unit_history ORDER BY id"))
        return data | {"balances": balances(data)}

    def evaluation_history(self, identity):
        with self._db() as db:
            if db is None:
                return {"evaluations": [], "payments": []}
            return {"evaluations": [row | {"legs": _decoded(row["legs"])} for row in self._rows(
                db, "SELECT * FROM evaluations WHERE wager_id=? ORDER BY id", (identity,))],
                    "payments": self._rows(db, "SELECT * FROM payments WHERE wager_id=? ORDER BY id", (identity,))}

    def export_json(self):
        data = self.snapshot()
        data.pop("balances")
        return _json({"schema": DB_VERSION, **data}) + "\n"

    def export_csv(self):
        output = StringIO(newline="")
        fields = ("id", "platform", "sport", "kind", "placed_at", "event_date", "stake_cents", "unit_cents",
                  "odds", "multiplier", "legs", "evaluation", "payment", "research_link")
        writer = csv.DictWriter(output, fields)
        writer.writeheader()
        for wager in self.wagers():
            writer.writerow({key: _json(wager[key]) if isinstance(wager[key], (dict, list)) else wager[key] for key in fields})
        return output.getvalue()

    def import_wagers(self, records):
        """Append reviewed wager terms in one transaction. Imported cash never settles a ticket."""
        if not records or len(records) > 500:
            raise ValueError("Choose between 1 and 500 reviewed records.")
        with self._db(write=True) as db:
            added = duplicate = 0
            for record in records:
                identity = record.get("external_id")
                if identity and db.execute("SELECT 1 FROM wagers WHERE id=? OR external_id=?", (identity, identity)).fetchone():
                    duplicate += 1
                    continue
                self._save_wager(db, record)
                added += 1
            return {"imported": added, "duplicates": duplicate}

    def reconcile(self):
        snapshot = self.snapshot()
        balance, accounts = snapshot["balances"]["combined"], snapshot["balances"]["platforms"]
        fields = ("starting_cents", "recorded_cents", "available_cents", "pending_stake_cents", "total_returns_cents",
                  "net_profit_cents", "promotion_cents", "deposits_cents", "withdrawals_cents")
        differences = {key: balance[key] - sum(row[key] for row in accounts.values()) for key in fields}
        differences["combined_transfers"] = balance["transfers_in_cents"] - balance["transfers_out_cents"]
        return {"balanced": not any(differences.values()), "accounts": len(accounts), "wagers": len(snapshot["wagers"]),
                "cash_events": len(snapshot["transactions"]), "differences_cents": differences}

    def backup_bytes(self):
        with self._db() as db:
            if db is None:
                raise ValueError("Create a tracker account before exporting its backup.")
            # SQLite serialize preserves an atomic copy of the active read transaction.
            return db.serialize()

    def restore_bytes(self, content):
        if len(content) > 128 * 1024 * 1024 or not content.startswith(b"SQLite format 3\0"):
            raise ValueError("Choose a valid local tracker backup.")
        with closing(sqlite3.connect(":memory:")) as incoming:
            incoming.deserialize(content)
            incoming.execute("PRAGMA trusted_schema=OFF")
            names = {row[0] for row in incoming.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            expected = {"configuration", "unit_history", "platforms", "accounts", "cash_events", "wagers",
                        "wager_legs", "wager_edits", "evaluations", "payments"}
            if (names != expected or incoming.execute("PRAGMA user_version").fetchone()[0] != DB_VERSION
                    or incoming.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                    or incoming.execute("PRAGMA foreign_key_check").fetchone()):
                raise ValueError("The file is not a valid tracker backup for this version.")
            if incoming.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('trigger','view','virtual')").fetchone():
                raise ValueError("The tracker backup contains an unexpected database object.")
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=8)) as existing:
                incoming.backup(existing)
