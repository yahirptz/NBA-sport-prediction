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
    "polymarket": ("Polymarket", "prediction_market"), "kalshi": ("Kalshi", "prediction_market"),
    "other-market": ("Other prediction market", "prediction_market"),
}
KINDS = {"single", "parlay", "pickem"}
PLATFORM_KINDS = {"sportsbook", "pickem", "prediction_market"}
PAYMENT_STATES = {"won", "lost", "push", "void", "cashed_out", "manually_settled", "corrected"}
OUTCOMES = {"open", "pending_verification", "won", "lost", "push", "void", "partially_settled"}
TRANSACTIONS = {"deposit", "withdrawal", "transfer", "cash_bonus", "promo_credit", "promo_debit"}
LEGACY_SCHEMA = """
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
UNIVERSAL_SCHEMA = """
CREATE TABLE bankroll (
    key INTEGER PRIMARY KEY CHECK(key=1), starting_cents INTEGER NOT NULL CHECK(starting_cents>=0),
    opened_at TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN('legacy','manual'))
);
INSERT INTO bankroll SELECT 1, SUM(starting_cents), MIN(opened_at), 'legacy' FROM accounts HAVING COUNT(*)>0;
CREATE TABLE cash_events_new (
    id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
    platform TEXT REFERENCES platforms(id), to_platform TEXT REFERENCES platforms(id),
    amount_cents INTEGER NOT NULL CHECK(amount_cents>0), at TEXT NOT NULL, note TEXT NOT NULL, reference TEXT
);
INSERT INTO cash_events_new SELECT * FROM cash_events;
DROP TABLE cash_events;
ALTER TABLE cash_events_new RENAME TO cash_events;
CREATE TABLE wagers_new (
    id TEXT PRIMARY KEY, platform TEXT NOT NULL REFERENCES platforms(id), sport TEXT NOT NULL,
    kind TEXT NOT NULL, stake_cents INTEGER NOT NULL CHECK(stake_cents>0),
    unit_cents INTEGER NOT NULL CHECK(unit_cents>0), placed_at TEXT NOT NULL, event_date TEXT,
    odds TEXT, multiplier TEXT, payout_terms TEXT, note TEXT NOT NULL, research_link TEXT,
    record_revision INTEGER NOT NULL DEFAULT 1, fingerprint TEXT NOT NULL,
    import_hash TEXT UNIQUE, external_id TEXT UNIQUE, potential_total_cents INTEGER CHECK(potential_total_cents>=0)
);
INSERT INTO wagers_new SELECT wagers.*, NULL FROM wagers;
DROP TABLE wagers;
ALTER TABLE wagers_new RENAME TO wagers;
CREATE UNIQUE INDEX distinct_wager ON wagers(fingerprint);
"""
MULTISPORT_SCHEMA = """
CREATE TABLE platforms_new (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN('sportsbook','pickem','prediction_market'))
);
INSERT INTO platforms_new SELECT * FROM platforms;
DROP TABLE platforms;
ALTER TABLE platforms_new RENAME TO platforms;
CREATE TABLE market_positions (
    wager_id TEXT PRIMARY KEY REFERENCES wagers(id) ON DELETE CASCADE,
    title TEXT NOT NULL, side TEXT NOT NULL CHECK(side IN('yes','no')), entry_price TEXT NOT NULL,
    quantity TEXT NOT NULL, market_reference TEXT
);
CREATE TABLE manual_wager_statuses (
    id INTEGER PRIMARY KEY, wager_id TEXT NOT NULL REFERENCES wagers(id) ON DELETE CASCADE,
    record_revision INTEGER NOT NULL, revision TEXT NOT NULL, status TEXT NOT NULL, method TEXT,
    settled_at TEXT NOT NULL, UNIQUE(wager_id,record_revision,revision)
);
CREATE INDEX manual_wager_statuses_lookup ON manual_wager_statuses(wager_id,record_revision,id DESC);
"""
DB_VERSION = 6
WELCOME = {"zone": "America/Chicago", "unit_cents": 500, "spending_limit_cents": None}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _decoded(value):
    return json.loads(value) if value is not None else None


def _hash(value):
    return sha256(_json(value).encode()).hexdigest()


def _stamp(value):
    return timestamp(value).isoformat(timespec="microseconds")


def _schema_version(db):
    return db.execute("PRAGMA user_version").fetchone()[0]


def _install_market_platforms(db):
    for key, (name, kind) in PLATFORMS.items():
        if kind != "prediction_market":
            continue
        identity, label = key, name
        suffix = 1
        while not db.execute("INSERT OR IGNORE INTO platforms VALUES(?,?,?)", (identity, label, kind)).rowcount:
            identity = f"{key}-position" if suffix == 1 else f"{key}-position-{suffix}"
            label = f"{name} (positions)"
            suffix += 1


def _restore_missing_loss_returns(db):
    db.execute("""
        INSERT INTO payments(wager_id, revision, amount_cents, status, settled_at, recorded_at, source, automatic)
        SELECT w.id, 'manual-loss:' || m.revision, 0, 'lost', m.settled_at, ?,
               CASE WHEN w.kind = 'prediction_market' THEN 'prediction_market_' || m.method ELSE 'manual' END, 0
        FROM wagers w
        JOIN manual_wager_statuses m ON m.id = (
            SELECT MAX(id) FROM manual_wager_statuses WHERE wager_id = w.id AND record_revision = w.record_revision
        )
        LEFT JOIN payments p ON p.id = (SELECT MAX(id) FROM payments WHERE wager_id = w.id)
        WHERE m.status = 'lost' AND (p.amount_cents IS NULL OR p.automatic = 1)
    """, (_stamp(utc_now()),))


def _add_wager_dates(db):
    for field in ("entered_at", "wager_date", "calendar_date"):
        db.execute(f"ALTER TABLE wagers ADD COLUMN {field} TEXT")
    zone = ZoneInfo(db.execute("SELECT zone FROM configuration").fetchone()[0])
    placed = db.execute("SELECT id,placed_at FROM wagers").fetchall()
    db.executemany("UPDATE wagers SET wager_date=? WHERE id=?",
                   [(timestamp(at).tz_convert(zone).date().isoformat(), identity) for identity, at in placed])


def _migrate(db):
    """Advance the tracker atomically while retaining wager and receipt identifiers."""
    db.execute("PRAGMA foreign_keys=OFF")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            version = _schema_version(db)
            if version > DB_VERSION:
                raise ValueError("This tracker requires a newer database version.")
            for schema in (LEGACY_SCHEMA, UNIVERSAL_SCHEMA, MULTISPORT_SCHEMA)[version:]:
                for statement in schema.split(";"):
                    if statement.strip():
                        db.execute(statement)
            if version < 3:
                _install_market_platforms(db)
            if version < 4:
                _restore_missing_loss_returns(db)
            if version < 5:
                _add_wager_dates(db)
            if version < 6:
                db.execute("CREATE TABLE wager_imports (fingerprint TEXT PRIMARY KEY, wager_id TEXT NOT NULL "
                           "REFERENCES wagers(id) ON DELETE CASCADE)")
                db.execute("CREATE INDEX wager_imports_ticket ON wager_imports(wager_id)")
            if db.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("The tracker contains inconsistent references.")
            db.execute(f"PRAGMA user_version={DB_VERSION}")
    finally:
        db.execute("PRAGMA foreign_keys=ON")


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


def manual_return_cents(status, payment):
    if payment and not payment["automatic"] and payment["status"] == status:
        return payment["amount_cents"]
    return 0 if status == "lost" else None


def _date_text(value):
    if value is None or value == "":
        return None
    from datetime import date

    return date.fromisoformat(str(value)).isoformat()


def _clean(value, limit):
    return str(value or "").strip()[:limit]


def _leg(raw, sport):
    from src.phase53.markets import MARKET_DEFINITIONS, PERIODS, OPERATORS

    row = {key: raw[key] for key in (
        "player_id", "player_name", "team_id", "team", "opponent_team_id", "game_id", "tipoff_at", "label",
        "manual", "scoring_profile", "event_date", "tie_rule", "league", "provider_team_id",
        "provider_player_id", "provider_opponent_id", "provider_sport", "provider", "opponent", "opponent_name",
        "team_name", "home_team", "away_team", "competition", "settlement_rule",
    ) if raw.get(key) is not None}
    sport = _clean(raw.get("sport") or sport, 30).upper()
    if not sport or sport == "MIXED":
        raise ValueError("Choose the sport for each selection.")
    if event_id := _clean(raw.get("event_id") or raw.get("provider_event_id"), 100):
        row["event_id"] = event_id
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
    if not any(row.get(key) for key in ("label", "team", "player_name", "game_id", "event_id")):
        raise ValueError("Describe the selection or confirm its game.")
    return row | {"sport": sport, "market": market, "period": period, "operator": operator,
                  "threshold": format(threshold.normalize() if threshold else Decimal(0), "f")}


def _canonical_legs(legs):
    sports = {leg["sport"] for leg in legs}
    keys = []
    for leg in legs:
        game = leg.get("game_id") or leg.get("event_id")
        common = (leg["market"], leg["period"], leg["operator"], leg["threshold"], game,
                  leg.get("player_id") or leg.get("player_name"), leg.get("team_id") or leg.get("team"),
                  leg.get("label") if not game else None)
        # Preserve the stored v1/v2 NBA fingerprint while isolating identical IDs across sports.
        if len(sports) == 1 and not leg.get("event_id") and not leg.get("league"):
            keys.append(common)
        else:
            keys.append((leg["sport"], leg.get("league"), leg.get("event_date") if not game else None,
                         leg.get("opponent_name", leg.get("opponent")) if not game else None, *common))
    return keys


def _market_position(record):
    from src.phase53.prediction_market import quote_market_position

    market = record.get("market_position")
    if not isinstance(market, dict):
        raise ValueError("Enter the prediction-market position details.")
    title = _clean(market.get("title"), 500)
    side = _clean(market.get("side"), 10).lower()
    if not title or side not in {"yes", "no"}:
        raise ValueError("Enter a market title and choose Yes or No.")
    # A round-tripped position retains its recorded cost, including acquisition fees if provided.
    total = market.get("total_cost", record.get("stake"))
    if total is None and type(market.get("total_cost_cents")) is int:
        total = dollars(market["total_cost_cents"])
    priced = quote_market_position(market.get("entry_price"), market.get("quantity"), total_cost=total)
    return {"title": title, "side": side, "entry_price": format(priced["entry_price"].normalize(), "f"),
            "quantity": format(priced["quantity"].normalize(), "f"), "total_cost_cents": cents(priced["total_cost"]),
            "market_reference": _clean(market.get("market_reference"), 500) or None}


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
            if not self.path.is_file():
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
            version = _schema_version(db)
            if version > DB_VERSION:
                raise ValueError("This tracker requires a newer database version.")
            if version == 0 and not write:
                yield None
                return
            if version < DB_VERSION:
                if write:
                    _migrate(db)
                else:
                    with closing(sqlite3.connect(self.path, timeout=8)) as updater:
                        _migrate(updater)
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
        if not name or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", key) or kind not in PLATFORM_KINDS:
            raise ValueError("Enter a platform name and its record type.")
        with self._db(write=True) as db:
            saved = db.execute("INSERT INTO platforms VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name "
                               "WHERE platforms.kind=excluded.kind", (key, name, kind))
            if not saved.rowcount:
                raise ValueError("That label already belongs to another platform type. Use a distinct name.")
        return key

    def set_opening_balance(self, amount, *, opened_at=None):
        """Set the universal starting cash without recording a deposit or changing wagers."""
        with self._db(write=True) as db:
            prior = db.execute("SELECT * FROM bankroll WHERE key=1").fetchone()
            starting = cents(amount)
            when = _stamp(opened_at or (prior["opened_at"] if prior else self.now()))
            if not prior or (starting, when) != (prior["starting_cents"], prior["opened_at"]):
                db.execute("INSERT INTO bankroll VALUES(1,?,?,'manual') ON CONFLICT(key) DO UPDATE SET "
                           "starting_cents=excluded.starting_cents,opened_at=excluded.opened_at,source=excluded.source",
                           (starting, when))
            return dict(db.execute("SELECT starting_cents,opened_at,source FROM bankroll WHERE key=1").fetchone())

    def open_account(self, platform, starting=0, *, opened_at=None):
        """Keep legacy opening receipts for old integrations without creating a new wallet."""
        with self._db(write=True) as db:
            if not db.execute("SELECT 1 FROM platforms WHERE id=?", (platform,)).fetchone():
                raise ValueError("Choose a configured platform.")
            db.execute("INSERT OR IGNORE INTO accounts VALUES(?,?,?)",
                       (platform, cents(starting), _stamp(opened_at or self.now())))
            db.execute("INSERT INTO bankroll SELECT 1,SUM(starting_cents),MIN(opened_at),'legacy' FROM accounts WHERE TRUE "
                       "ON CONFLICT(key) DO UPDATE SET starting_cents=excluded.starting_cents,opened_at=excluded.opened_at "
                       "WHERE bankroll.source='legacy'")

    def cash_transaction(self, kind, platform=None, amount=None, *, to_platform=None, at=None, note="", reference=None):
        amount = cents(amount)
        if (kind not in TRANSACTIONS or amount < 1 or (kind == "transfer") != bool(to_platform)
                or to_platform and (not platform or to_platform == platform)):
            raise ValueError("Enter a positive movement amount and distinct labels for any legacy transfer.")
        when = _stamp(at or self.now())
        note, reference = _clean(note, 500), _clean(reference, 100) or None
        fingerprint = _hash([kind, platform, reference] if reference else [kind, platform, to_platform, amount, when])
        with self._db(write=True) as db:
            if any(not db.execute("SELECT 1 FROM platforms WHERE id=?", (key,)).fetchone()
                   for key in (platform, to_platform) if key):
                raise ValueError("Choose an existing platform label.")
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
            manual = db.execute("SELECT revision,status,method,settled_at FROM manual_wager_statuses "
                                "WHERE wager_id=? AND record_revision=? ORDER BY id DESC LIMIT 1",
                                (*bound, row["record_revision"])).fetchone()
            row["manual_settlement"] = dict(manual) if manual else None
            row["manual_status"] = manual["status"] if manual else None
            if manual and row["evaluation"]:
                row["evaluation"]["manual_status"] = manual["status"]
            market = db.execute("SELECT title,side,entry_price,quantity,market_reference FROM market_positions "
                                "WHERE wager_id=?", bound).fetchone() if row["kind"] == "prediction_market" else None
            row["market_position"] = dict(market) | {"total_cost_cents": row["stake_cents"]} if market else None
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

    @staticmethod
    def _import_owner(db, fingerprints, exclude=None):
        if not fingerprints:
            return None
        placeholders = ",".join("?" for _ in fingerprints)
        return db.execute(f"""
            SELECT id FROM (
                SELECT id FROM wagers WHERE import_hash IN ({placeholders})
                UNION ALL SELECT wager_id FROM wager_imports WHERE fingerprint IN ({placeholders})
            ) WHERE id IS NOT ? LIMIT 1
        """, (*fingerprints, *fingerprints, exclude)).fetchone()

    def import_exists(self, *fingerprints):
        with self._db() as db:
            return db is not None and bool(self._import_owner(db, fingerprints))

    def save_wager(self, record, *, wager_id=None):
        with self._db(write=True) as db:
            return self._save_wager(db, record, wager_id=wager_id)

    def save_market_position(self, record, *, wager_id=None):
        """Record a previously filled binary position without contacting an exchange."""
        fields = ("platform", "placed_at", "note", "external_id", "event_date", "wager_date", "calendar_date",
                  "import_hash", "import_fingerprints")
        payload = {key: record[key] for key in fields if key in record}
        return self.save_wager(payload | {"sport": "PREDICTION_MARKET", "kind": "prediction_market", "market_position": record},
                               wager_id=wager_id)

    def _save_wager(self, db, record, *, wager_id=None):
        from datetime import date

        previous = next(iter(self._wagers(db, wager_id)), None) if wager_id else None
        if wager_id and not previous:
            raise ValueError("The selected wager no longer exists.")
        platform, sport, kind = record["platform"], _clean(record.get("sport"), 30).upper(), record["kind"]
        profile = db.execute("SELECT kind FROM platforms WHERE id=?", (platform,)).fetchone()
        is_market = kind == "prediction_market"
        if not profile or kind not in KINDS | {"prediction_market"}:
            raise ValueError("Choose a sport, wager type, and platform label.")
        if previous and is_market != (previous["kind"] == "prediction_market"):
            raise ValueError("Keep prediction-market positions separate from sportsbook slips.")
        if is_market:
            if profile["kind"] != "prediction_market" or record.get("legs"):
                raise ValueError("Choose a prediction-market platform for a single binary position.")
            market = _market_position(record)
            sport, legs, canonical = "PREDICTION_MARKET", [], market
        else:
            if profile["kind"] == "prediction_market" and kind != "parlay" and (not previous or previous["platform"] != platform):
                raise ValueError("Use Prediction market entry for a standalone share position.")
            market = None
            legs = [_leg(item, sport) for item in record.get("legs", ())]
            if not 1 <= len(legs) <= 30 or (kind == "single" and len(legs) != 1) or (kind == "parlay" and len(legs) < 2):
                raise ValueError("Confirm the number of selections for this wager type.")
            sports = {leg["sport"] for leg in legs}
            sport = next(iter(sports)) if len(sports) == 1 else "MIXED"
            canonical = _canonical_legs(legs)
            if len(set(canonical)) != len(canonical):
                raise ValueError("The wager lists the same selection more than once.")
        settings = self._settings(db)
        unit = previous["unit_cents"] if previous else settings["unit_cents"]
        if not previous and record.get("external_id") and record.get("recorded_unit_cents") is not None:
            unit = record["recorded_unit_cents"]
            if type(unit) is not int or not 1 <= unit <= 100_000_000_000:
                raise ValueError("The original imported unit size is outside the supported range.")
        if market:
            stake = market["total_cost_cents"]
        else:
            stake = cents(record["stake"]) if record.get("stake") is not None else cents(
                decimal_value(record["stake_units"]) * dollars(unit))
        if stake < 1:
            raise ValueError("The recorded stake must be positive.")
        now = _stamp(self.now())
        placed = _stamp(record.get("placed_at") or (previous or {}).get("placed_at") or now)
        if placed > now:
            raise ValueError("The recorded placement time cannot be in the future.")
        entered = previous["entered_at"] if previous else now
        if not previous and record.get("external_id") and "entered_at" in record:
            entered = _stamp(record["entered_at"]) if record["entered_at"] else None
        wager_date = _date_text(record.get("wager_date"))
        if not wager_date and previous and placed == previous["placed_at"]:
            wager_date = previous["wager_date"]
        wager_date = wager_date or timestamp(placed).tz_convert(settings["zone"]).date().isoformat()
        if date.fromisoformat(wager_date) > timestamp(now).tz_convert(settings["zone"]).date():
            raise ValueError("The wager date cannot be in the future.")
        calendar_date = (_date_text(record["calendar_date"]) if "calendar_date" in record
                         else (previous or {}).get("calendar_date"))
        event_date = _date_text(record.get("event_date"))
        odds = _clean(record.get("odds"), 30) or None
        multiplier = record.get("multiplier")
        if multiplier is not None:
            multiplier = decimal_value(multiplier)
            if multiplier <= 0:
                raise ValueError("The payout multiplier must be positive.")
            multiplier = format(multiplier, "f")
        potential = (previous or {}).get("potential_total_cents")
        if "potential_total" in record:
            potential = cents(record["potential_total"]) if record["potential_total"] is not None else None
        terms = record.get("payout_terms")
        if is_market and (odds or multiplier is not None or potential is not None or terms):
            raise ValueError("Prediction-market positions settle by share redemption or proceeds, without sportsbook odds.")
        if terms is not None and (not isinstance(terms, dict) or len(_json(terms)) > 6500):
            raise ValueError("Payout terms must be a bounded, explicit rule record.")
        if not is_market and profile["kind"] == "prediction_market" and (terms or {}).get("confirmed"):
            raise ValueError("Record the actual payout for a prediction-market combo after settlement.")
        import_hash = record.get("import_hash") or (previous or {}).get("import_hash")
        aliases = record.get("import_fingerprints", ())
        if not isinstance(aliases, (list, tuple)) or len(aliases) > 20:
            raise ValueError("Invalid imported slip sources.")
        fingerprints = [*aliases, *([import_hash] if import_hash else [])]
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in fingerprints):
            raise ValueError("Invalid import fingerprint.")
        external_id = _clean(record.get("external_id") or (previous or {}).get("external_id"), 100) or None
        conditions = canonical if is_market else sorted(map(str, canonical))
        fingerprint = _hash([platform, sport, kind, stake, placed, event_date, conditions, odds, multiplier])
        identity = wager_id or uuid4().hex
        if self._import_owner(db, fingerprints, exclude=identity):
            raise ValueError("This wager or imported slip is already recorded.")
        changed = bool(previous and (
            [previous[k] for k in ("platform", "sport", "kind", "stake_cents", "placed_at", "event_date", "odds", "multiplier", "payout_terms")]
            != [platform, sport, kind, stake, placed, event_date, odds, multiplier, terms] or previous["legs"] != legs
            or previous["market_position"] != market))
        revision = previous["record_revision"] + int(changed) if previous else 1
        research_link = (previous or {}).get("research_link")
        if changed:
            db.execute("INSERT INTO wager_edits VALUES(?,?,?,?)", (identity, previous["record_revision"],
                       _stamp(self.now()), _json({k: v for k, v in previous.items() if k not in {"evaluation", "payment"}})))
            self._invalidate_automatic(db, identity, f"edit:{revision}", _stamp(self.now()))
            research_link = None
        columns = ("id", "platform", "sport", "kind", "stake_cents", "unit_cents", "placed_at", "event_date", "odds",
                   "multiplier", "payout_terms", "note", "research_link", "record_revision", "fingerprint", "import_hash", "external_id",
                   "potential_total_cents", "entered_at", "wager_date", "calendar_date")
        values = (identity, platform, sport, kind, stake, unit, placed, event_date, odds, multiplier,
                  _json(terms) if terms else None, _clean(record.get("note"), 1000), _json(research_link) if research_link else None,
                  revision, fingerprint, import_hash, external_id, potential, entered, wager_date, calendar_date)
        updates = ",".join(f"{column}=excluded.{column}" for column in columns[1:])
        try:
            db.execute(f"INSERT INTO wagers ({','.join(columns)}) VALUES({','.join('?' for _ in columns)}) "
                       f"ON CONFLICT(id) DO UPDATE SET {updates}", values)
        except sqlite3.IntegrityError as exc:
            raise ValueError("This wager or imported slip is already recorded.") from exc
        if aliases:
            db.executemany("INSERT OR IGNORE INTO wager_imports(fingerprint,wager_id) VALUES(?,?)",
                           [(value, identity) for value in set(aliases)])
        if not previous or changed:
            db.execute("DELETE FROM wager_legs WHERE wager_id=?", (identity,))
            db.executemany("INSERT INTO wager_legs VALUES(?,?,?)", [(identity, i, _json(leg)) for i, leg in enumerate(legs)])
            if market:
                db.execute("INSERT INTO market_positions VALUES(?,?,?,?,?,?) ON CONFLICT(wager_id) DO UPDATE SET "
                           "title=excluded.title,side=excluded.side,entry_price=excluded.entry_price,"
                           "quantity=excluded.quantity,market_reference=excluded.market_reference",
                           (identity, *(market[key] for key in ("title", "side", "entry_price", "quantity", "market_reference"))))
        return self._wagers(db, identity)[0]

    def set_calendar_date(self, identity, value):
        """Reassign the calendar day without editing the ticket or its payments."""
        day = _date_text(value)
        with self._db(write=True) as db:
            if not db.execute("UPDATE wagers SET calendar_date=? WHERE id=?", (day, identity)).rowcount:
                raise ValueError("The selected wager no longer exists.")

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

    def _manual_grade(self, db, wager, leg_results, at):
        from src.phase53.settlement import DEFINITE, _overall

        if leg_results is None:
            return False
        if not isinstance(leg_results, (list, tuple)) or len(leg_results) != len(wager["legs"]):
            raise ValueError("Enter each recorded selection result in its original order.")
        previous = wager.get("evaluation") or {}
        before = previous.get("legs", ())
        legs = [dict(before[i]) if i < len(before) else {"status": "open"} for i in range(len(leg_results))]
        changed = False
        for index, result in enumerate(leg_results):
            if result is None:
                continue
            if not isinstance(result, dict) or result.get("status") not in DEFINITE:
                raise ValueError("Choose a win, loss, push, or void for each graded selection.")
            status = result["status"]
            actual = result.get("actual_value")
            value = format(decimal_value(actual), "f") if actual is not None and str(actual).strip() else None
            prior = legs[index]
            if prior.get("source") == "user_reported_manual_condition":
                if (prior.get("status"), prior.get("actual_value")) == (status, value):
                    continue
                verified = prior.get("verified_check")
            else:
                verified = prior if prior.get("source") or prior.get("source_revision") else None
            legs[index] = {"status": status, "actual_value": value, "source": "user_reported_manual_condition", "observed_at": at}
            if verified is not None:
                legs[index]["verified_check"] = verified
            changed = True
        if not changed:
            return False
        new_revision = _hash(["manual-legs", previous.get("revision"), legs])
        db.execute("INSERT INTO evaluations(wager_id,record_revision,revision,status,evaluated_at,legs) VALUES(?,?,?,?,?,?)",
                   (wager["id"], wager["record_revision"], new_revision, _overall(legs, wager["kind"]), at, _json(legs)))
        return True

    def settle_manually(self, identity, *, status=None, amount=None, settled_at=None, leg_results=None, method=None,
                        expected_record_revision=None):
        """Apply the reported statuses and actual return as one atomic receipt."""
        now = _stamp(self.now())
        at = _stamp(settled_at) if settled_at is not None else None
        if (at is not None and at > now) or (status is not None and status not in PAYMENT_STATES):
            raise ValueError("Choose a settlement status and a date that has occurred.")
        proceeds = cents(amount) if amount is not None and str(amount).strip() else None
        if proceeds is not None and status is None:
            raise ValueError("Choose an overall result for the actual return.")
        with self._db(write=True) as db:
            wager = next(iter(self._wagers(db, identity)), None)
            if wager is None:
                raise ValueError("The selected wager no longer exists.")
            if expected_record_revision is not None and wager["record_revision"] != expected_record_revision:
                raise ValueError("The selections changed. Review the slip before settling it.")
            prior = wager.get("manual_settlement") or {}
            latest = wager.get("payment") or {}
            at = at or prior.get("settled_at") or latest.get("settled_at") or now
            if at < wager["placed_at"]:
                raise ValueError("Settlement cannot precede the recorded wager.")
            is_market = wager["kind"] == "prediction_market"
            if is_market:
                method = method or ("sale" if status == "cashed_out" else "resolution" if status else None)
                if method not in {"sale", "resolution"} or status is None or leg_results:
                    raise ValueError("Record a prediction-market resolution or sale with its overall result.")
            elif method is not None:
                raise ValueError("A share resolution or sale applies only to prediction markets.")
            if proceeds is None:
                proceeds = manual_return_cents(status, latest)
            if status and proceeds is None and latest and not latest["automatic"] and status != latest["status"]:
                raise ValueError("Enter the actual return when correcting an already settled bet.")
            graded = self._manual_grade(db, wager, leg_results, now)
            marked = status is not None and (status, method, at) != (prior.get("status"), prior.get("method"), prior.get("settled_at"))
            if marked:
                revision = _hash(["manual-overall", prior.get("revision"), status, method, at])
                db.execute("INSERT INTO manual_wager_statuses(wager_id,record_revision,revision,status,method,settled_at) "
                           "VALUES(?,?,?,?,?,?)", (identity, wager["record_revision"], revision, status, method, at))
            if proceeds is not None:
                source = f"prediction_market_{method}" if is_market else "manual"
                revision = _hash(["manual-proceeds", latest.get("revision"), proceeds, status, source, at])
                paid = self._payment(db, identity, revision, amount=proceeds, status=status, settled_at=at,
                                     source=source, automatic=False)
            else:
                paid = False
                if marked or graded:
                    revision = _hash(["manual-invalidate", wager["record_revision"], (wager.get("payment") or {}).get("revision")])
                    self._invalidate_automatic(db, identity, revision, at)
            return graded or marked or paid

    def record_evaluation(self, identity, revision, legs, *, status, evaluated_at=None, automatic_return=None,
                          expected_record_revision=None, expected_evaluation_revision=None):
        if status not in OUTCOMES:
            raise ValueError("Unknown evaluation status.")
        when = _stamp(evaluated_at or self.now())
        with self._db(write=True) as db:
            current = db.execute("SELECT record_revision,placed_at,kind FROM wagers WHERE id=?", (identity,)).fetchone()
            if (not current or current["kind"] == "prediction_market"
                    or (expected_record_revision is not None and current["record_revision"] != expected_record_revision)):
                return False
            previous = db.execute("SELECT revision,legs FROM evaluations WHERE wager_id=? AND record_revision=? ORDER BY id DESC LIMIT 1",
                                  (identity, current["record_revision"])).fetchone()
            if expected_record_revision is not None:
                if (previous["revision"] if previous else None) != expected_evaluation_revision:
                    return False
            if previous:
                preserved = _decoded(previous["legs"])
                if len(preserved) == len(legs):
                    legs = [old | {"verified_check": (new.get("verified_check") if new.get("source") == "user_reported_manual_condition" else new)}
                            if old.get("source") == "user_reported_manual_condition" else new
                            for old, new in zip(preserved, legs, strict=True)]
            manual_leg = any(row.get("source") == "user_reported_manual_condition" for row in legs)
            if manual_leg:
                from src.phase53.settlement import _overall

                status = _overall(legs, current["kind"])
            grade = db.execute("INSERT OR IGNORE INTO evaluations(wager_id,record_revision,revision,status,evaluated_at,legs)"
                               " VALUES(?,?,?,?,?,?)", (identity, current["record_revision"], revision, status, when, _json(legs)))
            if not grade.rowcount:
                return False
            manual = db.execute("SELECT 1 FROM manual_wager_statuses WHERE wager_id=? AND record_revision=? LIMIT 1",
                                (identity, current["record_revision"])).fetchone() if automatic_return else None
            if automatic_return and not (manual or manual_leg):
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
        wager = self.wager(identity)
        if not wager or type(index) is not int or not 0 <= index < len(wager["legs"]):
            raise ValueError("Choose a recorded selection.")
        results = [None] * len(wager["legs"])
        results[index] = {"status": status, "actual_value": actual}
        return self.settle_manually(identity, leg_results=results, expected_record_revision=wager["record_revision"])

    def _snapshot(self, db):
        data = {"settings": self._settings(db), "platforms": [{"id": key, "name": value[0], "kind": value[1]}
                for key, value in PLATFORMS.items()], "bankroll": None, "accounts": [], "transactions": [],
                "wagers": [], "unit_history": []}
        if db:
            opening = db.execute("SELECT starting_cents,opened_at,source FROM bankroll WHERE key=1").fetchone()
            data.update(bankroll=dict(opening) if opening else None,
                        platforms=self._rows(db, "SELECT * FROM platforms ORDER BY name"),
                        accounts=self._rows(db, "SELECT a.*,p.name FROM accounts a JOIN platforms p ON p.id=a.platform ORDER BY p.name"),
                        transactions=self._rows(db, "SELECT id,kind,platform,to_platform,amount_cents,at,note,reference FROM cash_events ORDER BY at,id"),
                        wagers=self._wagers(db), unit_history=self._rows(db, "SELECT at,unit_cents FROM unit_history ORDER BY id"))
        return data

    def snapshot(self):
        from src.phase53.analytics import balances

        with self._db() as db:
            data = self._snapshot(db)
        return data | {"balances": balances(data)}

    def evaluation_history(self, identity):
        with self._db() as db:
            if db is None:
                return {"evaluations": [], "payments": [], "manual_statuses": []}
            return {"evaluations": [row | {"legs": _decoded(row["legs"])} for row in self._rows(
                db, "SELECT * FROM evaluations WHERE wager_id=? ORDER BY id", (identity,))],
                    "payments": self._rows(db, "SELECT * FROM payments WHERE wager_id=? ORDER BY id", (identity,)),
                    "manual_statuses": self._rows(db, "SELECT * FROM manual_wager_statuses WHERE wager_id=? ORDER BY id", (identity,))}

    def export_json(self):
        data = self.snapshot()
        data.pop("balances")
        return _json({"schema": DB_VERSION, **data}) + "\n"

    def export_csv(self):
        output = StringIO(newline="")
        fields = ("id", "platform", "sport", "kind", "placed_at", "entered_at", "wager_date", "event_date", "calendar_date",
                  "stake_cents", "unit_cents",
                  "odds", "multiplier", "potential_total_cents", "legs", "market_position", "evaluation", "payment",
                  "manual_settlement", "research_link")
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
        from src.phase53.analytics import balances

        with self._db() as db:
            data = self._snapshot(db)
            control = {"returns": 0, "pending": 0, "pnl": 0}
            flows = {}
            if db:
                control = db.execute("""SELECT
                    COALESCE(SUM(p.amount_cents),0) AS returns,
                    COALESCE(SUM(CASE WHEN p.amount_cents IS NULL THEN w.stake_cents ELSE 0 END),0) AS pending,
                    COALESCE(SUM(p.amount_cents - w.stake_cents),0) AS pnl
                    FROM wagers w LEFT JOIN payments p ON p.id=(SELECT MAX(id) FROM payments WHERE wager_id=w.id)
                """).fetchone()
                flows = {row["kind"]: row["amount"] for row in db.execute(
                    "SELECT kind,SUM(amount_cents) AS amount FROM cash_events GROUP BY kind")}
        balance = balances(data)["combined"]
        external_cash = flows.get("deposit", 0) - flows.get("withdrawal", 0) + flows.get("cash_bonus", 0)
        opening = data["bankroll"] or {}
        recorded = opening.get("starting_cents", 0) + external_cash + control["pnl"]
        expected = {"recorded_cents": recorded, "available_cents": recorded - control["pending"],
                    "pending_stake_cents": control["pending"], "total_returns_cents": control["returns"],
                    "net_profit_cents": control["pnl"]}
        differences = {key: balance[key] - value for key, value in expected.items()}
        return {"balanced": not any(differences.values()), "accounts": int(bool(opening)), "wagers": len(data["wagers"]),
                "cash_events": len(data["transactions"]), "differences_cents": differences}

    def backup_bytes(self):
        with self._db() as db:
            if db is None:
                raise ValueError("Add a bankroll or wager before exporting its backup.")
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
            version = _schema_version(incoming)
            if version >= 2:
                expected.add("bankroll")
            if version >= 3:
                expected.update({"market_positions", "manual_wager_statuses"})
            if version >= 6:
                expected.add("wager_imports")
            if (names != expected or not 1 <= version <= DB_VERSION
                    or incoming.execute("PRAGMA quick_check").fetchone()[0] != "ok"
                    or incoming.execute("PRAGMA foreign_key_check").fetchone()):
                raise ValueError("The file is not a valid tracker backup for this version.")
            if incoming.execute("SELECT 1 FROM sqlite_schema WHERE type IN ('trigger','view','virtual')").fetchone():
                raise ValueError("The tracker backup contains an unexpected database object.")
            if version < DB_VERSION:
                _migrate(incoming)
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path.touch(mode=0o600, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=8)) as existing:
                incoming.backup(existing)
