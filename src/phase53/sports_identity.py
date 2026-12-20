"""Deterministic sport and side labels for wager entry and result matching."""

from collections import defaultdict
import re
from unicodedata import normalize


SPORT_ALIASES = {
    "NBA": ("nba", "pro basketball"),
    "NFL": ("nfl", "pro football"),
    "NCAAF": ("ncaaf", "ncaa football", "college football playoff", "college football", "cfb", "cfp", "fbs", "fcs"),
    "SOCCER": ("soccer",),
    "TENNIS": ("tennis",),
    "NHL": ("nhl", "hockey"),
    "MLB": ("mlb", "baseball"),
    "NCAAB": ("ncaab", "college basketball", "ncaam", "ncaa basketball"),
    "OTHER": ("other",),
}
LEAGUES = {
    "eng.1": ("SOCCER", "epl", "english premier league", "premier league"),
    "usa.1": ("SOCCER", "mls", "major league soccer"),
    "uefa.champions": ("SOCCER", "ucl", "uefa champions league", "champions league"),
    "uefa.europa": ("SOCCER", "uel", "uefa europa league", "europa league"),
    "esp.1": ("SOCCER", "la liga", "laliga"),
    "ger.1": ("SOCCER", "bundesliga"),
    "ita.1": ("SOCCER", "serie a"),
    "fra.1": ("SOCCER", "ligue 1"),
    "fifa.world": ("SOCCER", "fifa world cup", "world cup"),
    "atp": ("TENNIS", "atp tour", "atp"),
    "wta": ("TENNIS", "wta tour", "wta"),
}

NFL_TEAMS = {
    "Arizona Cardinals": ("ARI", "Cardinals"),
    "Atlanta Falcons": ("ATL", "Falcons", "Dirty Birds"),
    "Baltimore Ravens": ("BAL", "Ravens"),
    "Buffalo Bills": ("BUF", "Bills"),
    "Carolina Panthers": ("CAR", "Panthers"),
    "Chicago Bears": ("CHI", "Bears"),
    "Cincinnati Bengals": ("CIN", "Bengals"),
    "Cleveland Browns": ("CLE", "Browns"),
    "Dallas Cowboys": ("DAL", "Cowboys"),
    "Denver Broncos": ("DEN", "Broncos"),
    "Detroit Lions": ("DET", "Lions"),
    "Green Bay Packers": ("GB", "Packers"),
    "Houston Texans": ("HOU", "Texans"),
    "Indianapolis Colts": ("IND", "Colts"),
    "Jacksonville Jaguars": ("JAX", "Jaguars", "Jags"),
    "Kansas City Chiefs": ("KC", "Chiefs"),
    "Las Vegas Raiders": ("LV", "Raiders"),
    "Los Angeles Chargers": ("LAC", "Chargers"),
    "Los Angeles Rams": ("LAR", "Rams", "LA Rams"),
    "Miami Dolphins": ("MIA", "Dolphins"),
    "Minnesota Vikings": ("MIN", "Vikings"),
    "New England Patriots": ("NE", "Patriots", "Pats"),
    "New Orleans Saints": ("NO", "Saints"),
    "New York Giants": ("NYG", "Giants", "NY Giants"),
    "New York Jets": ("NYJ", "Jets", "NY Jets"),
    "Philadelphia Eagles": ("PHI", "Eagles"),
    "Pittsburgh Steelers": ("PIT", "Steelers"),
    "San Francisco 49ers": ("SF", "49ers", "Niners"),
    "Seattle Seahawks": ("SEA", "Seahawks", "Hawks"),
    "Tampa Bay Buccaneers": ("TB", "Buccaneers", "Bucs"),
    "Tennessee Titans": ("TEN", "Titans"),
    "Washington Commanders": ("WSH", "WAS", "Commanders"),
}

# Canonical school and club labels, with conservative exact aliases. Event
# identity and participant IDs still come from the cached result provider.
COLLEGE_TEAMS = {
    "Alabama Crimson Tide": ("Alabama", "Bama", "Crimson Tide"),
    "Arizona State Sun Devils": ("Arizona State", "Sun Devils"),
    "Arkansas Razorbacks": ("Arkansas", "Razorbacks"),
    "Auburn Tigers": ("Auburn",),
    "Boise State Broncos": ("Boise State",),
    "BYU Cougars": ("BYU", "Brigham Young"),
    "Cincinnati Bearcats": ("Cincinnati Bearcats", "Bearcats"),
    "Clemson Tigers": ("Clemson",),
    "Colorado Buffaloes": ("Colorado Buffaloes", "Colorado Buffs"),
    "Duke Blue Devils": ("Duke", "Blue Devils"),
    "Florida Gators": ("Florida", "Gators"),
    "Florida State Seminoles": ("Florida State", "Seminoles", "FSU"),
    "Georgia Bulldogs": ("Georgia",),
    "Georgia Tech Yellow Jackets": ("Georgia Tech", "Yellow Jackets"),
    "Illinois Fighting Illini": ("Illinois", "Fighting Illini"),
    "Indiana Hoosiers": ("Indiana", "Hoosiers"),
    "Iowa Hawkeyes": ("Iowa", "Hawkeyes"),
    "Iowa State Cyclones": ("Iowa State", "Cyclones"),
    "Kansas Jayhawks": ("Kansas", "Jayhawks"),
    "Kansas State Wildcats": ("Kansas State", "K-State"),
    "Kentucky Wildcats": ("Kentucky",),
    "Liberty Flames": ("Liberty Flames",),
    "Louisville Cardinals": ("Louisville", "Cardinals"),
    "LSU Tigers": ("LSU", "Louisiana State"),
    "Miami Hurricanes": ("Miami Hurricanes", "Miami FL", "Miami"),
    "Michigan Wolverines": ("Michigan", "Wolverines"),
    "Michigan State Spartans": ("Michigan State", "Spartans"),
    "Minnesota Golden Gophers": ("Minnesota Golden Gophers", "Golden Gophers"),
    "Mississippi State Bulldogs": ("Mississippi State",),
    "Missouri Tigers": ("Missouri", "Mizzou"),
    "Navy Midshipmen": ("Navy", "Midshipmen"),
    "Nebraska Cornhuskers": ("Nebraska", "Cornhuskers"),
    "North Carolina Tar Heels": ("North Carolina", "UNC", "Tar Heels"),
    "NC State Wolfpack": ("NC State", "Wolfpack"),
    "Northwestern Wildcats": ("Northwestern",),
    "Notre Dame Fighting Irish": ("Notre Dame", "Fighting Irish"),
    "Ohio State Buckeyes": ("Ohio State", "Buckeyes", "OSU"),
    "Oklahoma Sooners": ("Oklahoma", "Sooners"),
    "Oklahoma State Cowboys": ("Oklahoma State", "Cowboys", "OSU"),
    "Ole Miss Rebels": ("Ole Miss", "Mississippi"),
    "Oregon Ducks": ("Oregon", "Ducks"),
    "Oregon State Beavers": ("Oregon State", "Beavers", "OSU"),
    "Penn State Nittany Lions": ("Penn State", "Nittany Lions", "PSU"),
    "Pittsburgh Panthers": ("Pittsburgh Panthers", "Pitt"),
    "Purdue Boilermakers": ("Purdue", "Boilermakers"),
    "SMU Mustangs": ("SMU",),
    "South Carolina Gamecocks": ("South Carolina", "Gamecocks"),
    "Stanford Cardinal": ("Stanford", "Cardinal"),
    "Syracuse Orange": ("Syracuse",),
    "TCU Horned Frogs": ("TCU", "Horned Frogs"),
    "Tennessee Volunteers": ("Tennessee", "Volunteers", "Vols"),
    "Texas Longhorns": ("Texas", "Longhorns"),
    "Texas A&M Aggies": ("Texas A&M", "Texas A and M", "TAMU"),
    "Texas Tech Red Raiders": ("Texas Tech", "Red Raiders"),
    "Tulane Green Wave": ("Tulane", "Green Wave"),
    "UCLA Bruins": ("UCLA", "Bruins"),
    "UConn Huskies": ("UConn", "Connecticut"),
    "USC Trojans": ("USC", "USC Trojans", "Southern California"),
    "Utah Utes": ("Utah", "Utes"),
    "Vanderbilt Commodores": ("Vanderbilt", "Commodores"),
    "Virginia Cavaliers": ("Virginia", "Virginia Cavaliers"),
    "Virginia Tech Hokies": ("Virginia Tech", "Hokies"),
    "Wake Forest Demon Deacons": ("Wake Forest", "Demon Deacons"),
    "Washington Huskies": ("Washington Huskies",),
    "Washington State Cougars": ("Washington State", "Wazzu"),
    "West Virginia Mountaineers": ("West Virginia", "Mountaineers"),
    "Wisconsin Badgers": ("Wisconsin", "Badgers"),
}

SOCCER_TEAMS = {
    "Arsenal": ("Gunners",), "Aston Villa": ("Villa",), "Bournemouth": (),
    "Brighton & Hove Albion": ("Brighton", "Brighton and Hove Albion"),
    "Burnley": (), "Chelsea": (), "Crystal Palace": (), "Everton": (), "Fulham": (),
    "Leeds United": ("Leeds",), "Leicester City": ("Leicester",), "Liverpool": ("Liverpool FC",),
    "Manchester City": ("Man City", "Man C", "ManCity", "MCFC"),
    "Manchester United": ("Man United", "Man Utd", "Man U", "ManU", "MUFC"),
    "Newcastle United": ("Newcastle",), "Nottingham Forest": ("Forest",),
    "Tottenham Hotspur": ("Tottenham", "Spurs",), "West Ham United": ("West Ham",),
    "Wolverhampton Wanderers": ("Wolves",),
    "Atlético Madrid": ("Atletico Madrid", "Atleti"), "Barcelona": ("FC Barcelona", "Barça", "Barca"),
    "Real Madrid": ("Real", "Real Madrid CF"), "Real Sociedad": (), "Sevilla": ("Sevilla FC",),
    "Bayern Munich": ("Bayern", "Bayern München"), "Borussia Dortmund": ("Dortmund", "BVB"),
    "Bayer Leverkusen": ("Leverkusen",), "RB Leipzig": (), "Eintracht Frankfurt": ("Frankfurt",),
    "Juventus": ("Juve",), "AC Milan": (), "Internazionale": ("Inter Milan", "Inter"),
    "Napoli": ("SSC Napoli",), "AS Roma": ("Roma",), "Lazio": (), "Atalanta": (),
    "Paris Saint-Germain": ("Paris Saint Germain", "PSG", "Paris SG"), "Marseille": ("Olympique Marseille",),
    "Lyon": ("Olympique Lyonnais",), "Monaco": ("AS Monaco",),
    "Benfica": ("SL Benfica",), "Porto": ("FC Porto",), "Sporting CP": ("Sporting Lisbon",),
    "Ajax Amsterdam": ("Ajax",), "PSV Eindhoven": ("PSV",), "Feyenoord": (),
    "Inter Miami CF": ("Inter Miami",), "LA Galaxy": (), "Los Angeles FC": ("LAFC",),
    "Seattle Sounders FC": ("Seattle Sounders", "Sounders"), "Columbus Crew": ("Crew",),
    "New York City FC": ("NYCFC",), "New York Red Bulls": ("NY Red Bulls",),
    "Atlanta United FC": ("Atlanta United",), "FC Cincinnati": (),
    "Portland Timbers": ("Timbers",), "Orlando City SC": ("Orlando City",),
    "Philadelphia Union": ("Union",), "Toronto FC": (), "Vancouver Whitecaps FC": ("Vancouver Whitecaps",),
    "Celtic": ("Celtic FC",), "Rangers": ("Glasgow Rangers", "Rangers FC"),
}

PLAYER_ALIASES = {
    "NFL": {
        "Patrick Mahomes": ("Mahomes",), "Josh Allen": ("Josh Allen",), "Lamar Jackson": ("Lamar", "Lamar Jackson"),
        "Joe Burrow": ("Burrow",), "Justin Jefferson": ("Jefferson",), "Ja'Marr Chase": ("Jamarr Chase",),
        "Christian McCaffrey": ("McCaffrey", "CMC"), "Saquon Barkley": ("Barkley",),
        "Travis Kelce": ("Kelce",), "Jalen Hurts": ("Hurts",), "CeeDee Lamb": ("Ceedee",),
        "Derrick Henry": ("Derrick Henry",), "Jayden Daniels": ("Jayden Daniels",),
    },
    "SOCCER": {
        "Lionel Messi": ("Messi",), "Erling Haaland": ("Haaland",), "Kylian Mbappé": ("Mbappe",),
        "Mohamed Salah": ("Salah",), "Harry Kane": ("Kane",), "Cristiano Ronaldo": ("Ronaldo",),
        "Bukayo Saka": ("Saka",), "Jude Bellingham": ("Bellingham",),
    },
    "TENNIS": {
        "Novak Djokovic": ("Djokovic", "Djoker"), "Carlos Alcaraz": ("Alcaraz",),
        "Jannik Sinner": ("Sinner",), "Alexander Zverev": ("Zverev",),
        "Daniil Medvedev": ("Medvedev",), "Taylor Fritz": ("Fritz",), "Iga Świątek": ("Swiatek", "Iga"),
        "Aryna Sabalenka": ("Sabalenka",), "Coco Gauff": ("Gauff",),
        "Elena Rybakina": ("Rybakina",), "Jessica Pegula": ("Pegula",),
        "Madison Keys": ("Madison Keys",), "Jasmine Paolini": ("Paolini",),
    },
}

# A short nickname may belong to an unrelated team in a legacy-supported sport.
COLLISIONS = {
    "giants": {"MLB"}, "cardinals": {"MLB"}, "jets": {"NHL"}, "panthers": {"NHL"},
    "rangers": {"NHL", "MLB"}, "ducks": {"NHL"}, "bruins": {"NHL"}, "flames": {"NHL"},
    "yankees": {"MLB"}, "dodgers": {"MLB"}, "blue jays": {"MLB"},
}


def normalized(value):
    text = normalize("NFKD", str(value)).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _alias_index(source):
    index = defaultdict(set)
    for canonical, aliases in source.items():
        for entry in (canonical, *aliases):
            index[normalized(entry)].add(canonical)
    return dict(index)


TEAM_INDEX = {sport: _alias_index(source) for sport, source in
              (("NFL", NFL_TEAMS), ("NCAAF", COLLEGE_TEAMS), ("SOCCER", SOCCER_TEAMS))}
PLAYER_INDEX = {sport: _alias_index(source) for sport, source in PLAYER_ALIASES.items()}
SPORT_CODES = {normalized(alias): sport for sport, aliases in SPORT_ALIASES.items() for alias in aliases}
LEAGUE_CODES = {normalized(alias): (sport, league) for league, (sport, *aliases) in LEAGUES.items()
                for alias in (league, *aliases)}
PREFIX = "|".join(sorted((r"\s+".join(map(re.escape, alias.split()))
                          for alias in {*SPORT_CODES, *LEAGUE_CODES}), key=len, reverse=True))
SPORT_TAG = re.compile(rf"\[\s*({PREFIX})\s*\]|\(\s*({PREFIX})\s*\)|\s*[:–—]\s*({PREFIX})\s*$", re.I)
SPORT_PREFIX = re.compile(rf"^\s*({PREFIX})(?=\s|:|$)\s*[:–—-]?\s*", re.I)


def sport_tag(line):
    tags = []

    def remove(match):
        key = normalized(next(item for item in match.groups() if item))
        tags.append(LEAGUE_CODES.get(key) or (SPORT_CODES[key], None))
        return " "

    content = SPORT_TAG.sub(remove, line).strip(" \t:–—·")
    while match := SPORT_PREFIX.match(content):
        remove(match)
        content = content[match.end():]
    sports = {sport for sport, _ in tags}
    leagues = {league for _, league in tags if league}
    if len(sports) > 1 or len(leagues) > 1:
        return content, "OTHER", None, "This selection lists conflicting sports or leagues."
    return content, next(iter(sports), None), next(iter(leagues), None), None


def external_names(name, sport, *, player=False):
    index = PLAYER_INDEX if player else TEAM_INDEX
    return index.get(sport, {}).get(normalized(name), set())


def known_sports(name):
    key = normalized(name)
    sports = set(COLLISIONS.get(key, ()))
    sports.update(sport for index in (TEAM_INDEX, PLAYER_INDEX) for sport, rows in index.items() if key in rows)
    return sports
