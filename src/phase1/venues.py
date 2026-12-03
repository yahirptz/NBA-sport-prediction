"""Approximate NBA arena locations used for straight-line distance estimates."""

# Coordinates are rounded to hundredths of a degree. A venue name and city are
# both required so an unknown or moved arena cannot inherit another location.
_ARENAS = {
    ("Atlanta", "State Farm Arena"): (33.76, -84.40, "America/New_York"),
    ("Austin", "Moody Center"): (30.28, -97.73, "America/Chicago"),
    ("Berlin", "Uber Arena"): (52.51, 13.44, "Europe/Berlin"),
    ("Boston", "TD Garden"): (42.37, -71.06, "America/New_York"),
    ("Brooklyn", "Barclays Center"): (40.68, -73.98, "America/New_York"),
    ("Charlotte", "Spectrum Center"): (35.23, -80.84, "America/New_York"),
    ("Chicago", "United Center"): (41.88, -87.67, "America/Chicago"),
    ("Cleveland", "Rocket Arena"): (41.50, -81.69, "America/New_York"),
    ("Dallas", "American Airlines Center"): (32.79, -96.81, "America/Chicago"),
    ("Denver", "Ball Arena"): (39.75, -105.01, "America/Denver"),
    ("Detroit", "Little Caesars Arena"): (42.34, -83.05, "America/Detroit"),
    ("Houston", "Toyota Center"): (29.75, -95.36, "America/Chicago"),
    ("Indianapolis", "Gainbridge Fieldhouse"): (39.76, -86.16, "America/Indiana/Indianapolis"),
    ("Inglewood", "Intuit Dome"): (33.94, -118.34, "America/Los_Angeles"),
    ("Las Vegas", "T-Mobile Arena"): (36.10, -115.18, "America/Los_Angeles"),
    ("London", "The O2 Arena"): (51.50, 0.00, "Europe/London"),
    ("Los Angeles", "Crypto.com Arena"): (34.04, -118.27, "America/Los_Angeles"),
    ("Manchester", "Co-op Live"): (53.49, -2.20, "Europe/London"),
    ("Memphis", "FedExForum"): (35.14, -90.05, "America/Chicago"),
    ("Mexico City", "Arena CDMX"): (19.50, -99.18, "America/Mexico_City"),
    ("Miami", "Kaseya Center"): (25.78, -80.19, "America/New_York"),
    ("Milwaukee", "Fiserv Forum"): (43.05, -87.92, "America/Chicago"),
    ("Minneapolis", "Target Center"): (44.98, -93.28, "America/Chicago"),
    ("New Orleans", "Smoothie King Center"): (29.95, -90.08, "America/Chicago"),
    ("New York", "Madison Square Garden"): (40.75, -73.99, "America/New_York"),
    ("Oklahoma City", "Paycom Center"): (35.46, -97.52, "America/Chicago"),
    ("Orlando", "Kia Center"): (28.54, -81.38, "America/New_York"),
    ("Paris", "Accor Arena"): (48.84, 2.38, "Europe/Paris"),
    ("Philadelphia", "Xfinity Mobile Arena"): (39.90, -75.17, "America/New_York"),
    ("Phoenix", "Mortgage Matchup Center"): (33.45, -112.07, "America/Phoenix"),
    ("Portland", "Moda Center"): (45.53, -122.67, "America/Los_Angeles"),
    ("Sacramento", "Golden 1 Center"): (38.58, -121.50, "America/Los_Angeles"),
    ("Salt Lake City", "Delta Center"): (40.77, -111.90, "America/Denver"),
    ("San Antonio", "Alamodome"): (29.42, -98.48, "America/Chicago"),
    ("San Antonio", "Frost Bank Center"): (29.43, -98.44, "America/Chicago"),
    ("San Francisco", "Chase Center"): (37.77, -122.39, "America/Los_Angeles"),
    ("Toronto", "Scotiabank Arena"): (43.64, -79.38, "America/Toronto"),
    ("Washington", "Capital One Arena"): (38.90, -77.02, "America/New_York"),
}
_ALIASES = {
    "Amway Center": "Kia Center",
    "AT&T Center": "Frost Bank Center",
    "Footprint Center": "Mortgage Matchup Center",
    "FTX Arena": "Kaseya Center",
    "Mexico City Arena": "Arena CDMX",
    "Miami-Dade Arena": "Kaseya Center",
    "PHX Arena": "Mortgage Matchup Center",
    "Rocket Mortgage FieldHouse": "Rocket Arena",
    "STAPLES Center": "Crypto.com Arena",
    "Vivint Arena": "Delta Center",
    "Wells Fargo Center": "Xfinity Mobile Arena",
}


def arena_coordinates(name: str | None, city: str | None) -> tuple:
    """Return estimated coordinates and IANA zone when the venue is recognized."""
    if city == "Mexico City, Mexico":
        city = "Mexico City"
    return _ARENAS.get((city, _ALIASES.get(name, name)), (None, None, None))
