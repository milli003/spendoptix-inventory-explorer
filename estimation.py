"""estimation.py - derive the audience / inventory fields for every property.

IMPORTANT: apart from fields mapped directly from the source `type` column, everything here is a
rule-based ESTIMATE built from (a) keywords in the property name, (b) the source type, (c) the CPM
rank and (d) generic category "priors". These are modelling assumptions, not measured data, and are
labelled Estimated with a method and a confidence. Edit the tables below to improve them.
"""
import re

import numpy as np
import pandas as pd

from constants import *            # noqa: F401,F403  (label lists + thresholds)
from reach import to_int_percent

# =============================================================== keyword tables
# Matching is on whole words (words of <=4 letters must match exactly, longer ones match as prefixes).
CATEGORY_KEYWORDS = [   # priority order: first category with a hit wins
    ("Kids", ["kids", "kid", "cartoon", "chhota bheem", "pogo", "nick", "sony yay", "chuchu",
              "pinkfong", "babybus", "motu patlu", "disney junior"]),
    ("Education", ["byju", "unacademy", "vedantu", "physics wallah", "physicswallah", "toppr",
                   "doubtnut", "education", "edu", "shiksha", "careers360", "exam", "jee", "neet",
                   "testbook", "gradeup", "learn", "school", "academy", "coaching", "upgrad"]),
    ("Finance", ["moneycontrol", "economic times", "et now", "etnow", "business standard", "livemint",
                 "mint", "cnbc", "bloomberg", "zerodha", "groww", "upstox", "paytm", "phonepe", "gpay",
                 "google pay", "cred", "bhim", "finance", "bank", "insurance", "policybazaar", "stock",
                 "invest", "mutual fund", "bankbazaar", "money", "business"]),
    ("Gaming", ["mpl", "games", "game", "gaming", "ludo", "rummy", "bgmi", "pubg", "free fire",
                "winzo", "zupee", "poki", "miniclip", "gamezop", "esports", "carrom", "clash"]),
    ("Sports", ["cricket", "cricbuzz", "cricinfo", "sports", "sportskeeda", "fancode", "kabaddi",
                "ipl", "football", "isl", "dream11", "fantasy", "star sports", "sony sports", "espn",
                "wwe", "f1", "hockey", "tennis", "badminton", "my11circle", "myteam11", "bcci", "khel"]),
    ("Music", ["gaana", "saavn", "wynk", "spotify", "hungama music", "resso", "music", "fm", "radio",
               "audio", "podcast", "pocket fm", "kuku fm"]),
    ("Shopping", ["flipkart", "amazon", "myntra", "meesho", "ajio", "nykaa", "snapdeal", "shopping",
                  "shop", "firstcry", "bigbasket", "blinkit", "zepto", "tata cliq", "tatacliq",
                  "jiomart", "olx", "cars24", "cardekho", "99acres", "magicbricks", "classifieds",
                  "deals", "coupon", "cashback", "shopsy", "lenskart"]),
    ("News", ["news", "newsbytes", "livehindustan", "hindustan", "news18", "aaj tak", "aajtak", "ndtv", "times now", "republic", "abp",
              "india today", "hindustan times", "times of india", "hindu", "indian express", "dainik",
              "navbharat", "amar ujala", "jagran", "dailyhunt", "inshorts", "tv9", "india tv", "firstpost",
              "the print", "scroll", "lallantop", "patrika", "eenadu", "sakshi", "manorama",
              "mathrubhumi", "lokmat", "samachar", "sandesh", "prajavani", "dinamalar", "vikatan",
              "thanthi", "tribune", "telegraph", "deccan", "mid day", "outlook"]),
    ("Lifestyle", ["lifestyle", "fashion", "beauty", "femina", "vogue", "healthifyme", "fitness",
                   "health", "recipe", "cook", "food", "tarla", "parenting", "babycenter", "wedding",
                   "shaadi", "jeevansathi", "matrimony", "astro", "horoscope", "travel", "makemytrip",
                   "yatra", "zomato", "swiggy", "dineout", "pinterest", "decor", "wellness", "yoga"]),
    ("Utilities", ["truecaller", "weather", "cleaner", "launcher", "keyboard", "vpn", "browser",
                   "calculator", "flashlight", "files", "scanner", "qr", "ola", "uber", "maps",
                   "mapmyindia", "redbus", "irctc", "shareit", "xender", "utility", "tools",
                   "wallpaper", "antivirus", "battery", "dialer", "caller", "recharge"]),
    ("Entertainment", ["hotstar", "jiocinema", "jio cinema", "sonyliv", "sony liv", "zee5", "voot",
                       "netflix", "prime video", "mx player", "altbalaji", "sun nxt", "sunnxt",
                       "hoichoi", "aha", "youtube", "jiotv", "tata play", "xstream", "movies", "movie",
                       "bollywood", "tollywood", "film", "cinema", "bookmyshow", "entertainment", "tv",
                       "ott", "stream", "play", "series", "shows", "serial", "discovery", "eros",
                       "shemaroo", "moj", "josh", "sharechat", "likee", "chingari", "instagram",
                       "facebook", "snapchat", "telegram"]),
]

LANGUAGE_KEYWORDS = {
    "Hindi": ["hindi", "livehindustan", "aaj tak", "aajtak", "dainik", "navbharat", "amar ujala", "jagran", "zee hindi",
              "india tv", "abp news", "ndtv india", "republic bharat", "news nation", "zee news",
              "news18 india", "lallantop", "patrika", "bharat"],
    "English": ["english", "times now", "the hindu", "indian express", "hindustan times",
                "economic times", "moneycontrol", "business standard", "livemint", "mint", "cnbc",
                "ndtv 24", "times of india", "firstpost", "the print", "scroll", "inshorts",
                "republic world", "india today"],
    "Tamil": ["tamil", "dinamalar", "vikatan", "thanthi", "dinamani",
              "behindwoods", "galatta", "kalaignar", "polimer", "puthiya thalaimurai"],
    "Telugu": ["telugu", "aha", "eenadu", "sakshi", "gulte", "tollywood", "etv win", "andhra"],
    "Kannada": ["kannada", "vijay karnataka", "prajavani", "udayavani", "public tv", "kasturi"],
    "Malayalam": ["malayalam", "manorama", "mathrubhumi", "asianet", "mazhavil", "kerala", "surya tv"],
    "Bengali": ["bengali", "bangla", "anandabazar", "ei samay", "hoichoi", "zee bangla", "ananda",
                "sangbad", "kolkata"],
    "Marathi": ["marathi", "lokmat", "sakal", "loksatta", "saam", "zee marathi", "majha",
                "maharashtra", "pudhari"],
    "Gujarati": ["gujarati", "gujarat", "sandesh", "divya bhaskar", "gujarat samachar"],
    "Punjabi": ["punjabi", "punjab", "jagbani", "chaupal", "ptc", "ajit"],
    "Odia": ["odia", "odisha", "sambad", "kanak", "otv", "orissa", "prameya"],
}

# brands whose language set is known to be specific (assumption from public brand positioning)
BRAND_LANGUAGES = {"sun nxt": ["Tamil", "Telugu", "Kannada", "Malayalam", "Bengali"],
                   "sunnxt": ["Tamil", "Telugu", "Kannada", "Malayalam", "Bengali"]}

# big national platforms that serve many languages (assumption, Low confidence)
MULTILINGUAL_BRANDS = [
    "hotstar", "jiocinema", "jio cinema", "youtube", "sharechat", "moj", "josh", "dailyhunt", "zee5",
    "sonyliv", "sony liv", "mx player", "prime video", "netflix", "jiosaavn", "gaana", "wynk",
    "jiotv", "jio setup box", "truecaller", "flipkart", "amazon", "meesho", "paytm", "phonepe", "mpl", "dream11", "zomato", "swiggy",
]
MULTILINGUAL_SET = ["Hindi", "English", "Tamil", "Telugu", "Kannada", "Malayalam", "Bengali", "Marathi"]

OTT_BRANDS = ["hotstar", "jiocinema", "jio cinema", "sonyliv", "sony liv", "zee5", "voot", "netflix",
              "prime video", "mx player", "altbalaji", "sun nxt", "sunnxt", "hoichoi", "aha", "discovery",
              "eros", "shemaroo", "jiotv", "xstream"]
VIDEO_CATEGORIES = {"Entertainment", "Sports", "News", "Kids", "Music"}

# =============================================================== category "priors" (percent)
# (Male, Female, Unknown)
GENDER_PRIOR = {
    "Sports": (76, 19, 5), "News": (66, 28, 6), "Kids": (48, 44, 8), "Entertainment": (56, 39, 5),
    "Music": (57, 38, 5), "Regional": (55, 40, 5), "Finance": (74, 20, 6), "Lifestyle": (28, 67, 5),
    "Gaming": (68, 26, 6), "Education": (58, 37, 5), "Shopping": (42, 53, 5), "Utilities": (62, 32, 6),
}
# (18-24, 25-34, 35-44, 45-54, 55+)
AGE_PRIOR = {
    "Sports": (26, 36, 20, 11, 7), "News": (16, 29, 25, 18, 12), "Kids": (6, 38, 36, 14, 6),
    "Entertainment": (24, 36, 22, 12, 6), "Music": (34, 36, 16, 9, 5), "Regional": (18, 30, 26, 16, 10),
    "Finance": (14, 38, 27, 13, 8), "Lifestyle": (22, 36, 24, 12, 6), "Gaming": (38, 36, 15, 8, 3),
    "Education": (62, 24, 8, 4, 2), "Shopping": (24, 38, 22, 11, 5), "Utilities": (22, 34, 24, 14, 6),
}
# (Premium, Upper-Middle, Middle, Lower-Middle, Value)
INCOME_PRIOR = {
    "Sports": (9, 22, 31, 24, 14), "News": (10, 23, 31, 22, 14), "Kids": (10, 24, 32, 22, 12),
    "Entertainment": (12, 26, 31, 20, 11), "Music": (9, 23, 31, 23, 14), "Regional": (5, 15, 30, 30, 20),
    "Finance": (22, 33, 28, 12, 5), "Lifestyle": (16, 28, 30, 17, 9), "Gaming": (6, 16, 30, 29, 19),
    "Education": (7, 17, 31, 28, 17), "Shopping": (9, 21, 31, 25, 14), "Utilities": (8, 19, 30, 28, 15),
}
# share of the property's India users who live in the Top 8 metros
METRO_PRIOR = {
    "Sports": .24, "News": .22, "Kids": .26, "Entertainment": .30, "Music": .27, "Regional": .14,
    "Finance": .42, "Lifestyle": .36, "Gaming": .18, "Education": .20, "Shopping": .28, "Utilities": .20,
}
# floor CPM as a fraction of the listed CPM
FLOOR_PRIOR = {
    "Sports": .80, "News": .75, "Kids": .75, "Entertainment": .80, "Music": .70, "Regional": .70,
    "Finance": .78, "Lifestyle": .72, "Gaming": .65, "Education": .70, "Shopping": .70, "Utilities": .60,
}
# affinity penetration (% of the property's audience) - everyone else gets AFF_BACKGROUND
AFF_BACKGROUND = {"Cricket fans": 10, "Movie buffs": 10, "Auto intenders": 6, "Young parents": 8,
                  "Finance & investing": 7, "Tech & gadgets": 9, "Travel": 7, "Fashion & beauty": 6,
                  "Gamers": 8, "Students & exam prep": 6, "News seekers": 9, "Music lovers": 9,
                  "Online shoppers": 9, "Foodies": 6}
AFF_PRIOR = {
    "Sports": {"Cricket fans": 62, "Auto intenders": 14, "Gamers": 16, "Tech & gadgets": 15},
    "News": {"News seekers": 58, "Finance & investing": 16, "Auto intenders": 14, "Cricket fans": 24, "Travel": 12},
    "Kids": {"Young parents": 64, "Online shoppers": 18, "Movie buffs": 22, "Foodies": 12},
    "Entertainment": {"Movie buffs": 60, "Music lovers": 22, "Cricket fans": 28, "Foodies": 13, "Travel": 13, "Young parents": 14},
    "Music": {"Music lovers": 62, "Movie buffs": 30, "Fashion & beauty": 14, "Cricket fans": 15, "Gamers": 14},
    "Regional": {"Movie buffs": 38, "Music lovers": 20, "News seekers": 20, "Cricket fans": 20, "Online shoppers": 14},
    "Finance": {"Finance & investing": 66, "Auto intenders": 22, "Travel": 18, "Tech & gadgets": 20, "News seekers": 28, "Cricket fans": 18},
    "Lifestyle": {"Fashion & beauty": 48, "Foodies": 32, "Travel": 26, "Young parents": 20, "Online shoppers": 22, "Movie buffs": 18},
    "Gaming": {"Gamers": 70, "Tech & gadgets": 32, "Cricket fans": 22, "Music lovers": 18, "Movie buffs": 16},
    "Education": {"Students & exam prep": 72, "Tech & gadgets": 18, "Gamers": 14},
    "Shopping": {"Online shoppers": 70, "Fashion & beauty": 28, "Young parents": 18, "Tech & gadgets": 20, "Foodies": 12},
    "Utilities": {"Tech & gadgets": 36, "Online shoppers": 16, "Auto intenders": 14, "Travel": 14, "Finance & investing": 14},
}

# Content "sub-types" visible in a property's name. Each entry nudges the audience
# (factors multiply the category prior; 1.0 = no change). These are judgement calls, not measured data.
SUBTYPE_ADJUST = [
    (["drama", "dramas", "reels", "shorts"],
     {"Female": 1.35}, {"18–24": .9, "25–34": 1.1, "35–44": 1.15}, {}),
    (["viki", "asian"],
     {"Female": 1.5}, {"18–24": 1.35, "25–34": 1.1, "45–54": .7, "55+": .6}, {"Premium": 1.1}),
    (["live tv", "livetv", "set top", "setup box"],
     {}, {"18–24": .85, "35–44": 1.1, "45–54": 1.2, "55+": 1.25}, {"Value": 1.1}),
    (["browser", "channel"],
     {"Male": 1.1}, {"18–24": 1.1, "25–34": 1.1, "55+": .8}, {}),
    (["plex"],
     {"Male": 1.15}, {"25–34": 1.1, "35–44": 1.1, "18–24": .85}, {"Premium": 1.25, "Upper-Middle": 1.15}),
    (["tv plus", "tv+"],
     {"Female": 1.05}, {"35–44": 1.1, "45–54": 1.15}, {"Upper-Middle": 1.1}),
]
NATIONAL_MIX = {  # average Indian internet user - big-reach properties drift towards this
    "gender": (62, 33, 5), "age": (24, 35, 22, 12, 7), "income": (8, 20, 31, 25, 16),
}

# =============================================================== small helpers
_patterns = {}


def _text(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def has_kw(text, kw):
    """Short keywords (<=4 letters) must be a whole word; 5 letters match a word start; longer ones match
    anywhere (so 'hotstar' is found in 'jiohotstar' and 'hindustan times' in 'hindustantimes.com')."""
    pat = _patterns.get(kw)
    if pat is None:
        if len(kw) <= 4:
            pat = re.compile(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])")
        elif len(kw) == 5:
            pat = re.compile(r"(?<![a-z0-9])" + re.escape(kw))
        else:
            pat = re.compile(re.escape(kw))
        _patterns[kw] = pat
    if pat.search(text):
        return True
    return " " in kw and len(kw) >= 7 and kw.replace(" ", "") in text.replace(" ", "")


def _any(text, words):
    return [w for w in words if has_kw(text, w)]


def _meta(status, method, conf):
    return {"status": status, "method": method, "confidence": conf}


def _scale(vec, labels, factors):
    """vec (tuple of numbers) -> dict multiplied by factors (default 1)."""
    return {lab: v * factors.get(lab, 1.0) for lab, v in zip(labels, vec)}


# =============================================================== derivation of each field
def derive_environment(types_all, name):
    t = " ".join(types_all).lower()
    envs = []
    if re.search(r"ctv|smart ?tv|connected tv|fast channel", t):
        envs.append("CTV")
    if re.search(r"\bott\b|streaming|svod|avod|\bvod\b", t):
        envs.append("OTT")
    if re.search(r"\bapp\b|android|\bios\b|mobile app", t):
        envs.append("App")
    if re.search(r"web|site|portal|mweb|desktop", t):
        envs.append("Web/mWeb")
    if envs:
        return envs, _meta("Known", f"Mapped directly from the source type value '{' / '.join(types_all)}'", "High")
    n = _text(name)
    if has_kw(n, "ctv"):
        return ["CTV"], _meta("Estimated", "Name mentions CTV (source type not recognised)", "Low")
    if _any(n, OTT_BRANDS) or has_kw(n, "ott"):
        return ["OTT"], _meta("Estimated", "Known streaming brand name (source type not recognised)", "Low")
    if has_kw(n, "app"):
        return ["App"], _meta("Estimated", "Name contains 'app' (source type not recognised)", "Low")
    return ["Web/mWeb"], _meta("Estimated", "Default - source type not recognised and no name clue", "Low")


def derive_platform(env, types_all, env_meta):
    t = " ".join(types_all).lower()
    explicit = []
    if "android" in t:
        explicit.append("Android")
    if re.search(r"\bios\b|iphone", t):
        explicit.append("iOS")
    if explicit:
        return explicit, _meta("Known", "Stated in the source type value", "High")
    plats = []
    if "App" in env:
        plats += ["Android", "iOS"]
    if "OTT" in env:
        plats += ["Android", "iOS", "CTV/Smart TV"]
    if "CTV" in env:
        plats += ["CTV/Smart TV"]
    if "Web/mWeb" in env:
        plats += ["Web"]
    plats = list(dict.fromkeys(plats))
    conf = "Medium" if env_meta["status"] == "Known" else "Low"
    return plats, _meta("Estimated", "Derived from environment: App→Android+iOS, OTT→mobile apps+Smart TV, "
                                     "CTV→Smart TV, Web/mWeb→Web", conf)


def derive_category(name, types_all, env, langs_found):
    text = _text(name + " " + " ".join(types_all))
    for cat, kws in CATEGORY_KEYWORDS:
        hit = _any(text, kws)
        if hit:
            if cat == "Entertainment" and len(langs_found) == 1 and langs_found[0] not in ("Hindi", "English"):
                return "Regional", _meta("Estimated", f"Keyword '{hit[0]}' = entertainment, single regional language "
                                                      f"({langs_found[0]}) → Regional", "Medium")
            return cat, _meta("Estimated", f"Keyword '{hit[0]}' found in the property name/type", "Medium")
    return "Entertainment", _meta("Estimated", "No keyword matched - defaulted to Entertainment; please review", "Low")


def derive_languages(name, category):
    text = _text(name)
    brand = _any(text, list(BRAND_LANGUAGES))
    if brand:
        return list(BRAND_LANGUAGES[brand[0]]), _meta("Estimated", f"Brand '{brand[0]}' is a multi-language southern-India service (assumption)", "Low")
    found = [lang for lang, kws in LANGUAGE_KEYWORDS.items() if _any(text, kws)]
    if found:
        # keep canonical order, always list explicit mentions
        ordered = [l for l in LANGUAGES if l in found]
        return ordered, _meta("Estimated", "Language keywords in the property name: " +
                              ", ".join(sorted({k for l in found for k in _any(text, LANGUAGE_KEYWORDS[l])})), "Medium")
    if _any(text, MULTILINGUAL_BRANDS):
        return list(MULTILINGUAL_SET), _meta("Estimated", "Large multi-language national platform (assumption)", "Low")
    if category == "Finance":
        return ["English", "Hindi"], _meta("Estimated", "Finance/business audiences skew English-first (assumption)", "Low")
    return ["Hindi", "English"], _meta("Estimated", "No language clue - national default Hindi + English", "Low")


def derive_geography(langs, metro_share):
    regional = [l for l in langs if l not in ("Hindi", "English")]
    only_regional = bool(langs) and len(regional) == len(langs) and len(langs) == 1
    if only_regional:
        geo = [STATE_FOR_LANGUAGE[regional[0]]]
        meta = _meta("Estimated", f"Single regional language ({regional[0]}) → home state", "Medium")
    else:
        geo = [GEO_NATIONAL]
        meta = _meta("Estimated", "Hindi/English or multi-language property → national footprint", "Medium")
    if metro_share >= METRO_TAG_MIN_SHARE:
        geo.append(GEO_METROS)
        meta["method"] += f"; tagged Top 8 Metros because estimated metro share ≥ {METRO_TAG_MIN_SHARE:.0%}"
    return geo, meta


def derive_media(env, types_all, category):
    t = " ".join(types_all).lower()
    media, known = [], False
    if "video" in t:
        media.append("Video"),
    if "display" in t:
        media.append("Display")
    if media:
        return [m for m in MEDIA_TYPES if m in media], _meta("Known", "Stated in the source type value", "High")
    if set(env) <= {"OTT", "CTV"}:
        return ["Video"], _meta("Estimated", "OTT/CTV inventory is video", "Medium")
    media = ["Display"] + (["Video"] if category in VIDEO_CATEGORIES else [])
    return media, _meta("Estimated", "App/web inventory: display always; video assumed for "
                                     "entertainment/sports/news/kids/music content", "Low")


# ----------------------------------------------------------------- audience model
def _audience(category, env, langs, cpm_rank, users_rank=0.5, name=""):
    """Return (gender, age, income) as exact-100 integer dicts + a short method note.

    Starts from the category prior, then applies one small adjustment per signal that is specific to
    the property: environment, language, name sub-type, CPM rank and audience size.
    """
    notes = [f"'{category}' category prior"]
    g = _scale(GENDER_PRIOR[category], GENDERS, {})
    a = _scale(AGE_PRIOR[category], AGES, {})
    inc = _scale(INCOME_PRIOR[category], INCOMES, {})

    def mult(d, factors):
        return {k: v * factors.get(k, 1) for k, v in d.items()}

    # environment
    if "CTV" in env:
        a = mult(a, {"18–24": .6, "35–44": 1.2, "45–54": 1.25, "55+": 1.2})
        inc = mult(inc, {"Premium": 1.4, "Upper-Middle": 1.25, "Lower-Middle": .8, "Value": .6})
        g["Female"] *= 1.08
        notes.append("CTV: household viewing skews older and more affluent")
    elif "OTT" in env:
        a["18–24"] *= .95
        inc = mult(inc, {"Premium": 1.2, "Upper-Middle": 1.15, "Value": .8})
        notes.append("OTT: streaming users skew more affluent")
    elif "Web/mWeb" in env and "App" not in env:
        a = mult(a, {"18–24": .9, "45–54": 1.1, "55+": 1.2})
        g["Unknown"] *= 1.5
        notes.append("Web: more logged-out traffic and older users")

    # language
    regional = [l for l in langs if l not in ("Hindi", "English")]
    if len(langs) == 1 and regional:
        inc = mult(inc, {"Premium": .7, "Upper-Middle": .8, "Lower-Middle": 1.2, "Value": 1.3})
        notes.append("single regional language: lower-income skew")
    elif langs == ["Hindi"]:
        g = mult(g, {"Male": 1.06})
        a = mult(a, {"45–54": 1.1, "55+": 1.15, "18–24": .95})
        inc = mult(inc, {"Premium": .85, "Lower-Middle": 1.1, "Value": 1.15})
        notes.append("Hindi-only: Hindi-belt skew (more male, older, lower income)")
    elif langs and langs[0] == "English":
        inc = mult(inc, {"Premium": 1.35, "Upper-Middle": 1.2, "Lower-Middle": .85, "Value": .7})
        notes.append("English-first: more affluent skew")
    elif len(langs) >= 6:
        notes.append("multi-language platform: broad mix")

    # sub-type words in the name
    text = _text(name)
    for words, gf, af, incf in SUBTYPE_ADJUST:
        hit = _any(text, words)
        if hit:
            g, a, inc = mult(g, gf), mult(a, af), mult(inc, incf)
            notes.append(f"name contains '{hit[0]}'")

    # CPM rank: pricier inventory is bought for more affluent, prime-age audiences
    d = cpm_rank - 0.5                         # -0.5 (cheapest) ... +0.5 (dearest)
    inc = mult(inc, {"Premium": 1 + .5 * d, "Upper-Middle": 1 + .35 * d, "Lower-Middle": 1 - .3 * d, "Value": 1 - .6 * d})
    a = mult(a, {"25–34": 1 + .15 * d, "35–44": 1 + .15 * d, "18–24": 1 - .2 * d})
    notes.append("CPM rank within the file nudges income and age")

    # audience size: very large properties look like the average internet user
    w = 0.35 * users_rank
    for d_, key, labels in ((g, "gender", GENDERS), (a, "age", AGES), (inc, "income", INCOMES)):
        total = sum(d_.values())
        for lab, avg in zip(labels, NATIONAL_MIX[key]):
            d_[lab] = (1 - w) * d_[lab] / total * 100 + w * avg
    notes.append("larger audiences drift towards the national internet-user mix")
    return to_int_percent(g), to_int_percent(a), to_int_percent(inc), "; ".join(notes)


def _affinities(category, gender, age, income):
    pen = dict(AFF_BACKGROUND)
    pen.update(AFF_PRIOR.get(category, {}))
    m, f = gender["Male"] / 100, gender["Female"] / 100
    p2544 = (age["25–34"] + age["35–44"]) / 100
    affluent = (income["Premium"] + income["Upper-Middle"]) / 100
    adj = {
        "Young parents": p2544 / 0.45, "Auto intenders": (m / 0.6) * (affluent / 0.33),
        "Finance & investing": affluent / 0.33, "Fashion & beauty": f / 0.4, "Cricket fans": m / 0.6,
        "Gamers": ((age["18–24"] + age["25–34"]) / 100) / 0.6, "Students & exam prep": (age["18–24"] / 100) / 0.3,
    }
    out = {a: int(round(min(90, max(1, p * adj.get(a, 1.0))))) for a, p in pen.items()}
    tagged = {a: p for a, p in out.items() if p >= AFFINITY_TAG_MIN}
    if len(tagged) < 2:                                   # always keep the top 2
        for a, p in sorted(out.items(), key=lambda kv: -kv[1])[:2]:
            tagged[a] = p
    return dict(sorted(tagged.items(), key=lambda kv: -kv[1]))


def _metro_share(category, env, langs, cpm_rank):
    s = METRO_PRIOR[category]
    regional = [l for l in langs if l not in ("Hindi", "English")]
    if len(langs) == 1 and regional:
        s *= .75
    elif langs and langs[0] == "English":
        s *= 1.25
    elif langs == ["Hindi"]:
        s *= .9
    if "CTV" in env:
        s *= 1.3
    elif env == ["Web/mWeb"]:
        s *= .95
    s *= 1 + 0.3 * (cpm_rank - 0.5)
    return float(min(0.60, max(0.08, s)))


def _floor_cpm(cpm, category, env):
    if pd.isna(cpm) or cpm <= 0:
        return np.nan, 0, _meta("Estimated", "Cannot be estimated - listed CPM missing/invalid", "Low")
    ratio = FLOOR_PRIOR[category]
    if "CTV" in env or "OTT" in env:
        ratio += .03
    elif env == ["Web/mWeb"]:
        ratio -= .03
    ratio = min(.9, max(.5, ratio))
    floor = min(float(cpm), float(max(1, round(cpm * ratio))))      # never above the listed CPM
    return floor, ratio, _meta("Estimated", f"≈{ratio:.0%} of listed CPM (category/environment heuristic); "
                                            "not a quoted rate-card floor", "Low")


# =============================================================== main entry point
def build_profile(row, cpm_rank, users_rank=0.5):
    name, types_all = row["property_name"], row["types_all"]
    meta = {}
    env, meta["environment"] = derive_environment(types_all, name)
    plat, meta["platform"] = derive_platform(env, types_all, meta["environment"])
    # languages first (category rule needs them), then category (languages rule needs a provisional category)
    langs_found = [l for l, kws in LANGUAGE_KEYWORDS.items() if _any(_text(name), kws)]
    category, meta["content_category"] = derive_category(name, types_all, env, langs_found)
    langs, meta["languages"] = derive_languages(name, category)
    media, meta["media_type"] = derive_media(env, types_all, category)

    gender, age, income, note = _audience(category, env, langs, cpm_rank, users_rank, name)
    conf = "Medium" if meta["content_category"]["confidence"] == "Medium" else "Low"
    for key in ("gender", "age", "income"):
        meta[key] = _meta("Estimated", f"Model estimate, NOT measured: {note}", conf)
    aff = _affinities(category, gender, age, income)
    meta["affinities"] = _meta("Estimated", "Category penetration prior adjusted by the estimated gender/age/income "
                                            f"mix; tagged when ≥{AFFINITY_TAG_MIN}% (top 2 always kept)", "Low")

    share = _metro_share(category, env, langs, cpm_rank)
    geo, meta["geography"] = derive_geography(langs, share)
    floor, _, meta["floor_cpm"] = _floor_cpm(row["cpm_inr"], category, env)

    total = row["monthly_users"]
    meta["total_reach"] = _meta(row["users_status"], row["users_method"],
                                "High" if row["users_status"] == "Known" else "Low")
    metro = max(1, round(total * share)) if pd.notna(total) else np.nan
    meta["metro_reach"] = _meta("Estimated", f"Total users × {share:.1%} metro share (category/language/environment "
                                             f"prior; Top 8 metros = {TOP8_METROS})", "Low")

    scores = [CONF_SCORE[meta[k]["confidence"]] for k in
              ("platform", "media_type", "environment", "content_category", "languages", "gender", "age",
               "income", "affinities", "metro_reach")]
    avg = float(np.mean(scores))
    overall = "High" if avg >= 2.4 else "Medium" if avg >= 1.6 else "Low"
    if row["users_status"] == "Estimated" or pd.isna(total):
        overall = "Low"

    flags = list(row["flags"])
    if meta["content_category"]["confidence"] == "Low":
        flags.append("Content category defaulted (no keyword matched) - review")
    if meta["environment"]["status"] == "Estimated":
        flags.append(f"Source type '{row['type']}' not recognised - environment inferred from name")
    return {
        "platform": plat, "media_type": media, "environment": env, "geography": geo,
        "content_category": category, "languages": langs, "floor_cpm": floor,
        "gender": gender, "age": age, "income": income, "affinities": aff,
        "metro_share": share, "metro_reach": metro, "total_reach": total,
        "confidence": overall, "meta": meta, "flags": flags,
    }


def estimate_inventory(clean):
    """Add every derived field to the cleaned dataframe."""
    rank = clean["cpm_inr"].rank(pct=True).fillna(0.5)
    users_rank = clean["monthly_users"].rank(pct=True).fillna(0.5)
    rows = []
    for i, row in clean.iterrows():
        rows.append(build_profile(row, float(rank[i]), float(users_rank[i])))
    derived = pd.DataFrame(rows, index=clean.index)
    keep = clean.drop(columns=["flags", "monthly_users"])
    out = pd.concat([keep, derived], axis=1)
    out["monthly_users"] = clean["monthly_users"]
    return out


# =============================================================== export
def flatten_for_export(df):
    """One flat row per property: original values, used values, estimates, status/method/confidence."""
    cols = {
        "property_name": df["property_name"], "type": df["type"], "source_names": df["source_names"],
        "source_rows": df["source_rows"], "cpm_inr_original": df["cpm_inr_original"],
        "monthly_users_original": df["monthly_users_original"], "cpm_inr_used": df["cpm_inr"],
        "monthly_users_used": df["monthly_users"],
        "platform": df["platform"].map(", ".join), "media_type": df["media_type"].map(", ".join),
        "environment": df["environment"].map(", ".join), "geography": df["geography"].map(", ".join),
        "content_category": df["content_category"], "languages": df["languages"].map(", ".join),
        "floor_cpm_inr": df["floor_cpm"], "top8_metro_reach": df["metro_reach"],
        "gender_pct": df["gender"].map(lambda d: "; ".join(f"{k} {v}%" for k, v in d.items())),
        "age_pct": df["age"].map(lambda d: "; ".join(f"{k} {v}%" for k, v in d.items())),
        "income_pct": df["income"].map(lambda d: "; ".join(f"{k} {v}%" for k, v in d.items())),
        "affinities_pct": df["affinities"].map(lambda d: "; ".join(f"{k} {v}%" for k, v in d.items())),
        "confidence": df["confidence"], "is_non_indian_flag": df["is_non_indian"],
        "data_quality_flags": df["flags"].map(" | ".join),
    }
    for extra in ("target_share", "target_reach", "target_upper", "target_basis"):
        if extra in df.columns:
            cols[f"filtered_{extra}"] = df[extra]
    out = pd.DataFrame(cols)
    for key, label in DERIVED_FIELDS:
        out[f"{key}_status"] = df["meta"].map(lambda m: m[key]["status"])
        out[f"{key}_method"] = df["meta"].map(lambda m: m[key]["method"])
        out[f"{key}_confidence"] = df["meta"].map(lambda m: m[key]["confidence"])
    return out
