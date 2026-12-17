"""constants.py - shared labels and thresholds.

Everything a beginner might want to tweak (thresholds, label lists) lives here.
"""

# ---------------------------------------------------------------- labels
PLATFORMS = ["Android", "iOS", "Web", "CTV/Smart TV"]
MEDIA_TYPES = ["Display", "Video"]
ENVIRONMENTS = ["App", "OTT", "CTV", "Web/mWeb"]
CATEGORIES = [
    "Sports", "News", "Kids", "Entertainment", "Music", "Regional",
    "Finance", "Lifestyle", "Gaming", "Education", "Shopping", "Utilities",
]
LANGUAGES = [
    "Hindi", "English", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Bengali", "Marathi", "Gujarati", "Punjabi", "Odia",
]
GENDERS = ["Male", "Female", "Unknown"]
AGES = ["18–24", "25–34", "35–44", "45–54", "55+"]
INCOMES = ["Premium", "Upper-Middle", "Middle", "Lower-Middle", "Value"]
AFFINITIES = [
    "Cricket fans", "Movie buffs", "Auto intenders", "Young parents",
    "Finance & investing", "Tech & gadgets", "Travel", "Fashion & beauty",
    "Gamers", "Students & exam prep", "News seekers", "Music lovers",
    "Online shoppers", "Foodies",
]
GEO_NATIONAL = "National"
GEO_METROS = "Top 8 Metros"
TOP8_METROS = "Delhi NCR, Mumbai, Bengaluru, Chennai, Hyderabad, Kolkata, Pune, Ahmedabad"

STATE_FOR_LANGUAGE = {
    "Tamil": "Tamil Nadu", "Telugu": "Andhra Pradesh & Telangana",
    "Kannada": "Karnataka", "Malayalam": "Kerala", "Bengali": "West Bengal",
    "Marathi": "Maharashtra", "Gujarati": "Gujarat", "Punjabi": "Punjab",
    "Odia": "Odisha",
}

# ---------------------------------------------------------------- thresholds
MIN_PLAUSIBLE_CPM = 5          # INR - below this a CPM is suspicious
MAX_PLAUSIBLE_CPM = 2000       # INR - above this a CPM is suspicious
IQR_FENCE = 1.5                # statistical outlier fence on log10(CPM)
MAX_PLAUSIBLE_USERS = 900_000_000   # about the size of India's internet user base
MIN_PLAUSIBLE_USERS = 10_000        # below this a monthly-user figure is suspicious
USERS_DISAGREE_PCT = 10        # merged variants that differ by more than this % are flagged
AFFINITY_TAG_MIN = 12          # % penetration needed to tag a property with an affinity
METRO_TAG_MIN_SHARE = 0.15     # property is tagged "Top 8 Metros" if >= 15% of users are metro users

CONF_SCORE = {"High": 3, "Medium": 2, "Low": 1}

# (field key, label) for every derived field - used for the status/method/confidence table
DERIVED_FIELDS = [
    ("total_reach", "Total India monthly users"),
    ("platform", "Platform"),
    ("media_type", "Media type"),
    ("environment", "Environment"),
    ("geography", "Geography"),
    ("content_category", "Content category"),
    ("languages", "Languages"),
    ("floor_cpm", "Floor CPM (₹)"),
    ("gender", "Gender split"),
    ("age", "Age split"),
    ("income", "Household income split"),
    ("affinities", "Affinities"),
    ("metro_reach", "Top 8 metro reach"),
]

INCOME_RANGES = {   # monthly household income, as defined in the assignment
    "Premium": "₹1,00,000+", "Upper-Middle": "₹60,000–99,999", "Middle": "₹30,000–59,999",
    "Lower-Middle": "₹15,000–29,999", "Value": "under ₹15,000",
}
