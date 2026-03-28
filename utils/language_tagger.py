"""
utils/language_tagger.py
Tags each token in a Hinglish sentence as:
    0 = Hindi  (romanized Hindi word)
    1 = English (English word)
    2 = Mixed  (ambiguous / code-switched)

Used by SACL and FACT architectures.
"""

import re

# ── Hindi word sets (from our hinglish_detector work) ────────────────────────

HINDI_WORDS = {
    "hai", "hain", "nahi", "nhi", "karo", "bhai", "yaar",
    "badhega", "badhegi", "girega", "giregi", "upar", "neeche",
    "lagta", "lagti", "lagte", "paisa", "paise", "hoon",
    "tha", "thi", "gaya", "gayi", "gaye", "accha", "achha",
    "acchi", "bekar", "abhi", "phir", "chalega", "milega",
    "yeh", "woh", "bahut", "zyada", "bilkul", "pakka",
    "matlab", "theek", "mushkil", "kharido", "becho",
    "fayda", "nuksan", "duba", "barbad", "khelna", "phansa",
    "averaging", "maal", "dhandha", "rupaye", "isliye",
    "kyunki", "zaroor", "raha", "rahi", "rahe", "aaya",
    "aayi", "aaye", "dekho", "suno", "bolna", "bola",
    "jaldi", "dheere", "haan", "arre", "oye", "yaar",
    "kharid", "kharida", "becha", "milega", "banega",
    "banegi", "multibagger", "jugaad", "munafa", "bazaar",
    "toh", "aur", "lekin", "magar", "agar", "jab", "tab",
    "kyun", "kya", "kab", "kahan", "kaise", "kitna",
    "sahi", "galat", "bura", "acha", "naya", "purana",
    "bada", "chota", "mast", "zabardast", "jhakaas",
    "sab", "kuch", "koi", "pehle", "baad", "saath",
    "wala", "wali", "wale", "utha", "gira", "duba",
    "rocket", "loot", "tabah", "khatam", "paisa",
    "badhiya", "milenge", "karega", "aayega", "jayega",
    "rahega", "lagega", "bolega", "dikhega", "samjhega",
    "ka", "ki", "ke", "ko", "se", "mein", "ho", "aaj",
    "hua", "hui", "hue", "bech", "le", "de", "aa", "ja",
    "sab", "kuch", "koi", "ek", "do", "teen", "char",
    "kal", "ab", "par", "bhi", "hi", "na", "toh",
    "mile", "mila", "mili", "aaya", "gayi", "gaye",
    "reliance", "nifty", "sensex",
}

# Common English financial words
ENGLISH_WORDS = {
    "stock", "market", "buy", "sell", "hold", "profit",
    "loss", "gain", "trade", "trading", "invest", "investment",
    "portfolio", "return", "returns", "equity", "share", "shares",
    "bullish", "bearish", "breakout", "support", "resistance",
    "target", "entry", "exit", "long", "short", "momentum",
    "dividend", "earnings", "revenue", "growth", "sector",
    "index", "nifty", "sensex", "rally", "correction", "crash",
    "the", "is", "are", "was", "were", "has", "have", "had",
    "this", "that", "will", "would", "could", "should",
    "good", "bad", "strong", "weak", "high", "low",
    "very", "also", "just", "only", "still", "already",
    "now", "then", "when", "where", "which", "what", "how",
    "and", "or", "but", "for", "with", "from", "into",
    "today", "yesterday", "tomorrow", "morning", "evening"
}

# Devanagari pattern
DEVANAGARI = re.compile(r'[\u0900-\u097F]')

# Tags
HINDI   = 0
ENGLISH = 1
MIXED   = 2


def tag_token(token: str) -> int:
    """
    Tag a single token as Hindi (0), English (1), or Mixed (2).
    """
    token_lower = token.lower().strip()

    # Devanagari → Hindi
    if DEVANAGARI.search(token):
        return HINDI

    # Known Hindi word → Hindi
    if token_lower in HINDI_WORDS:
        return HINDI

    # Known English word → English
    if token_lower in ENGLISH_WORDS:
        return ENGLISH

    # Numbers, punctuation → Mixed
    if token_lower.isdigit() or not token_lower.isalpha():
        return MIXED

    # Heuristic: if all uppercase and 2-6 chars → likely ticker (English)
    if token.isupper() and 2 <= len(token) <= 6:
        return ENGLISH

    # Default → Mixed (ambiguous)
    return MIXED


def tag_sequence(tokens: list) -> list:
    """
    Tag a list of tokens. Returns list of integer tags.
    Same length as input tokens.

    Example:
        tokens = ["yeh", "stock", "bahut", "strong", "hai"]
        returns → [0, 1, 0, 1, 0]
        (Hindi, English, Hindi, English, Hindi)
    """
    return [tag_token(t) for t in tokens]


def tag_text(text: str) -> tuple:
    """
    Tokenize and tag a raw text string.
    Returns (tokens, tags) tuple.

    Example:
        text = "yeh stock bahut strong hai"
        returns → (["yeh","stock","bahut","strong","hai"], [0,1,0,1,0])
    """
    tokens = str(text).lower().split()
    tags   = tag_sequence(tokens)
    return tokens, tags


def get_hindi_mask(tags: list) -> list:
    """Returns boolean mask — True where token is Hindi."""
    return [t == HINDI for t in tags]


def get_english_mask(tags: list) -> list:
    """Returns boolean mask — True where token is English."""
    return [t == ENGLISH for t in tags]


def language_ratio(text: str) -> dict:
    """
    Returns proportion of Hindi vs English tokens in a text.
    Useful for analysis and debugging.
    """
    tokens, tags = tag_text(text)
    total = len(tags) if tags else 1
    return {
        "hindi":   sum(1 for t in tags if t == HINDI)   / total,
        "english": sum(1 for t in tags if t == ENGLISH) / total,
        "mixed":   sum(1 for t in tags if t == MIXED)   / total,
        "total_tokens": total,
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sentences = [
        "yeh stock bahut strong hai buy karo",
        "market bearish ho gaya aaj loss hua bhai",
        "reliance ka profit badhega long term mein",
        "nifty crash ho gaya sab bech do exit karo",
        "portfolio green hai aaj mast returns mile",
    ]

    print("Language Tagger Test")
    print("=" * 60)
    TAG_NAMES = {0: "H", 1: "E", 2: "M"}

    for sent in test_sentences:
        tokens, tags = tag_text(sent)
        ratio = language_ratio(sent)
        print(f"\nText: {sent}")
        print(f"Tags: {' '.join([f'{t}({TAG_NAMES[tag]})' for t, tag in zip(tokens, tags)])}")
        print(f"Ratio: Hindi={ratio['hindi']:.0%}  "
              f"English={ratio['english']:.0%}  "
              f"Mixed={ratio['mixed']:.0%}")