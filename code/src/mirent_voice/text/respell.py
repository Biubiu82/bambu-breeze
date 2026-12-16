"""Text respelling layer (1/11): rewrites patterns that sea-g2p's normalizer reads wrongly (found in VieNeu's GitHub
issues #194/#199/#178/#207/#177 and in a probe of Mirent's own frontend) into plain Vietnamese words BEFORE the
frontend. Output uses only Vietnamese syllables, so the frozen frontend v2 and the trained model are untouched, and
nothing is routed to the English G2P (<en> spans made the model add extra boundaries and stretch letters, e.g. AI, DNA).
Rules are explicit and ordered; add entries to FOREIGN when a listening round finds a mis-read name."""
import re

FOREIGN = {  # lower-case key -> how a Vietnamese reader says it (plain Vietnamese syllables)
    "athens": "a ten",
    "seoul": "xê un",
    "woon": "un",
    "unesco": "u nét cô",
    "nasa": "na sa",
    "apple": "áp pồ",
    "samsung": "sam sung",
    "paris": "pa ri",
    "london": "lân đơn",
    "tokyo": "tô ky ô",
    "bitcoin": "bít coi",
}
_FOREIGN_RE = re.compile(r"(?<![\w])(" + "|".join(sorted(map(re.escape, FOREIGN), key=len, reverse=True)) + r")(?![\w])", re.I)

ABBR_PER = {"cp": "cổ phiếu", "cây": "cây", "cân": "cân", "kg": "ki lô gam", "m": "mét", "m2": "mét vuông", "tháng": "tháng",
            "năm": "năm", "ngày": "ngày", "giờ": "giờ", "người": "người", "quyển": "quyển", "cái": "cái", "con": "con"}
ROMAN = {"I": "một", "II": "hai", "III": "ba", "IV": "bốn", "V": "năm", "VI": "sáu", "VII": "bảy", "VIII": "tám", "IX": "chín", "X": "mười"}
SCALE = {"B": "tỷ", "M": "triệu", "K": "nghìn", "T": "nghìn tỷ"}

# sea-g2p's Vietnamese letter names (what it says for a consonant-only ticker such as HPG) and the two clearly wrong ones
LETTER_SEA = {"A": "a", "B": "bê", "C": "xê", "D": "đê", "E": "e", "F": "ép", "G": "gờ", "H": "hát", "I": "i", "J": "giây", "K": "ca",
              "L": "lờ", "M": "mờ", "N": "nờ", "O": "ô", "P": "phê", "Q": "qui", "R": "rờ", "S": "ét", "T": "tê", "U": "u", "V": "vê",
              "W": "vê kép", "X": "ích", "Y": "y", "Z": "dét"}
LETTER_FIX = {"P": "pê", "Q": "cu"}
# English letter names written with Vietnamese syllables, for acronyms sea-g2p would route to <en> (AI, DNA, GDP, CEO, TV, IMF)
LETTER_ENG = {"A": "ây", "B": "bi", "C": "xi", "D": "đi", "E": "i", "F": "ép", "G": "di", "H": "ết", "I": "ai", "J": "giây", "K": "cây",
              "L": "eo", "M": "em", "N": "en", "O": "âu", "P": "pi", "Q": "kiu", "R": "a", "S": "ét", "T": "ti", "U": "diu", "V": "vi",
              "W": "đấp bồ liu", "X": "ếch", "Y": "quai", "Z": "di"}

ACRONYM = {"DNA": "đi en ây", "OTP": "âu ti pi", "ATM": "ây ti em", "SMS": "ét em ét", "VIP": "vi ai pi", "KYC": "cây quai xi"}  # explicit readings the user heard wrongly in context


def _num(s):  # '1.2' / '1,2' decimal -> '1,2' so the normalizer says "phẩy"
    return s.replace(".", ",") if re.fullmatch(r"\d+\.\d{1,2}", s) else s


def _fix_acronym(m):
    tok = m.group(0)
    try:
        from mirent_voice.text.language import normalize
    except Exception:
        return tok
    out = normalize(f"Mã {tok} tăng.", "vi").strip()
    if "<en>" in out:                                                    # sea-g2p would spell it with English phones
        return " ".join(LETTER_ENG[c] for c in tok)
    plain = out.replace("<en>", "").replace("</en>", "")
    mid = plain[len("mã "):-len(" tăng.")] if plain.startswith("mã ") and plain.endswith(" tăng.") else None
    if tok in ACRONYM:
        return ACRONYM[tok]
    if mid == " ".join(LETTER_SEA[c] for c in tok) and (set(tok) & set(LETTER_FIX)):   # its own table: fix P / Q only
        return " ".join(LETTER_FIX.get(c, LETTER_SEA[c]) for c in tok)
    return tok


def respell(text: str) -> str:
    t = text
    # 1. line / sentence-initial roman numerals with a dot: "II. Kết quả" -> "hai. Kết quả"
    t = re.sub(r"(?m)(^|(?<=[.!?]\s))(I{1,3}|IV|VI{0,3}|IX|X)\.(?=\s)", lambda m: m.group(1) + ROMAN[m.group(2)] + ".", t)
    # 2. đ/<unit> : "50.000đ/cp" -> "50.000 đồng một cổ phiếu"
    t = re.sub(r"(\d+(?:[.,]\d+)*)\s*đ\s*/\s*([\wÀ-ỹ]+)", lambda m: f"{m.group(1)} đồng một {ABBR_PER.get(m.group(2).lower(), m.group(2))}", t)
    # 3. dollars: "$4567" -> "4567 đô la" ; "USD" -> "đô la Mỹ"
    t = re.sub(r"\$\s?(\d+(?:[.,]\d+)*)", r"\1 đô la", t)
    t = re.sub(r"\bUSD\b", "đô la Mỹ", t)
    t = re.sub(r"\bVND\b", "đồng", t)
    # 4. scales after a number: "1.2B" -> "1,2 tỷ"
    t = re.sub(r"(\d+(?:[.,]\d+)*)\s?([BMKT])\b", lambda m: f"{_num(m.group(1))} {SCALE[m.group(2)]}", t)
    # 5. "10Y" after number (finance tenor) -> "10 năm" ; "bps" -> "điểm cơ bản"
    t = re.sub(r"(\d+)\s?Y\b", r"\1 năm", t)
    t = re.sub(r"\bbps\b", "điểm cơ bản", t, flags=re.I)
    # 6. decimal dot before % : "5.67%" -> "5,67%"
    t = re.sub(r"(\d+)\.(\d{1,2})\s?%", r"\1,\2%", t)
    # 7. interval "[0,2]" -> "từ 0 đến 2"
    t = re.sub(r"\[\s*(\d+(?:[.,]\d+)?)\s*[,;]\s*(\d+(?:[.,]\d+)?)\s*\]", r"từ \1 đến \2", t)
    # 8. foreign names
    t = _FOREIGN_RE.sub(lambda m: FOREIGN[m.group(1).lower()], t)
    # 9. BTC: 'ban tổ chức' (or Bộ Tài chính) in general text; bitcoin only in a crypto sentence
    if re.search(r"\b(coin|ETH|crypto|tiền số|tiền mã hoá|tiền mã hóa|sàn|ví|đào|halving|bitcoin)\b", t, re.I):
        t = re.sub(r"\bBTC\b", "bít coi", t)
    # 10. other acronyms (2-5 capitals): English-spelled ones -> Vietnamese syllables; P / Q letter names fixed
    t = re.sub(r"(?<![\w])[A-Z]{2,5}(?![\w])", _fix_acronym, t)
    return t


if __name__ == "__main__":
    for s in ["Quỹ huy động 1.2B USD, trái phiếu 10Y, chênh lệch 15 bps, giá $4567.",
              "Giá 50.000đ/cp, tăng 5.67%.", "I. Mở đầu. II. Kết quả.", "thành Athens và Seoul", "[0,2] và BTC tăng",
              "Cổ phiếu HPG, FPT và VNM; về AI và DNA, GDP và CEO."]:
        print(s, "->", respell(s))
