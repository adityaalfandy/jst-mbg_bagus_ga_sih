"""
Pelabelan Ulang & Pra-pemrosesan Berbasis Teori Appraisal (Martin & White, 2005)
untuk Dataset Komentar YouTube Program Makan Bergizi Gratis (MBG).

Menghasilkan:
- dataset_mbg_siap_pakai_appraisal.csv (5 kolom kompatibel dengan pipeline BiLSTM)
- dataset_mbg_appraisal_detail.csv (dilengkapi skor Attitude, Engagement, Graduation, dan flag Sarkasme)
"""

import html
import re
import unicodedata
from pathlib import Path
import pandas as pd

# ==============================================================================
# 1. KAMUS NORMALISASI DOMAIN-SAFE (MENGHINDARI KORUPSI KATA KUNCI SEPERTI MBG)
# ==============================================================================
NORM_MAP = {
    "yg": "yang", "yng": "yang", "dgn": "dengan", "dg": "dengan", "sdg": "sedang",
    "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "gk": "tidak",
    "g": "tidak", "tdk": "tidak", "tak": "tidak", "kagak": "tidak", "nda": "tidak",
    "ndak": "tidak", "dak": "tidak", "enggak": "tidak", "enga": "tidak",
    "gda": "tidak ada", "gada": "tidak ada", "takmau": "tidak mau", "tiadak": "tidak",
    "bkn": "bukan", "blm": "belum", "blom": "belum", "jgn": "jangan", "tampa": "tanpa",
    "bgt": "banget", "bngt": "banget", "bgtt": "banget", "bamget": "banget", "sgt": "sangat",
    "tp": "tapi", "tpi": "tapi", "tspi": "tapi", "tetapi": "tapi", "taapiii": "tapi",
    "klo": "kalau", "kalo": "kalau", "klu": "kalau", "kl": "kalau", "kalok": "kalau",
    "jd": "jadi", "jdi": "jadi", "brp": "berapa", "krn": "karena", "karna": "karena", "karenea": "karena",
    "utk": "untuk", "untk": "untuk", "sm": "sama", "sy": "saya", "gw": "saya", "gua": "saya", "gue": "saya", "aku": "saya",
    "msh": "masih", "msi": "masih", "sdh": "sudah", "udh": "sudah", "udah": "sudah",
    "org": "orang", "org2": "orang orang", "dr": "dari", "drmana": "dari mana",
    "aja": "saja", "aj": "saja", "sj": "saja", "cm": "cuma", "cma": "cuma", "cmn": "cuman",
    "lbh": "lebih", "lbih": "lebih", "lebbi": "lebih", "bgs": "bagus", "bener": "benar", "bnr": "benar",
    "sbnrnya": "sebenarnya", "sebenernya": "sebenarnya", "sbnernya": "sebenarnya",
    "gmn": "bagaimana", "gmna": "bagaimana", "gimana": "bagaimana",
    "knp": "kenapa", "kpn": "kapan", "emg": "memang", "emang": "memang", "mmg": "memang",
    "bnyk": "banyak", "byk": "banyak", "bnyak": "banyak", "bayak": "banyak",
    "dpt": "dapat", "dapet": "dapat", "dspet": "dapat", "hrs": "harus", "hrus": "harus",
    "skrg": "sekarang", "skg": "sekarang", "sklh": "sekolah", "selolah": "sekolah",
    "mkn": "makan", "mknan": "makanan", "mkanan": "makanan",
    "koropsi": "korupsi", "korup": "korupsi", "kpruptor": "koruptor", "korupt": "korupsi",
    "korups": "korupsi", "kurop": "korupsi", "koruptur": "koruptor", "korupddsi": "korupsi",
    "koroptor": "koruptor", "leracunan": "keracunan", "keracun": "keracunan",
    "trmksh": "terima kasih", "terimakasih": "terima kasih", "makasih": "terima kasih",
    "trimakasih": "terima kasih", "trikasih": "terima kasih", "trim": "terima kasih",
    "trims": "terima kasih", "tengkyu": "terima kasih", "mksh": "terima kasih", "thanks": "terima kasih",
    "pinter": "pintar", "maksut": "maksud", "faham": "paham",
    "pk": "pak", "bpk": "bapak", "dlm": "dalam", "pd": "pada",
    "dn": "dan", "jg": "juga", "jga": "juga", "sampe": "sampai", "ampe": "sampai", "smpai": "sampai",
    "tsb": "tersebut", "spt": "seperti", "kya": "seperti", "kyk": "seperti", "ky": "seperti",
    "szop": "stop", "setop": "stop", "oudit": "audit", "berhsl": "berhasil",
    "mantab": "mantap", "mantep": "mantap", "mantapz": "mantap",
    "kereen": "keren", "kereennn": "keren", "kerenn": "keren",
    "joss": "jos", "juooooz": "jos", "juoz": "jos", "gaz": "gas", "gazzz": "gas",
    "setujuuuu": "setuju", "setujuh": "setuju",
    "amiiinn": "amin", "amiin": "amin", "aamiin": "amin", "lajuuuutttt": "lanjut",
    "duwit": "uang", "duit": "uang", "uwang": "uang",
    "prgr": "program", "progam": "program", "progrm": "program", "sprogramnya": "programnya",
    "prorgam": "program", "progran": "program",
    "mampa": "manfaat", "mampaat": "manfaat", "mampaatna": "manfaat",
    "bangcaatttt": "bangsat", "bangcaat": "bangsat", "bangcadz": "bangsat",
    "penghianat": "pengkhianat", "bejad": "bejat", "bejadnya": "bejat",
    "amboradol": "amburadul", "anjlok": "anjlok", "onjlok": "anjlok",
    "truskan": "teruskan", "diteruskan": "teruskan",
    "buzere": "buzzer", "buzzernya": "buzzer", "buzzernacci": "buzzer",
    "kabinit": "kabinet", "anaisa": "analisa", "analissis": "analisis",
    "trus": "terus", "trz": "terus", "shg": "sehingga", "krg": "kurang",
    "sesydah": "sesudah", "blanja": "belanja", "pedagsng": "pedagang", "pedanggang": "pedagang",
    "peruy": "perut", "kamiskinan": "kemiskinan", "keterlambatan": "terlambat",
    "slm": "selama", "ssh": "susah", "ngr": "negara", "betat": "berat",
    "beneran": "benar", "mkan": "makan", "kbr": "kabar",
    "bngkrut": "bangkrut", "tranfaran": "transparan", "transparant": "transparan",
    "t0lol": "tolol", "b0doh": "bodoh", "g0blok": "goblok",
    "banciakan": "bancakan", "resiko": "risiko", "beresiko": "berisiko",
    "qualitasnya": "kualitasnya", "kedalu": "kedaluwarsa", "berledok": "berkedok",
}


def normalize_raw(raw: str) -> str:
    t = unicodedata.normalize("NFKC", str(raw))
    t = html.unescape(t)
    t = re.sub(r"<br\s*/?>", " \n ", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    return t


def clean_and_tokenize_clauses(raw: str):
    t = normalize_raw(raw)
    alpha_chars = [c for c in t if c.isalpha()]
    caps_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
        if len(alpha_chars) >= 15
        else 0.0
    )
    excl_count = t.count("!")
    ques_count = t.count("?")

    tl = t.lower()
    tl = re.sub(r"\bmampa\s+at\b", "manfaat", tl)
    tl = re.sub(r"\bkedalu\s+warso\b", "kedaluwarsa", tl)

    n_emo_laugh = len(re.findall(r"[😂🤣🤡🙃🙄😒🤭]", tl))
    n_emo_anger = len(re.findall(r"[💀🤮🤢😡🤬💩👎]", tl))
    n_emo_pos = len(re.findall(r"[👍❤♥️🙏💯🔥👏🎉🏆👑🫶✅💪😊😁😃🤩😘🙌]", tl))
    n_emo_sad = len(re.findall(r"[😢😭💔😞😔]", tl))

    tl = re.sub(r"([😂🤣🤡🙃🙄😒🤭]+)", " emomock ", tl)
    tl = re.sub(r"([💀🤮🤢😡🤬💩👎]+)", " emoneg ", tl)
    tl = re.sub(r"([👍❤♥️🙏💯🔥👏🎉🏆👑🫶✅💪😊😁😃🤩😘🙌]+)", " emopos ", tl)
    tl = re.sub(r"([😢😭💔😞😔]+)", " emosad ", tl)

    tl = re.sub(r"[.!?\n;]+", " CLAUSE_END ", tl)
    tl = re.sub(r"[,:]+", " COMMA_SEP ", tl)
    tl = re.sub(r"[-+]?[0-9]+(?:[.,][0-9]+)?", " ", tl)
    tl = re.sub(r"[^\w\s]", " ", tl)

    bilstm_tokens = []
    clause_tokens = []
    cur_clause = []

    for w in tl.split():
        if w == "CLAUSE_END":
            if cur_clause:
                clause_tokens.append(cur_clause)
                cur_clause = []
            continue
        if w == "COMMA_SEP":
            cur_clause.append(",")
            continue
        if w in ("emomock", "emoneg", "emopos", "emosad"):
            bilstm_tokens.append(w)
            continue
        if w in NORM_MAP:
            w_norm = NORM_MAP[w]
        else:
            w_red = re.sub(r"(.)\1{2,}", r"\1", w)
            w_norm = NORM_MAP.get(w_red, w_red)
        for subw in w_norm.split():
            bilstm_tokens.append(subw)
            cur_clause.append(subw)

    if cur_clause:
        clause_tokens.append(cur_clause)

    return " ".join(bilstm_tokens), clause_tokens, {
        "n_emo_laugh": n_emo_laugh,
        "n_emo_anger": n_emo_anger,
        "n_emo_pos": n_emo_pos,
        "n_emo_sad": n_emo_sad,
        "caps_ratio": caps_ratio,
        "excl_count": excl_count,
        "ques_count": ques_count,
    }


# ==============================================================================
# 2. LEKSIKON TEORI APPRAISAL (ATTITUDE: AFFECT, JUDGEMENT, APPRECIATION)
# ==============================================================================
AFFECT_POS = {
    "setuju": 2.5, "sepakat": 2.5, "dukung": 2.5, "senang": 2.0, "bahagia": 2.0,
    "syukur": 2.2, "alhamdulillah": 2.2, "salut": 2.2, "bangga": 2.2, "suka": 1.8,
    "cinta": 1.8, "harap": 0.6, "optimis": 2.0, "semangat": 1.8, "terbantu": 2.5,
    "membantu": 2.2, "puas": 2.0, "lega": 1.8, "ridho": 1.5, "berkah": 1.8,
    "amin": 1.2, "support": 2.2, "matursuwun": 2.0, "bravo": 2.2,
}
AFFECT_NEG = {
    "kecewa": -2.5, "marah": -2.5, "sedih": -2.0, "takut": -2.0, "khawatir": -2.0,
    "muak": -3.0, "jijik": -3.0, "benci": -2.8, "mual": -2.8, "sengsara": -3.0,
    "derita": -2.8, "miris": -2.5, "prihatin": -2.0, "geram": -2.8, "resah": -2.2,
    "sesal": -2.2, "nyesel": -2.2, "kapok": -2.5, "jerit": -2.5, "kasihan": -1.8,
    "malu": -2.0, "frustrasi": -2.5, "stres": -2.2, "ngeri": -2.4, "cemas": -2.0,
    "susah": -1.6, "lapar": -1.4, "merana": -2.5, "sakit": -1.8, "terlantar": -2.0,
    "korban": -2.2, "nyesek": -2.5, "pusing": -1.5, "bingung": -1.2, "gedeg": -2.5,
    "tindas": -2.8, "tertindas": -3.0,
}

JUDGEMENT_POS = {
    "jujur": 2.2, "amanah": 2.5, "transparan": 2.0, "tegas": 1.6, "adil": 2.0,
    "objektif": 2.0, "obyektif": 2.0, "cerdas": 2.0, "pintar": 1.8, "jenius": 2.0,
    "bijak": 2.0, "berani": 1.8, "tulus": 2.0, "ikhlas": 2.0, "peduli": 2.0,
    "profesional": 2.0, "kompeten": 2.0, "waras": 1.8, "panutan": 2.2, "idola": 2.2,
    "hebat": 2.0, "keren": 2.2, "mantap": 2.2, "terbaik": 2.4, "top": 2.0,
    "super": 2.0, "cerah": 1.8, "edukasi": 1.4, "cermat": 2.0, "jos": 2.2,
    "tajam": 1.8, "komprehensif": 2.0, "realistis": 1.6, "bersih": 1.8,
    "nice": 2.0, "best": 2.2,
}
JUDGEMENT_NEG = {
    "korupsi": -3.4, "koruptor": -3.4, "koruptif": -3.2, "maling": -3.5, "rampok": -3.5,
    "tikus": -3.0, "suap": -3.2, "sogok": -3.0, "markup": -3.0, "bancakan": -3.2,
    "serakah": -3.0, "rakus": -3.0, "licik": -3.0, "penjilat": -3.5, "jilat": -2.8,
    "buzzer": -3.2, "termul": -3.0, "fufufafa": -2.8, "bohong": -3.0, "ngibul": -3.0,
    "tipu": -3.0, "omon": -2.8, "pencitraan": -2.8, "manipulasi": -3.0,
    "kongkalikong": -3.2, "galikong": -3.2, "mafia": -3.2, "oligarki": -2.8,
    "dzolim": -3.2, "zalim": -3.2, "biadab": -3.5, "munafik": -3.2, "pengecut": -3.2,
    "khianat": -3.5, "brengsek": -3.2, "bangsat": -3.5, "bejat": -3.5,
    "jahanam": -3.5, "setan": -3.2, "iblis": -3.2, "garong": -3.5, "kacung": -3.2,
    "curang": -3.0, "tilep": -3.0, "nilep": -3.0, "pungli": -3.0, "politisasi": -3.0,
    "congor": -3.2, "rezim": -1.8, "bodoh": -2.8, "bego": -2.8, "tolol": -3.0,
    "dungu": -3.0, "goblok": -3.0, "ngawur": -2.8, "amburadul": -3.0, "bobrok": -3.2,
    "kacau": -2.8, "parah": -2.5, "blunder": -2.8, "becus": -2.2, "dangkal": -2.4,
    "pecat": -2.5, "penjara": -2.0, "lengser": -3.2, "turunkan": -2.8,
    "kecolongan": -2.0, "pembiaran": -2.5, "lemah": -2.0, "busuk": -3.0,
    "nakal": -2.2, "cuan": -1.8, "nyebokin": -3.2, "plengar": -2.5, "plenger": -2.5,
    "plonga": -2.5, "plongo": -2.5, "manula": -2.0, "ngedabrus": -3.0, "ngotot": -2.2,
    "tamak": -3.0, "asbun": -2.5, "keledai": -2.6, "hura": -2.5, "egois": -2.5,
    "arogan": -2.6, "nepotisme": -3.0, "kroni": -2.8, "perampasan": -0.8,
    "jahat": -3.0, "kejahatan": -3.2, "pengemis": -2.6, "manja": -2.0,
    "seenaknya": -2.6, "seenak": -2.4, "konflik": -2.2, "downgrade": -2.4,
    "jatah": -2.0, "motong": -2.4, "potong": -1.6,
}

APPRECIATION_POS = {
    "bagus": 2.2, "baik": 1.8, "manfaat": 2.4, "bergizi": 2.0, "sehat": 1.8,
    "layak": 2.0, "bermutu": 2.2, "mutu": 1.4, "berkualitas": 2.2, "mulia": 2.4,
    "berhasil": 2.2, "sukses": 2.2, "solusi": 1.8, "sejahtera": 2.4, "maju": 1.8,
    "sempurna": 2.4, "lanjutkan": 2.2, "pertahankan": 2.2, "tepat": 1.6,
    "efektif": 2.0, "positif": 2.0, "cocok": 1.8, "enak": 2.0, "makmur": 2.2,
    "wawasan": 1.5, "stabil": 1.8, "clear": 1.8, "terperinci": 1.6, "real": 1.2,
    "produktif": 1.8, "penting": 1.4, "benar": 1.2,
}
APPRECIATION_NEG = {
    "racun": -3.4, "basi": -3.0, "ulat": -2.8, "belatung": -3.0, "bau": -2.4,
    "hambar": -2.2, "kotor": -2.5, "mubazir": -3.0, "buang": -2.2, "boros": -2.8,
    "boncos": -3.0, "utang": -2.2, "hutang": -2.2, "beban": -2.4, "krisis": -2.6,
    "rugi": -2.6, "bahaya": -2.6, "cacat": -3.0, "gagal": -3.0, "percuma": -2.8,
    "bubarkan": -3.5, "bubarin": -3.5, "bubar": -3.0, "stop": -3.0, "tutup": -3.0,
    "hentikan": -3.2, "hapus": -3.2, "batalkan": -3.2, "tolak": -3.0, "ancam": -2.5,
    "bengkak": -2.2, "bocor": -2.6, "rusak": -2.8, "hancur": -3.0, "anjlok": -2.4,
    "konyol": -2.8, "tai": -3.2, "sampah": -3.0, "monopoli": -2.4, "pengangguran": -2.2,
    "muntah": -3.0, "diare": -3.0, "ugd": -2.8, "meninggal": -3.2, "miskinkan": -2.5,
    "gaduh": -2.4, "pangkas": -2.2, "mahal": -1.8, "inflasi": -2.4, "langka": -2.2,
    "provokasi": -2.0, "kadaluarsa": -3.0, "kedaluwarsa": -3.0, "buncit": -2.5,
    "hoaks": -3.0, "hoax": -3.0, "sengap": -2.0, "menyenapakan": -3.0,
    "bobrok": -3.2, "mudarat": -2.8, "bangkrut": -3.0, "melonjak": -2.0,
    "jelek": -2.6, "buruk": -2.6, "aneh": -1.8, "risiko": -2.2, "berisiko": -2.4,
    "paksa": -2.2, "dipaksakan": -2.6, "terlambat": -2.0, "revolusi": -2.4,
    "carut": -2.6, "marut": -2.6, "mangkrak": -2.8, "mandek": -2.5,
}

ALL_ROOTS = {}
for d, typ in [
    (AFFECT_POS, "AFF"), (AFFECT_NEG, "AFF"),
    (JUDGEMENT_POS, "JUD"), (JUDGEMENT_NEG, "JUD"),
    (APPRECIATION_POS, "APP"), (APPRECIATION_NEG, "APP"),
]:
    for k, v in d.items():
        ALL_ROOTS[k] = (v, typ)


def lookup_root(tok: str):
    if tok in ALL_ROOTS:
        return ALL_ROOTS[tok]
    cand = tok
    for suf in ["nya", "lah", "kah", "pun", "kan", "an", "in", "i"]:
        if len(cand) > len(suf) + 3 and cand.endswith(suf):
            s = cand[:-len(suf)]
            if s in ALL_ROOTS:
                return ALL_ROOTS[s]
            for suf2 in ["nya", "kan", "an", "in"]:
                if len(s) > len(suf2) + 3 and s.endswith(suf2):
                    s2 = s[:-len(suf2)]
                    if s2 in ALL_ROOTS:
                        return ALL_ROOTS[s2]
    for pref in ["di", "me", "mem", "men", "meng", "meny", "ber", "ke", "pe", "pem", "pen", "peng", "ter"]:
        if len(tok) > len(pref) + 3 and tok.startswith(pref):
            p = tok[len(pref):]
            if p in ALL_ROOTS:
                return ALL_ROOTS[p]
            for suf in ["nya", "kan", "an", "in", "i"]:
                if len(p) > len(suf) + 3 and p.endswith(suf):
                    ps = p[:-len(suf)]
                    if ps in ALL_ROOTS:
                        return ALL_ROOTS[ps]
    return None


NEGATIONS = {"tidak", "bukan", "belum", "jangan", "tanpa", "nihil", "anti", "mustahil", "kurang"}
COUNTERS = {"tapi", "namun", "padahal", "sedangkan", "walaupun", "meskipun", "walau", "meski", "kendati", "sayangnya", "faktanya", "kenyataannya", "realitanya", "malah", "justru", "kecuali"}
INTENSIFIERS = {"sangat", "banget", "sekali", "terlalu", "parah", "betul", "paling", "sungguh"}
DIMINISHERS = {"doang", "cuma", "cuman", "katanya", "konon", "berkedok", "pura"}

MULTIWORD = [
    (r"\bbelum lagi\b", 0.0, "ADDITIVE"),
    (r"\bmiskin dan kekurangan\b|\byang kekurangan\b|\borang kekurangan\b", 0.0, "NEUTRAL_DESC"),
    (r"\bsebaik apapun\b|\bsebagus apapun\b|\bsebaik baiknya\b", -0.5, "CONCESSIVE"),
    (r"\bterima kasih\b", 2.4, "AFF"),
    (r"\bluar biasa\b", 2.4, "JUD"),
    (r"\bthe best\b|\bmasuk penjelasannya\b|\bmasukan yang bagus\b|\bgas bang\b", 2.2, "JUD"),
    (r"\bsudah benar\b|\btujuan yang benar\b|\bcara kritik yang benar\b|\bdi lanjut\b|\blanjut kan\b|\bdilanjutkan\b", 2.2, "APP"),
    (r"\bsalah sasaran\b", -3.0, "APP"),
    (r"\btidak tepat sasaran\b", -3.0, "APP"),
    (r"\btepat sasaran\b", 2.2, "APP"),
    (r"\bgagal paham\s+(?:dimana|di\s*mana)\s+tidak\s+bermanfaat\w*\b", 2.8, "APP"),
    (r"\btidak bermanfaat\w*\b", -3.0, "APP"),
    (r"\btidak bermutu\b", -3.0, "APP"),
    (r"\btidak layak\b|\btidak siap\b", -3.0, "APP"),
    (r"\btidak enak\b", -2.5, "APP"),
    (r"\btidak percaya\b", -2.8, "AFF"),
    (r"\btidak setuju\b", -2.8, "AFF"),
    (r"\btidak butuh\b", -2.8, "AFF"),
    (r"\btidak mau\b", -2.4, "AFF"),
    (r"\btidak boleh\b|\btidak punya kontrol\b", -2.4, "JUD"),
    (r"\bbeda jauh\b", -2.2, "APP"),
    (r"\bbisnisnya para pejabat\b|\bbisnis nya para pejabat\b", -3.0, "JUD"),
    (r"\bmendukung\s+korupsi\b", -4.0, "JUD"),
    (r"\btidak ada makanan yang basi\b|\btidak ada yang basi\b|\b(?:tidak|bukan)\s+ada\s+korupsi\b|\bbebas korupsi\b|\bminim penyelewengan\b", 2.4, "JUD"),
    (r"\btidak ada hambatan\b", 1.8, "APP"),
    (r"\btidak ada tersangka\b|\btidak dijadikan tersangka\b", -2.8, "JUD"),
    (r"\btidak mudah diprovokasi\b|\btidak mudah di provokasi\b", 1.8, "APP"),
    (r"\btidak cuma asal\b", 1.8, "JUD"),
    (r"\b(?:berantas|basmi|lawan|tangkap|tindak|awasi)\b[^,]{0,30}\b(?:korupsi|koruptor)\b", 0.5, "PREVENTIVE"),
    (r"\bbiar\s*koruptor tidak\b|\bagar\s+(?:tidak|jangan)\s+(?:di\s*)?korupsi\b|\basalkan\s+jangan\s+(?:di\s*)?korupsi\b|\basal\s+jangan\s+(?:di\s*)?korupsi\b|\bjangan\s+(?:sampai\s+)?(?:di\s*)?korupsi\b|\bkalau\s+tidak\s+(?:di\s*)?korupsi\b", 0.5, "PREVENTIVE"),
    (r"\b(?:kalau|jika|setelah|saat)\s+mbg\s+(?:di\s*)?(?:hentikan|stop)\b.*?\banjlok\b", 2.5, "PRO_GUARD"),
    (r"\b(?:kalau|jika)\s+mbg\s+(?:di\s*)?(?:hentikan|stop|tutup|bubarkan)\b|\bjangan\s+(?:malah\s+)?(?:disuruh\s+)?(?:di\s*)?(?:hentikan|stop|tutup|bubarkan)\b|\bbukan\s+(?:di\s*)?stop\b|\b(?:wajib|harus)\s+dipertahankan\b", 2.4, "PRO_GUARD"),
    (r"\bdaripada mbg\b", -2.5, "APP"),
    (r"\bbagi bagi\s+(?:uang|proyek|anggaran)\b", -3.0, "JUD"),
    (r"\bgagal paham\b", -1.0, "AFF"),
    (r"\bmasuk akal\b", 2.0, "APP"),
    (r"\bcacat hukum\b", -3.2, "APP"),
    (r"\bomong kosong\b", -3.2, "JUD"),
    (r"\basal asalan\b|\basal bapak senang\b|\basalkan bapak senang\b", -3.0, "JUD"),
    (r"\bmakan beracun\b", -3.6, "APP"),
    (r"\bkorupsi berjamaah\b|\bkejahatan berjamaah\b|\bsarang korupsi\b|\bladang korupsi\b|\blahan korupsi\b|\bajang bancakan\b|\bproyek korupsi\b", -3.8, "JUD"),
    (r"\bhukum mati\b", -0.8, "JUD"),
    (r"\bmembela ibu pertiwi\b|\bmembela rakyat\b|\bpro rakyat\b", 2.2, "JUD"),
    (r"\bsuper mantap\b|\bsangat setuju\b|\bsangat baik\b|\bsangat bagus\b|\bsangat membantu\b|\bsangat membutuhkan\b|\bsangat mendukung\b", 3.2, "AFF"),
    (r"\bkurang efektif\b|\bkurang manfaat\w*\b|\bkurang tepat\b|\bkurang gizi\b|\bkurang layak\b|\bkurang pengawasan\b", -2.4, "APP"),
    (r"\bturun drastis\b", -2.6, "APP"),
    (r"\bretorika tak seindah realita\b|\bteori doang\b|\bcuma teori\b", -3.4, "SARC"),
    (r"\bsangu (?:di )?akherat\b|\bsangu (?:di )?akhirat\b", -3.4, "SARC"),
    (r"\bsim salabim\b|\babrakadabra\b", -3.0, "SARC"),
    (r"\btata kelola\s*(?:nya)?\s*(?:yg|yang)?\s*(?:harus|perlu|wajib)?\s*(?:di\s*)?perbaiki\b|\bpengawasan\s*(?:lebih)?\s*ketat\b", -0.2, "CONSTRUCTIVE"),
    (r"\bmbg yes\b", 2.5, "APP"),
    (r"\bbem ugm tio\b", -4.0, "ANTI_MBG_REF"),
    (r"\bharga\s+(?:bahan\s+)?(?:pangan|beras|pokok)\s+(?:naik|melonjak)\b", -2.0, "APP"),
    (r"\bmental miskin\b", -2.8, "JUD"),
]

SARCASM_CLAUSE_PATTERNS = [
    r"\bsiapa bilang\b.*\bdoang\b",
    r"\bretorika\b.*\brealita\b",
    r"\b(?:di|negeri)\s*(?:konoha|wakanda)\b|\bkonoha\b|\bwakanda\b",
    r"\bsangu (?:di )?akherat\b|\bsangu (?:di )?akhirat\b",
    r"\basalkan bapak senang\b|\basal bapak senang\b|\bsim salabim\b",
    r"\b(?:mantap|bagus|hebat|keren|mulia|asik|sukses|lanjutkan)\b[^,]{0,60}\b(?:korupsi|koruptor|maling|racun|keracunan|basi|tikus|boncos|bangkrut|sengsara|nyebokin|penjilat|buzzer|congor|bohong)\b",
    r"\borang pintar\b.*\bsengsara\b",
    r"\btutup saja\b.*\bbagus\b|\bbubarkan\b.*\bbagus\b",
    r"\bteori doang\b|\bjanji doang\b|\bomon\b|\bkoar koar doang\b",
    r"\btop up diamond\b|\bcivic turbo\b|\btahu bulat\b",
    r"\bcongornya rezim\b|\bmasuk kabinet\b|\bundang ke istana\b|\bdipanggil ke istana\b",
    r"\bberkedok\s+gizi\b|\bmaksiat berkedok\b|\bproyek maling\b",
    r"\bselamat menikmati\b.*\b(?:racun|utang|hutang|korupsi|sengsara)\b",
    r"\byang bergizi hanya\b",
    r"\bkenapa sih ngotot\b",
    r"\bmenyerap tenaga kerja\b.*\bsengsara\b",
]

PREVENTIVE_SCRUB = re.compile(
    r"\b(?:tidak ada|bebas|berantas|basmi|lawan|tangkap|tindak|hukum|awasi|jangan(?:\s+sampai)?|agar\s+tidak|biar\s+(?:koruptor\s+)?tidak)\b[^,]{0,35}\b(?:korupsi|koruptor|basi|racun|keracunan|buang)\b"
)


def analyze_appraisal(raw: str) -> dict:
    clean_bilstm, clauses, meta = clean_and_tokenize_clauses(raw)
    text_no_emo = re.sub(r"\b(emomock|emoneg|emopos|emosad)\b", " ", clean_bilstm)
    text_no_emo = re.sub(r"\s+", " ", text_no_emo).strip()

    if re.search(r"\bbagaimana pendapat kamu\b.*\bkomentar\b", text_no_emo):
        return {
            "text_clean": clean_bilstm, "appraisal_score": 0.0, "is_sarcasm": False,
            "has_deny": False, "has_counter": False, "has_graduation": False,
            "affect_score": 0.0, "judgement_score": 0.0, "appreciation_score": 0.0,
            "label": 0, "label_encoded": 1,
        }

    sarc_hits = []
    subsys = {"AFF": 0.0, "JUD": 0.0, "APP": 0.0}
    has_deny = False
    has_counter = False
    has_grad = False
    has_pro_guard = False
    total_score = 0.0

    for cl in clauses:
        cl_str = " ".join(cl)
        cl_str_split = re.sub(r"\bjangan\s+malah\b", "jangan_malah", cl_str)
        parts = re.split(
            r"\b(tapi|namun|padahal|sedangkan|walaupun|meskipun|walau|meski|kendati|sayangnya|faktanya|kenyataannya|realitanya|malah|justru|kecuali)\b",
            cl_str_split,
        )
        after_counter = False
        if len(parts) > 1:
            has_counter = True
        for part in parts:
            part = part.replace("jangan_malah", "jangan malah").strip()
            if not part:
                continue
            if part in COUNTERS:
                after_counter = True
                continue

            part_for_sarc = PREVENTIVE_SCRUB.sub(" ", part)
            for pat in SARCASM_CLAUSE_PATTERNS:
                if re.search(pat, part_for_sarc):
                    sarc_hits.append(pat)

            p_score = 0.0
            p_tmp = part
            for pat, val, typ in MULTIWORD:
                ms = list(re.finditer(pat, p_tmp))
                if ms:
                    p_score += val * len(ms)
                    if typ in subsys:
                        subsys[typ] += val * len(ms)
                    if typ == "SARC":
                        sarc_hits.append(pat)
                    if typ == "PRO_GUARD":
                        has_pro_guard = True
                    p_tmp = re.sub(pat, " , ", p_tmp)

            toks = p_tmp.split()
            for idx, tok in enumerate(toks):
                if tok == ",":
                    continue
                if tok in NEGATIONS:
                    has_deny = True
                if tok in INTENSIFIERS or tok in DIMINISHERS:
                    has_grad = True
                res_root = lookup_root(tok)
                if res_root is not None:
                    val, typ = res_root
                    neg_count = 0
                    for b in range(idx - 1, max(-1, idx - 4), -1):
                        btok = toks[b]
                        if btok in (",", "yang"):
                            break
                        if btok in NEGATIONS:
                            neg_count += 1
                    if neg_count % 2 == 1:
                        if val > 0:
                            val = -0.9 * val
                        else:
                            val = -0.5 * val
                    local_win = [
                        toks[k]
                        for k in range(max(0, idx - 2), min(len(toks), idx + 2))
                        if toks[k] != ","
                    ]
                    if any(iw in INTENSIFIERS for iw in local_win):
                        val *= 1.25
                    p_score += val
                    subsys[typ] += val

            if any(d in toks for d in ["doang", "katanya", "konon", "berkedok"]):
                has_grad = True
                p_score -= 1.8

            w_clause = 1.55 if after_counter else (0.75 if len(parts) > 1 else 1.0)
            total_score += p_score * w_clause

    for pat in [r"\borang pintar\b.*\bsengsara\b", r"\bretorika\b.*\brealita\b"]:
        if re.search(pat, text_no_emo):
            sarc_hits.append(pat)

    pol_mbg = bool(
        re.search(
            r"\b(mbg|prabowo|gibran|presiden|pemerintah|menteri|jokowi|kabinet|istana|apbn|korupsi|koruptor|maling|buzzer|utang|hutang|porsi|rb|ribu|tahu|gizi|anak|rakyat|prof|gema|demo|mahasewa|mahasiswa|sppg|bgn)\b",
            text_no_emo,
        )
    )
    warm_praise = bool(
        re.search(
            r"\b(terima kasih|salut|semoga|sehat selalu|objektif|obyektif|mencerdaskan|panutan|idola|cintai|pertahankan)\b",
            text_no_emo,
        )
    )

    if meta["n_emo_laugh"] > 0:
        if total_score >= 0 and pol_mbg and not (warm_praise or meta["n_emo_pos"] >= 2):
            sarc_hits.append("EMO_MOCK_IRONY")
            total_score = -abs(total_score) - 2.2
        elif total_score < 0:
            total_score -= 1.2

    if meta["n_emo_anger"] > 0:
        if has_pro_guard and total_score > 1.5:
            pass
        else:
            total_score -= 2.0 * min(meta["n_emo_anger"], 2)

    if meta["n_emo_sad"] > 0:
        total_score -= 1.2

    if meta["n_emo_pos"] > 0 and not sarc_hits and meta["n_emo_anger"] == 0:
        if total_score >= -0.4:
            total_score += 1.3

    if meta["caps_ratio"] >= 0.6 or meta["excl_count"] >= 2:
        has_grad = True
        if total_score < 0:
            total_score *= 1.2
        elif total_score > 0 and not sarc_hits:
            total_score *= 1.15

    is_sarcasm = len(sarc_hits) > 0
    if is_sarcasm and total_score > -1.2:
        total_score = -abs(total_score) - 2.4

    if is_sarcasm or total_score <= -1.0:
        lbl = -1
    elif total_score >= 1.1:
        lbl = 1
    else:
        lbl = 0

    return {
        "text_clean": clean_bilstm,
        "appraisal_score": round(total_score, 3),
        "affect_score": round(subsys["AFF"], 2),
        "judgement_score": round(subsys["JUD"], 2),
        "appreciation_score": round(subsys["APP"], 2),
        "has_deny": has_deny,
        "has_counter": has_counter,
        "has_graduation": has_grad,
        "is_sarcasm": is_sarcasm,
        "label": lbl,
        "label_encoded": {-1: 0, 0: 1, 1: 2}[lbl],
    }


def main():
    ws = Path(r"d:\Kuliah\Semester 5\JST\MBG Bagus Ga Sih (2)\MBG Bagus Ga Sih")
    df_orig = pd.read_csv(ws / "dataset_mbg_siap_pakai.csv")

    res = df_orig["comment"].apply(analyze_appraisal).apply(pd.Series)

    # Simpan file detail untuk audit & analisis laporan
    df_detail = pd.concat(
        [
            df_orig[["comment_id", "comment", "label", "label_encoded"]].rename(
                columns={"label": "old_label", "label_encoded": "old_label_encoded"}
            ),
            res,
        ],
        axis=1,
    )
    # Hapus komentar yang hanya berisi tautan/timestamp tanpa token teks setelah pra-pemrosesan
    df_detail = df_detail[df_detail["text_clean"].fillna("").str.strip() != ""].reset_index(drop=True)
    df_detail.to_csv(ws / "dataset_mbg_appraisal_detail.csv", index=False)

    # Simpan file 5 kolom kompatibel langsung dengan pipeline BiLSTM
    df_siap = df_detail[["comment_id", "comment", "text_clean", "label", "label_encoded"]]
    df_siap.to_csv(ws / "dataset_mbg_siap_pakai_appraisal.csv", index=False)

    print("Total rows:", len(df_siap), "(dropped empty:", len(df_orig) - len(df_siap), ")")
    print("Old label dist:", df_detail["old_label"].value_counts().to_dict())
    print("New label dist:", df_detail["label"].value_counts().to_dict())
    print("New label_encoded dist:", df_detail["label_encoded"].value_counts().to_dict())
    print("Sarcasm detected:", int(df_detail["is_sarcasm"].sum()))
    print("Empty text_clean:", int((df_siap["text_clean"].str.strip() == "").sum()))
    print("\nCross-tab Old vs New:")
    print(pd.crosstab(df_detail["old_label"], df_detail["label"], margins=True))


if __name__ == "__main__":
    main()
