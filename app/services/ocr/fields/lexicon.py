"""Comparing a requested field name with a label the way a reader would.

`tempat_lahir`, `Place of Birth`, `Tempat/Tgl Lahir` and `TTL` are one idea, written four ways,
and the last two are *combined* labels that cover two fields at once. This module turns each
phrase into tokens with a concept (synonym group) behind them and scores two phrases with a
weighted Dice coefficient: twice the weight they share, over the weight of both.

It is a vocabulary of common form words in Indonesian and English - general enough to be
domain-agnostic, small enough to read - and it is only one of the two things that rank a
label. A word it does not know still matches itself, a misread letter still matches (one edit
in a word of five letters or more), and the local embedding model in `semantic.py` covers what
neither can.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

GROUPS: tuple[tuple[str, ...], ...] = (
    ("nama", "name", "nm"),
    ("tempat", "place", "tmp", "tmpt"),
    ("tanggal", "tgl", "date"),
    ("lahir", "kelahiran", "birth", "born"),
    ("umur", "usia", "age"),
    ("alamat", "address", "addr"),
    ("nomor", "no", "num", "number", "nr", "nmr", "nomer"),
    (
        "telepon",
        "telp",
        "tel",
        "phone",
        "telephone",
        "hp",
        "handphone",
        "ponsel",
        "mobile",
        "whatsapp",
        "wa",
        "faks",
        "fax",
    ),  # fmt: skip
    ("email", "surel", "mail"),
    ("jumlah", "qty", "quantity", "kuantitas", "kuantiti", "jml", "banyaknya"),
    ("total", "jumlah", "jml"),
    ("harga", "price", "tarif", "hrg"),
    ("satuan", "unit", "uom"),
    ("pajak", "tax", "ppn", "vat"),
    ("diskon", "discount", "potongan"),
    ("pemasok", "supplier", "vendor", "penjual", "seller"),
    ("pelanggan", "customer", "pembeli", "buyer", "client", "klien", "konsumen"),
    ("pekerjaan", "occupation", "job", "profesi", "profession"),
    ("kelamin", "gender", "sex"),
    ("agama", "religion"),
    ("perkawinan", "marital", "kawin"),
    ("kewarganegaraan", "nationality", "citizenship"),
    ("berlaku", "valid", "validity", "expiry", "expire", "expiration", "kadaluarsa", "kedaluwarsa"),
    ("produk", "product", "barang", "item", "goods"),
    ("deskripsi", "description", "uraian", "keterangan"),
    ("faktur", "invoice"),
    ("tagihan", "bill", "billing"),
    ("perusahaan", "company", "firm", "instansi", "organisasi", "organization"),
    ("jabatan", "position", "title", "role"),
    ("pendidikan", "education"),
    ("institusi", "institution", "universitas", "university", "sekolah", "school", "kampus"),
    ("tahun", "year", "thn"),
    ("bulan", "month", "bln"),
    ("hari", "day"),
    ("dari", "from"),
    ("kepada", "to", "yth"),
    ("jenis", "type", "kind", "tipe"),
    ("kode", "code"),
    ("penandatangan", "signer", "signatory"),
    ("penerima", "recipient", "receiver", "consignee", "to"),
    ("pengirim", "sender", "shipper", "consignor", "from"),
    ("pengiriman", "delivery", "shipping", "shipment"),
    ("pembayaran", "payment"),
    ("pesanan", "order"),
    ("batch", "lot"),
    ("berat", "weight"),
    ("panjang", "length"),
    ("lebar", "width"),
    ("tinggi", "height"),
    ("mulai", "start", "begin", "from", "awal"),
    ("selesai", "end", "finish", "to", "until", "sampai", "hingga", "akhir"),
    ("kota", "city"),
    ("provinsi", "province"),
    ("negara", "country"),
    ("kodepos", "postal", "zip", "postcode"),
    ("catatan", "note", "notes", "memo"),
    ("serial", "seri"),
    ("merk", "brand", "merek", "make"),
    ("hasil", "result"),
    ("tujuan", "purpose", "destination"),
    ("periode", "period"),
)
#: One written form that stands for several words.
EXPANSIONS: dict[str, tuple[str, ...]] = {
    "ttl": ("tempat", "tanggal", "lahir"),
    "dob": ("tanggal", "lahir"),
}
STOPWORDS = frozenset(
    [
        "yang",
        "dan",
        "atau",
        "and",
        "or",
        "of",
        "the",
        "a",
        "an",
        "di",
        "pada",
        "in",
        "on",
        "at",
        "untuk",
        "for",
        "dengan",
        "with",
        "by",
        "is",
        "adalah",
    ]
)
#: Words that qualify a name without changing what it names ("Nama Lengkap" is "Nama").
MODIFIERS = frozenset({"lengkap", "full", "complete", "resmi", "official"})
MODIFIER_WEIGHT = 0.3
FUZZY_MIN_LENGTH = 5

_CONCEPTS: dict[str, tuple[str, ...]] = {}
_MEMBERS: dict[str, tuple[str, ...]] = {}
for _group in GROUPS:
    for _word in _group:
        _CONCEPTS[_word] = (*_CONCEPTS.get(_word, ()), _group[0])
        _MEMBERS[_group[0]] = _group

_PREPARE = (
    (re.compile(r"sub[\s\-_]+total", re.I), "subtotal"),
    (re.compile(r"e[\s\-]+mail", re.I), "email"),
    # `Service 5%`, `PB1 (10%)`: a rate is what the charge is computed at, not part of its name.
    (re.compile(r"\(?\s*\d+(?:[.,]\d+)?\s*%\s*\)?"), " "),
)
#: `Company / Instansi`: one label said in two languages. A slash set apart by spaces; a slash
#: between words (`Tempat/Tgl Lahir`) is a combined label and is not cut here.
_ALTERNATIVES = re.compile(r"\s+/\s+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Token:
    text: str
    #: Synonym groups the word belongs to (usually one). Two tokens match if these overlap.
    concepts: tuple[str, ...]
    weight: float = 1.0

    @property
    def words(self) -> set[str]:
        out = {self.text}
        for concept in self.concepts:
            out.update(_MEMBERS.get(concept, ()))

        return out


def _plain(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def phrase_tokens(phrase: str) -> list[Token]:
    """Tokens of a field name or label: split at `_`, camelCase, punctuation; fillers dropped."""
    text = _plain(phrase)
    for pattern, replacement in _PREPARE:
        text = pattern.sub(replacement, text)
    text = _CAMEL.sub(" ", text)

    tokens: list[Token] = []
    for word in _WORD.findall(text.casefold()):
        if word in STOPWORDS:
            continue
        for part in EXPANSIONS.get(word, (word,)):
            weight = MODIFIER_WEIGHT if part in MODIFIERS else 1.0
            tokens.append(Token(part, _CONCEPTS.get(part, (part,)), weight))

    return tokens


def _edit_ok(a: str, b: str) -> bool:
    if a == b:
        return True
    if min(len(a), len(b)) < FUZZY_MIN_LENGTH:
        return False
    limit = 1 if max(len(a), len(b)) < 8 else 2
    if abs(len(a) - len(b)) > limit:
        return False

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current

    return previous[-1] <= limit


def _match(a: Token, b: Token) -> bool:
    if set(a.concepts) & set(b.concepts):
        return True

    return any(_edit_ok(word, b.text) for word in a.words)


def _pairs(field: list[Token], label: list[Token]) -> tuple[float, float]:
    """Weight of the field's tokens, and of the label's, that found a partner."""
    used: set[int] = set()
    field_weight = label_weight = 0.0

    for token in field:
        for position, other in enumerate(label):
            if position not in used and _match(token, other):
                used.add(position)
                field_weight += token.weight
                label_weight += other.weight
                break

    return field_weight, label_weight


def is_telephone_field(field_name: str) -> bool:
    """Is the field named for a telephone number: `phone`, `no_hp`, `receiver_phone`, `whatsapp`?"""
    return any("telepon" in token.concepts for token in phrase_tokens(field_name.replace("_", " ")))


def alternatives(label_text: str) -> list[str]:
    """The label as written, and each half of it if it is one label in two languages."""
    parts = [p.strip() for p in _ALTERNATIVES.split(label_text) if p.strip()]

    return [label_text, *parts] if len(parts) > 1 else [label_text]


def _similarity(field_phrase: str, label_text: str) -> float:
    field, label = phrase_tokens(field_phrase), phrase_tokens(label_text)
    if not field or not label:
        return 0.0

    shared_field, shared_label = _pairs(field, label)
    total = sum(t.weight for t in field) + sum(t.weight for t in label)

    return (shared_field + shared_label) / total


def similarity(field_phrase: str, label_text: str) -> float:
    return max(_similarity(field_phrase, alt) for alt in alternatives(label_text))


def coverage(field_phrase: str, text: str) -> float:
    """The share of the field's words that appear in `text` - for a value inside a sentence."""
    field, other = phrase_tokens(field_phrase), phrase_tokens(text)
    if not field:
        return 0.0

    shared, _ = _pairs(field, other)

    return shared / sum(t.weight for t in field)


def label_coverage(field_phrase: str, label_text: str) -> float:
    """The share of the *label's* words the field name also has: 1.0 when the label says
    nothing the field does not (`Tanggal` for `invoice_date`), less when it says more."""

    def one(text: str) -> float:
        field, label = phrase_tokens(field_phrase), phrase_tokens(text)
        if not field or not label:
            return 0.0

        _, shared = _pairs(field, label)

        return shared / sum(t.weight for t in label)

    return max(one(alt) for alt in alternatives(label_text))


def covered_by(small: str, big: str) -> bool:
    """Is every word of `small` somewhere in `big` (or a synonym of one)? `Dose` in `vaccine dose`,
    `batch` in `Batch No.`: one says a part of what the other says."""
    first, second = phrase_tokens(small), phrase_tokens(big)
    if not first or not second:
        return False
    shared, _ = _pairs(first, second)

    return shared >= sum(t.weight for t in first)


def remainder(field_phrase: str, label_text: str) -> str:
    """The words of the field name that the label does not say: `sender` of `sender name` for the
    label `Name`. What is left is what the label's surroundings have to supply."""
    field, label = phrase_tokens(field_phrase), phrase_tokens(label_text)
    used: set[int] = set()
    left: list[str] = []
    for token in field:
        for position, other in enumerate(label):
            if position not in used and _match(token, other):
                used.add(position)
                break
        else:
            left.append(token.text)

    return " ".join(left)
