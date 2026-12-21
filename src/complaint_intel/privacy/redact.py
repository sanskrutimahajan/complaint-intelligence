"""Remove personal details from complaint text before it is stored or given to any model (ADR 011).

Built on Microsoft Presidio's analyzer. Most recognizers here are our own:

- Card numbers, SSNs, routing numbers, bank account numbers, phone numbers and U.S. street addresses are
  found by **patterns with checks** (the Luhn check for cards, the ABA checksum for routing numbers, the
  SSA's never-issued ranges for SSNs). They don't depend on the language model, so their recall is the
  same with spaCy's small model (CI) or large model (production).
- Emails use Presidio's own pattern recognizer.
- Names come from spaCy's named-entity model through Presidio, so name recall depends on the model.

Each find becomes a typed placeholder such as ``[ACCOUNT_NUMBER]``, kept for display and the audit log.
The models never see the types: ``model_input`` turns every typed placeholder into ``[REDACTED]``, the
token the CFPB's own redaction (``XXXX``) becomes in training data, so live text looks like training text.

If redaction can't run (say, the spaCy model isn't installed) the service fails to start: it never falls
back to keeping text unredacted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import spacy

from presidio_analyzer import AnalyzerEngine, EntityRecognizer, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_analyzer.predefined_recognizers import EmailRecognizer, SpacyRecognizer

# Placeholder per type. Order is also the tie-break when two finds overlap with the same score.
TYPES = ["CARD_NUMBER", "SSN", "ROUTING_NUMBER", "ACCOUNT_NUMBER", "EMAIL", "PHONE", "ADDRESS", "NAME"]
_PRIORITY = {t: i for i, t in enumerate(TYPES)}
_PRESIDIO_TYPE = {"EMAIL_ADDRESS": "EMAIL", "PERSON": "NAME"}
TYPED_PLACEHOLDER = re.compile(r"\[(?:" + "|".join(TYPES) + r")\]")
# Existing redactions are left alone: our placeholders, [REDACTED], and the CFPB's XXXX.
_ALREADY_REDACTED = re.compile(r"\[[A-Z_]+\]|X{2,}")
SCORE_THRESHOLD = 0.4


def model_input(text: str) -> str:
    """What the models see: every typed placeholder collapsed to [REDACTED], as in training data."""
    return TYPED_PLACEHOLDER.sub("[REDACTED]", text)


# --- checks -----------------------------------------------------------------------------------------

def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def luhn_ok(number: str) -> bool:
    d = [int(c) for c in _digits(number)]
    if not 13 <= len(d) <= 19:
        return False
    total = sum(d[-1::-2]) + sum(sum(divmod(2 * x, 10)) for x in d[-2::-2])
    return total % 10 == 0


def aba_ok(number: str) -> bool:
    """ABA routing-number checksum (3-7-1 weights)."""
    d = [int(c) for c in _digits(number)]
    return len(d) == 9 and sum(w * x for w, x in zip([3, 7, 1] * 3, d)) % 10 == 0


def ssn_shape_ok(number: str) -> bool:
    """Area 000 and 666, group 00 and serial 0000 are never issued. Area 9xx is kept: those are ITINs
    (taxpayer numbers), which are just as sensitive."""
    d = _digits(number)
    return len(d) == 9 and d[:3] not in ("000", "666") and d[3:5] != "00" and d[5:] != "0000"


_PHONE_SHAPE = re.compile(r"^\(?\d{3}\)?[ .-]?\d{3}[ .-]\d{4}$")

# --- recognizers --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    regex: re.Pattern
    score: float
    validate: object = None          # callable(str) -> bool on the matched value
    context: re.Pattern | None = None  # must appear in the text just before the match
    reject: re.Pattern | None = None   # matched value must not look like this


class PatternWithChecks(EntityRecognizer):
    """Regex rules with optional validation and context, returning the span of the group named ``v``
    (or the whole match), so context words like "account number" stay readable."""

    CONTEXT_CHARS = 40

    def __init__(self, entity: str, rules: list[Rule]):
        self.rules = rules
        super().__init__(supported_entities=[entity], name=f"{entity.lower()}_patterns")

    def load(self) -> None:  # nothing to load
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        out = []
        for r in self.rules:
            for m in r.regex.finditer(text):
                start, end = m.span("v") if "v" in r.regex.groupindex else m.span()
                value = text[start:end]
                if r.validate and not r.validate(value):
                    continue
                if r.reject and r.reject.search(value):
                    continue
                if r.context and not r.context.search(text[max(0, start - self.CONTEXT_CHARS):start]):
                    continue
                out.append(RecognizerResult(self.supported_entities[0], start, end, r.score))
        return out


_SEP_DIGITS = r"(?<![\w$.,/])"  # not glued to letters, money ($1,200.00) or dates (03/15)
_END = r"(?![\w/]|[.,]\d)"

CARD = PatternWithChecks("CARD_NUMBER", [
    # 13-19 digits, optionally in groups split by spaces or dashes; must pass the Luhn check.
    Rule(re.compile(_SEP_DIGITS + r"(?P<v>\d(?:[ -]?\d){12,18})" + _END), 0.95, validate=luhn_ok),
])

_SSN_CONTEXT = re.compile(r"(?i)\b(?:ssn|ss#|ss\s*#|social\s+security(?:\s+(?:number|no\.?|#))?|social|"
                          r"itin|tax\s*id|tin)\b[^.\n]{0,25}$")
SSN = PatternWithChecks("SSN", [
    Rule(re.compile(r"(?<![\d-])(?P<v>\d{3}-\d{2}-\d{4}|\d{3} \d{2} \d{4})(?![\d-])"), 0.9, validate=ssn_shape_ok),
    Rule(re.compile(r"(?<!\d)(?P<v>\d{9})(?!\d)"), 0.9, validate=ssn_shape_ok, context=_SSN_CONTEXT),
])

ROUTING = PatternWithChecks("ROUTING_NUMBER", [
    Rule(re.compile(r"(?<!\d)(?P<v>\d{9})(?!\d)"), 0.92, validate=aba_ok,
         context=re.compile(r"(?i)\b(?:routing|aba|rtn|transit)\b[^.\n]{0,25}$")),
])

_ACCOUNT_CONTEXT = re.compile(r"(?i)\b(?:account|acct|a/c|checking|savings|loan|member(?:ship)?|card|"
                              r"iban|reference)\b[^.\n]{0,30}$")
ACCOUNT = PatternWithChecks("ACCOUNT_NUMBER", [
    # 6-17 digits (dashes allowed) right after account words, unless shaped like a phone number.
    Rule(re.compile(_SEP_DIGITS + r"(?P<v>\d(?:-?\d){5,16})" + _END), 0.85,
         validate=lambda v: 6 <= len(_digits(v)) <= 17, context=_ACCOUNT_CONTEXT, reject=_PHONE_SHAPE),
    # Any run of 10-17 digits with no context: almost always an account or card-like number.
    Rule(re.compile(_SEP_DIGITS + r"(?P<v>\d{10,17})" + _END), 0.6),
])

PHONE = PatternWithChecks("PHONE", [
    Rule(re.compile(r"(?<![\w-])(?P<v>(?:\+?1[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4})(?![\w-])"), 0.8),
    Rule(re.compile(r"(?<!\d)(?P<v>\d{10})(?!\d)"), 0.85,
         context=re.compile(r"(?i)\b(?:call(?:ed)?|phone|cell|mobile|tel|fax|text|contact|reach)\b[^.\n]{0,20}$")),
])

_SUFFIX = (r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Court|Ct|Way|Place|Pl|Terrace|Ter|"
           r"Circle|Cir|Parkway|Pkwy|Highway|Hwy|Trail|Trl|Square|Sq|Loop|Pike)")
ADDRESS = PatternWithChecks("ADDRESS", [
    # 1-6 digit house number, optional direction, 1-4 capitalised or ordinal street words, a street type,
    # then an optional unit and an optional ", City, ST 12345".
    Rule(re.compile(
        r"(?<![\w$])(?P<v>\d{1,6}[A-Za-z]?\s+(?:[NSEW]\.?\s+|(?:North|South|East|West)\s+)?"
        r"(?:(?:[A-Z][A-Za-z'.-]*|\d+(?:st|nd|rd|th))\s+){1,4}" + _SUFFIX + r"\b\.?"
        r"(?:,?\s+(?:Apt|Apartment|Unit|Suite|Ste|#)\.?\s*#?[\w-]+)?"
        r"(?:,\s*[A-Z][A-Za-z.]*(?:\s+[A-Z][A-Za-z.]*){0,2},?\s+[A-Z]{2}\.?(?:\s+\d{5}(?:-\d{4})?)?)?)"),
        0.85),
    Rule(re.compile(r"(?i)(?<!\w)(?P<v>P\.?\s?O\.?\s+Box\s+\d{1,6})\b"), 0.85),
    # Any case, but only right after address words ("I live at 374 park boulevard"): without the
    # context, lowercase would also match phrases like "30 days on the road".
    Rule(re.compile(r"(?i)(?<![\w$])(?P<v>\d{1,6}[a-z]?\s+(?:[a-z0-9'.-]+\s+){1,3}" + _SUFFIX + r"\b\.?"
                    r"(?:,?\s+(?:apt|apartment|unit|suite|ste|#)\.?\s*#?[\w-]+)?)"), 0.8,
         context=re.compile(r"(?i)\b(?:live[sd]?\s+(?:at|on)|address(?:\s+is)?|moved\s+to|sent\s+to|"
                            r"mailed\s+to|property\s+at|located\s+at|residence\s+at|home\s+at)\W*$")),
])

PATTERN_RECOGNIZERS = [CARD, SSN, ROUTING, ACCOUNT, PHONE, ADDRESS]

# Company names spaCy sometimes takes for people; never redacted as names.
NOT_NAMES = re.compile(
    r"(?i)^(?:wells\s+fargo|capital\s+one|chase|jp\s*morgan.*|citi(?:bank)?|synchrony|discover|navient|"
    r"experian|equifax|trans\s*union|transunion|ally|paypal|venmo|zelle|cash\s+app|regions|truist|"
    r"pnc|td\s+bank|us\s+bank|bank\s+of\s+america|american\s+express|amex|nelnet|mohela|sallie\s+mae|"
    r"ocwen|mr\.?\s+cooper|rocket\s+mortgage|santander|barclays|comenity|credit\s+karma)$")


@dataclass(frozen=True)
class Found:
    type: str
    start: int
    end: int
    score: float


class Redactor:
    """Finds personal details and replaces them with typed placeholders.

    ``use_names=False`` turns off the language model's name finder; the pattern recognizers don't need it.
    """

    def __init__(self, spacy_model: str = "en_core_web_lg", use_names: bool = True):
        self.spacy_model, self.use_names = spacy_model, use_names
        # Presidio downloads a missing spaCy model on its own. A service should never fetch code at start-up,
        # so a missing model is an error here; install it ahead of time (`make spacy-models`).
        if not spacy.util.is_package(spacy_model):
            raise OSError(f"spaCy model {spacy_model!r} is not installed")
        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": spacy_model}],
            "ner_model_configuration": {
                "model_to_presidio_entity_mapping": {"PERSON": "PERSON", "PER": "PERSON"},
                "low_confidence_score_multiplier": 1.0,
                "low_score_entity_names": [],
            },
        }).create_engine()
        registry = RecognizerRegistry(supported_languages=["en"])
        for r in PATTERN_RECOGNIZERS:
            registry.add_recognizer(r)
        registry.add_recognizer(EmailRecognizer())
        if use_names:
            registry.add_recognizer(SpacyRecognizer(supported_entities=["PERSON"]))
        self.engine = AnalyzerEngine(registry=registry, nlp_engine=nlp, supported_languages=["en"])
        self._entities = [t for t in TYPES if t not in ("EMAIL", "NAME")] + ["EMAIL_ADDRESS"] + (
            ["PERSON"] if use_names else [])

    def find(self, text: str) -> list[Found]:
        """Non-overlapping finds, highest score first on overlap (ties: the more specific type)."""
        raw = self.engine.analyze(text, language="en", entities=self._entities, score_threshold=SCORE_THRESHOLD)
        protected = [m.span() for m in _ALREADY_REDACTED.finditer(text)]
        cands = []
        for r in raw:
            kind = _PRESIDIO_TYPE.get(r.entity_type, r.entity_type)
            start, end = r.start, r.end
            if kind == "NAME":
                # trim possessives and punctuation; skip company names and placeholders
                span = text[start:end]
                trimmed = re.sub(r"(?:'s|’s|[\s.,:;])+$", "", span)
                end = start + len(trimmed)
                if not trimmed or NOT_NAMES.match(trimmed) or any(s < end and start < e for s, e in protected):
                    continue
            cands.append(Found(kind, start, end, r.score))
        cands.sort(key=lambda f: (-f.score, _PRIORITY[f.type], -(f.end - f.start)))
        kept: list[Found] = []
        for f in cands:
            if all(f.end <= k.start or f.start >= k.end for k in kept):
                kept.append(f)
        return sorted(kept, key=lambda f: f.start)

    def redact(self, text: str) -> str:
        out, last = [], 0
        for f in self.find(text):
            out.append(text[last:f.start])
            out.append(f"[{f.type}]")
            last = f.end
        out.append(text[last:])
        return "".join(out)


@lru_cache(maxsize=4)
def get_redactor(spacy_model: str | None = None, use_names: bool = True) -> Redactor:
    """One redactor per model, loaded once (loading spaCy's large model takes a few seconds)."""
    from complaint_intel.config import REDACTION

    return Redactor(spacy_model or REDACTION.spacy_model, use_names)
