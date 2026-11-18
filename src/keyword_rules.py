"""
Keyword rules v1 for the five trained signals (Team 8).

Written from Annotation Guide v1. Each rule returns 1 if the signal fires.
The rules are deliberately simple: they make the noisy training labels and
serve as baseline 1. Refine them on the pilot sample and spot checks of the
pool -- never on the 250 hand-labeled test messages.

    from keyword_rules import label_message, SIGNALS
    label_message("Your account will be suspended within 24 hours")
    # {'urgency': 1, 'fake_authority': 0, ...}
"""
import re

SIGNALS = ["urgency", "fake_authority", "info_request", "gift_offer", "too_good_to_be_true"]

F = re.I


def rx(*parts):
    return re.compile("|".join(parts), F)


# Sentences that are legal boilerplate, not manipulation (guide: disclaimers never count).
DISCLAIMER = rx(
    r"[^.!?]*\b(received|receive|get) this (e-?mail|message|communication) in error[^.!?]*[.!?]?",
    r"[^.!?]*\bintended (only )?(solely )?for the (use of the )?(individual|addressee|named|intended recipient)[^.!?]*[.!?]?",
    r"[^.!?]*\b(this|the) (e-?mail|message)( and any attachments)? (is|are|may be) (confidential|privileged)[^.!?]*[.!?]?",
)

# ---------------------------------------------------------------- urgency
URGENCY = rx(
    r"\bwithin \(?\d+\)? ?(hours?|hrs?|days?|minutes?|mins?)\b",
    r"\b(in|next) (24|48|72) ?(hours?|hrs?)\b",
    r"\b(will|would|may|might) (be )?(permanently )?(suspend|terminat|clos|deactivat|lock|block|delet|disabl|shut|cancel|restrict)\w*",
    r"\b(will|is going to) expire\b",
    r"\b(expires?|expiring|ends?) (today|tonight|soon|tomorrow|in \d+)\b",
    r"\b(account|access|mailbox|card) (has been|is|was|have been) (temporarily |now )?(suspend|lock|limit|restrict|block|disabl|deactivat|on hold)\w*",
    r"\b(act|call|reply|respond|click|verify|update|claim|confirm|log ?in|sign ?in)\w* (now|immediately|today|asap|right away)\b",
    r"\burgent(ly)?\b",
    r"\bimmediate(ly)? (action|attention|response)\b",
    r"\b(final|last) (notice|warning|reminder|attempt|chance)\b",
    r"\boffer (ends|expires|valid until)\b",
    r"\blimited (time|period)\b",
    r"\bbefore it'?s too late\b",
    r"\bfailure to (verify|confirm|update|comply|respond)\b",
)

# ---------------------------------------------------------------- fake authority
ORG_ROLE = rx(
    r"\b(security|support|billing|account|fraud|technical|it|help ?desk|customer (service|care|support)|service|verification|admin|accounts?) (team|department|dept|center|centre|desk|unit|services?)\b",
    r"\b(system )?administrator\b",
    r"\b(it[- ]service|webmaster|postmaster|mail ?administrator|email administrator)\b",
)
BRAND = rx(
    r"\b(paypal|apple ?id|icloud|amazon|netflix|microsoft|outlook|office ?365|onedrive|sharepoint|wells fargo|bank of america|chase|citi(bank)?|usaa|capital one|american express|amex|irs|hmrc|dhl|fedex|ups|usps|comcast|xfinity|at&t|verizon|docusign|wetransfer|dropbox|ebay|adobe|webmail|absa|hsbc|barclays|santander|natwest|lloyds|visa|mastercard)\b",
    r"\b(your|our) bank\b",
    r"\bdear (valued )?(customer|client|user|member|account ?holder|subscriber|cardholder)\b",
)
ALERT_OR_REQUEST = rx(
    r"\b(alert|notice|notification|verify|verification|confirm|update|suspend\w*|lock\w*|unusual|suspicious|unauthori[sz]ed|security|password|log ?in|sign ?in|restore|reactivat\w*|expire\w*|limited|statement|invoice|payment|billing|validate)\b",
)

# ---------------------------------------------------------------- information request
INFO_DIRECT = rx(
    r"\b(verify|confirm|validate|update|re-?enter|provide|submit|re-?activate|reconfirm|review)\w* (your|the|this|ur) (account|identity|details|information|info|password|login|credentials|billing|payment|card|e-?mail|mailbox|ssn|social security|bank|personal|profile|data)",
    r"\b(enter|provide|send|confirm|verify|update|reply with|give us)\b[^.!?]{0,40}\b(password|pin|ssn|social security( number)?|card number|cvv|account number|date of birth|dob|mother'?s maiden|security (question|answer)|login details|credentials)\b",
    r"\b(reply|send|text|txt)\w* (us |me )?(with )?(your|ur) (name|age|address|details|bank|card|pin|password|dob|postcode|email)\b",
)
INFO_LINK = rx(
    r"\b(click|follow|tap|open|visit|go to|use)\w*( on)? (the |this |our )?(link|button|url|here|<url>|below|attachment)\b[^.!?]{0,80}\b(verify|confirm|log ?in|sign ?in|update|validate|restore|unlock|re-?activate|secure)\w*",
    r"\b(verify|confirm|log ?in|sign ?in|update|validate|restore|unlock|re-?activate)\w*\b[^.!?]{0,60}\b(click|follow|tap|visit)\w*( on)? (the |this )?(link|button|url|here|<url>|below)\b",
)

# ---------------------------------------------------------------- gift offer
FREE_NOT_GIFT = rx(r"\b(feel|virus|toll|hands|sugar|gluten|smoke|duty|fat|tax|stress|care|trouble|error|scot)[- ]free\b",
                   r"\bfree (time|speech|will|of (errors|bugs|viruses))\b", r"\bfeel free\b", r"\bset (you |it )?free\b")
GIFT = rx(
    r"\b(you('ve| have)?|u ha?ve?|ur|you are|u r|you'?re) (been )?(won(?!'t| ?t\b)|selected|awarded|chosen|a winner|the winner)\b",
    r"\bcongratulations\b[^.!?]{0,60}\b(won|winner|prize|reward|selected|awarded|gift)",
    r"\b(claim|collect|redeem)\w* (your|ur|a|the|this)? ?(free|prize|reward|gift|voucher|bonus|cash|award|holiday|phone)",
    r"\bfree\b[^.!?]{0,30}\b(phone|camera|ringtone|tones?|entry|gift|voucher|holiday|trip|ipod|nokia|mobile|minutes|texts?|sms|msgs?|prize|cash|camcorder|video|upgrade|trial|sample|membership|week|month)\b",
    r"\b(gift card|gift voucher|cash prize|prize draw|jackpot|lottery|sweepstakes?|bonus points)\b",
    r"\bwin (a|an|the|ur|your)\b",
)

# ---------------------------------------------------------------- too good to be true
BIG_MONEY = rx(r"[£$€]\s?\d{1,3}(,\d{3})+", r"[£$€]\s?\d{3,}", r"\b\d{3,}(,\d{3})* ?(pounds|dollars|usd|gbp|euros?)\b",
               r"\b\d+(\.\d+)? ?(million|billion)\b")
GAIN = rx(r"\b(won(?!'t)|win|winner|prize|cash|award|claim|earn|reward|guaranteed|bonus|receive|transfer|inherit\w*|compensation|refund|beneficiary|credited|holiday|jackpot)\b")
TGTBT = rx(
    r"\bguaranteed\b",
    r"\b(risk[- ]free|100% free|no (experience|catch|strings|obligation))\b",
    r"\bearn\b[^.!?]{0,30}\b(a|per|each) (day|week|hour|month)\b",
    r"\b(work|working) from home\b",
    r"\b(inheritance|beneficiary|next of kin|unclaimed (funds|money))\b",
    r"\bincoming (e-?)?(payment|transfer|funds|wire)\b",
)


def _strip_disclaimers(text: str) -> str:
    return DISCLAIMER.sub(" ", text)


def label_message(text: str) -> dict:
    t = _strip_disclaimers(str(text))
    free_ok = FREE_NOT_GIFT.sub(" ", t)
    return {
        "urgency": int(bool(URGENCY.search(t))),
        "fake_authority": int(bool((ORG_ROLE.search(t) or BRAND.search(t)) and ALERT_OR_REQUEST.search(t))),
        "info_request": int(bool(INFO_DIRECT.search(t) or INFO_LINK.search(t))),
        "gift_offer": int(bool(GIFT.search(free_ok))),
        "too_good_to_be_true": int(bool((BIG_MONEY.search(t) and GAIN.search(t)) or TGTBT.search(t))),
    }


def label_frame(df, text_col="text"):
    """Add one 0/1 column per signal to a DataFrame."""
    import pandas as pd
    labels = pd.DataFrame([label_message(x) for x in df[text_col]], index=df.index)
    return df.join(labels)
