"""Plain-language text for the examiner pages: glossary, customer-type descriptions, persona reasons."""
from __future__ import annotations

GLOSSARY = [
    ("Uplift", "The extra chance that a customer acts *because* we contacted them (treated rate minus control rate)."),
    ("Treated / control", "Customers who got the e-mail vs customers who, by random draw, did not."),
    ("Randomised experiment", "The e-mail was assigned by coin flip, so the two groups differ only by the e-mail."),
    ("Naive response model", "Predicts who will visit at all; it cannot tell who visits *because of* the e-mail."),
    ("S-learner / T-learner", "Uplift models that predict each customer's visit chance with and without the e-mail and "
                              "take the difference."),
    ("Causal forest", "A tree-based uplift model that splits customers by how differently they react to the e-mail."),
    ("Qini coefficient", "How well a ranking puts persuadable customers first: 0 = random order, 1 = perfect."),
    ("Confidence interval (CI)", "A range that would contain the true value in 95% of repeated experiments."),
    ("Holm correction", "Makes the significance bar stricter when several models are tested at once, so one lucky "
                        "model cannot look like a win."),
    ("Crossover cost", "The range of e-mail costs in which targeting with the uplift model earns more than both "
                       "e-mailing everyone and using the naive model."),
]

TERMS = dict(GLOSSARY)

CUSTOMER_TYPES = [
    ("Persuadable", "Visits only if e-mailed. **Worth targeting.**"),
    ("Sure thing", "Visits anyway. The e-mail is wasted money."),
    ("Lost cause", "Will not visit either way. The e-mail is wasted money."),
    ("Sleeping dog", "The e-mail puts them off. **Never contact.**"),
]

ADVICE = {"Persuadable": "Send the e-mail: it is likely to bring this customer in.",
          "Persuadable (high base)": "Send the e-mail: it helps, although this customer often visits anyway.",
          "Sure thing": "Skip: likely to visit without the e-mail.",
          "Lost cause": "Skip: unlikely to visit, e-mail or not.",
          "Sleeping dog": "Do not send: the e-mail makes a visit less likely."}

COLOR = {"Persuadable": "green", "Persuadable (high base)": "green", "Sure thing": "blue", "Lost cause": "gray",
         "Sleeping dog": "red"}


def describe(feature: str, value) -> str:
    """A customer attribute in plain words."""
    yes = str(value) in ("1", "True")
    return {
        "womens": "bought womens clothing last year" if yes else "did not buy womens clothing last year",
        "mens": "bought mens clothing last year" if yes else "did not buy mens clothing last year",
        "newbie": "is a new customer" if yes else "is a returning customer",
        "recency": f"last bought {value} month{'s' if str(value) != '1' else ''} ago",
        "history": f"spent ${float(value):,.0f} last year",
        "history_segment": f"is in the {str(value).split(') ')[-1]} spend band",
        "zip_code": f"lives in a {str(value).replace('Surburban', 'suburban').lower()} area",
        "channel": f"shops via {str(value).lower()}",
    }.get(feature, f"{feature} = {value}")


def plain_reason(feature: str, value, pp: float) -> str:
    """'Bought womens clothing last year → the e-mail helps more (+2.4 points).'"""
    effect = "the e-mail helps more" if pp > 0 else "the e-mail helps less"
    return f"Customer {describe(feature, value)} → {effect} ({pp:+.1f} percentage points)."
