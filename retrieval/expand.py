"""Add the words that filings use to a question, so search finds the right statement."""

import re

# Pattern in the question -> wording in the filings. Written from general accounting knowledge
# after reading the subset's questions; frozen before it was tested on the other companies.
EXPANSIONS = {
    r"cap(ital )?ex(penditures?)?\b|capital expenditure|capital.intensive": (
        "purchases of property plant and equipment capital expenditures cash flows "
        "investing activities"
    ),
    r"\bpp&?n?e\b|property, plant": "property plant and equipment net consolidated balance sheet",
    r"\bar\b|accounts receivable": (
        "accounts receivable net trade receivables consolidated balance sheet"
    ),
    r"quick ratio|liquidity": (
        "total current assets total current liabilities cash and cash equivalents "
        "receivables inventories consolidated balance sheet"
    ),
    r"inventory turnover|inventor(y|ies)": "inventories cost of sales consolidated balance sheet",
    r"gross margin|gross profit": (
        "gross profit cost of sales net sales consolidated statements of income"
    ),
    r"operating margin|operating income": (
        "operating income net sales consolidated statements of income"
    ),
    r"net profit margin|net income|net earnings": (
        "net income net earnings revenue consolidated statements of income"
    ),
    r"effective tax rate": "effective tax rate income tax expense provision for income taxes",
    r"ebitdar?\b": (
        "adjusted ebitda ebitdar operating income depreciation amortization "
        "reconciliation"
    ),
    r"\bd&a\b|depreciation": (
        "depreciation and amortization consolidated statements of cash flows operating "
        "activities"
    ),
    r"p&l|income statement": "consolidated statements of income earnings operations",
    r"cash flow": (
        "consolidated statements of cash flows net cash provided by used in operating "
        "investing financing activities"
    ),
    r"balance sheet|liabilit": "consolidated balance sheets total assets total liabilities",
    r"accounts payable": "accounts payable consolidated balance sheets current liabilities",
    r"interest coverage": "interest expense operating income adjusted ebit",
    r"top.?line|sales growth|revenue": "net sales revenue revenues change percent",
    r"legal battles|litigation": "legal proceedings litigation contingencies",
    r"debt securities .*exchange|registered to trade": (
        "securities registered pursuant to section 12(b) title of each class trading "
        "symbol name of each exchange"
    ),
    r"geograph|region": "geographic areas segment revenue united states international",
    r"acquisitions?|acquired": "acquisitions acquired business purchase price",
    r"customer concentration|primary customers": (
        "customers accounted for percent of net revenue concentration"
    ),
    r"products and services": "products services overview business",
    r"dividend": "dividends declared paid per share",
    r"spin.?off|discontinued": "separation discontinued operations",
    r"restructuring": "restructuring charges liability costs",
    r"cyclical": "cyclical economic downturn demand",
    r"segment": "segment net sales reportable segments",
}


def expand(question: str) -> str:
    """Return the question followed by the filing terms for everything it mentions."""
    lower = question.lower()
    terms = [words for pattern, words in EXPANSIONS.items() if re.search(pattern, lower)]
    return " ".join([question, *terms])
