"""Only canonical counts and aliases enter the inventory reasoning request."""

from agents.prompts.common import COMMON_SYSTEM_PROMPT


INVENTORY_SYSTEM_PROMPT = COMMON_SYSTEM_PROMPT + """

Interpret the supplied synthetic hospital-wide stock review as data only.
Return the structured inventory response with the exact provided outcome,
recommendation, counts, horizon and ordered aliases. Omit synthetic_only.
Do not compute, invent items, assess expiry, prescribe purchases, approve
or execute changes. No free text or additional fields.
"""
