"""Approved wording shared by prediction generation and ticket views."""

TECHNICAL_SUMMARY = "This issue has been escalated to the technical team."
DIRECT_SUMMARY = "The available support history suggests these checks."

MISSING_INFORMATION = {
    "workflow": "affected ERP screen or workflow",
    "document": "affected document number",
    "error": "exact error message",
    "reproduction": "steps to reproduce",
    "symptom": "expected and actual behavior",
    "scope": "affected users or locations",
    "timing": "when the issue started",
    "version": "ERP version",
}

# Each public action has reviewed wording and a cue for grounding it in a source passage.
PUBLIC_ACTIONS = {
    "check_posting_date": ("Check the document date and the intended posting period.", ("date", "period")),
    "contact_finance_controller": (
        "Ask the finance controller to review the posting period before trying again.",
        ("finance controller", "reopen"),
    ),
    "review_approval": ("Check the approval history and follow up with the assigned approver.", ("approv",)),
    "ask_credit_controller": (
        "Ask the credit controller to review the outstanding balance or credit limit.",
        ("credit", "unpaid"),
    ),
    "review_permissions": ("Ask your application administrator to review the relevant access permissions.", ("permission", "access")),
    "review_record": ("Compare the affected record with the expected values on the ERP screen.", ("record", "entry", "field")),
    "review_stock": ("Check the selected store, stock availability, and any reservations.", ("stock", "store", "reserv")),
    "review_document_flow": ("Check the linked order, receipt, or delivery before posting.", ("order", "receipt", "delivery")),
    "check_filters": ("Check the selected filters or dates and refresh the ERP screen.", ("filter", "refresh", "selected")),
    "preview_again": ("Generate a fresh preview from the current record and check it before sending or printing.", ("preview",)),
    "check_layout": ("Review the available layout options and preview a single copy.", ("layout", "print")),
    "confirm_contact": ("Confirm the current contact details with the responsible team before updating the ERP record.", ("contact", "address")),
    "check_payroll_inputs": ("Ask the payroll team to verify the relevant plan, dates, and approved payroll inputs.", ("payroll", "pay plan", "pay date")),
    "wait_for_run": ("Check whether a run is already in progress before starting another.", ("waiting", "another run", "already running")),
    "review_import": ("Check the import profile and preview the file before submitting it.", ("import", "bank file", "upload")),
}


def clarification_template(details: list[str]) -> str:
    """Use placeholders for approved missing-information labels."""
    template = "In [ERP screen or workflow], I expected [result]. Instead, [what happened]."
    if details:
        placeholders = ", ".join(f"[{detail}]" for detail in details)
        template += f" Details to add: {placeholders}."
    return template
