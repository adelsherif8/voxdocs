"""Document knowledge base with embedding retrieval. Ships with a seeded set of
company documents so the demo works instantly, and supports adding your own
document text at runtime (embedded on the fly) — bring-your-own-docs.
"""

from app import llm

# Seeded knowledge base — a fictional SaaS company ("Northwind Cloud").
SEED = [
    ("Product Guide", "Getting started",
     "Northwind Cloud is a project management platform. To create your first project, click New Project on the dashboard, give it a name, and invite teammates by email. Each project contains tasks, boards, and files."),
    ("Product Guide", "Integrations",
     "Northwind integrates with Slack, Google Drive, GitHub, and Zapier. Connect them under Settings then Integrations. The Slack integration posts task updates to a channel you choose."),
    ("Billing & Refunds", "Plans and pricing",
     "Northwind offers three plans: Free for up to 3 users, Pro at $12 per user per month, and Business at $20 per user per month. Billing can be monthly or annual, and annual billing saves 20%."),
    ("Billing & Refunds", "Refund policy",
     "We offer a 30-day money-back guarantee on all paid plans. To request a refund, email billing@northwind.example within 30 days of purchase. Approved refunds are processed within 5 business days."),
    ("Billing & Refunds", "Payment methods",
     "We accept Visa, Mastercard, American Express, and PayPal. Invoices and purchase orders are available for Business plan customers."),
    ("Security & Data", "Security",
     "All data is encrypted in transit using TLS 1.3 and at rest using AES-256. Northwind is SOC 2 Type II certified. Two-factor authentication is available for every account."),
    ("Security & Data", "Data export and deletion",
     "You can export all of your data as JSON or CSV from Settings then Data. To delete your account and all associated data, go to Settings, Account, then Delete Account; deletion becomes permanent after a 14-day grace period."),
    ("Support & Hours", "Support hours",
     "Standard support is available Monday to Friday, 9am to 6pm US Eastern time. Business plan customers receive 24/7 priority support with a 2-hour response SLA."),
    ("Support & Hours", "Contact support",
     "You can reach support at support@northwind.example or through live chat in the app. Our average first response time is under 4 hours."),
    ("Account & Onboarding", "Reset your password",
     "To reset your password, click Forgot Password on the login page and follow the link sent to your email. The link expires after 1 hour. If it does not arrive, check your spam folder or contact support."),
    ("Account & Onboarding", "User roles",
     "Northwind has three roles: Owner, Admin, and Member. Owners manage billing and the account, Admins manage users and settings, and Members collaborate on projects."),
]


def _chunk(text: str, size: int = 480) -> list[str]:
    words, out, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > size:
            out.append(cur.strip()); cur = ""
        cur += " " + w
    if cur.strip():
        out.append(cur.strip())
    return out or [text]


class KnowledgeBase:
    def __init__(self):
        self.chunks: list[dict] = []
        for i, (doc, sec, text) in enumerate(SEED):
            self.chunks.append({"id": f"KB-{i+1}", "doc": doc, "section": sec, "text": text})
        self._embed_all()

    def _embed_all(self):
        self._emb = llm.embed([f"{c['doc']} — {c['section']}: {c['text']}" for c in self.chunks])

    def add_document(self, title: str, text: str) -> int:
        start = len(self.chunks)
        for j, ch in enumerate(_chunk(text)):
            self.chunks.append({"id": f"U-{start+j+1}", "doc": title or "Uploaded document",
                                "section": f"part {j+1}", "text": ch})
        self._embed_all()
        return len(self.chunks) - start

    def retrieve(self, question: str, k: int = 3) -> list[dict]:
        qv = llm.embed([question])[0]
        scored = [(llm.cosine(qv, e), c) for c, e in zip(self.chunks, self._emb)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**c, "score": round(float(s), 3)} for s, c in scored[:k]]

    @staticmethod
    def as_context(chunks: list[dict]) -> str:
        return "\n\n".join(f"[{c['id']}] {c['doc']} — {c['section']}\n{c['text']}" for c in chunks)

    def docs(self) -> list[str]:
        seen = []
        for c in self.chunks:
            if c["doc"] not in seen:
                seen.append(c["doc"])
        return seen
