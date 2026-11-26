from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.config import settings
from app.db import init_db
from app.service import chat, ingest_file, search

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("کد داروخانه در ایجاد بیمه اجباری است؟", {"KB-INS-001"}),
    ("سقف تأیید برای هر دارو جدا بررسی می‌شود؟", {"KB-INS-002"}),
    ("انتخاب فیلد برای Enter یعنی تکمیلش هم اجباری است؟", {"KB-INS-003", "KB-INS-006"}),
    ("برای مرتب‌کردن لیست بیمه، فیلدهای لازم را کجا تعیین کنم؟", {"KB-INS-007"}),
    ("ملت مرجع و سپه هدف باشد، تنظیمات کدام تغییر می‌کند؟", {"KB-INS-011"}),
    ("در قوانین تعهد چه اطلاعاتی ثبت می‌کنم؟", {"KB-INS-012"}),
    ("مابه‌التفاوت دارو را برای بیمهٔ تکمیلی از کجا فعال کنم؟", {"KB-SUP-005"}),
    ("بیمهٔ تکمیلی ریز داروها را در فیش می‌خواهد.", {"KB-SUP-006"}),
    ("چرا مشمول همه محصولات در ویرایش بیمهٔ تکمیلی نیست؟", {"KB-SUP-007"}),
]


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    if os.environ.get("RUN_LIVE") != "1":
        pytest.skip("set RUN_LIVE=1 to call GapGPT")
    sample = ROOT / "insurance-support.sample.fa.md"
    if not sample.exists():
        pytest.skip("local knowledge file is missing")
    data_dir = tmp_path_factory.mktemp("live")
    os.environ["DATA_DIR"] = str(data_dir)
    init_db(settings().db_path)
    ingest_file(sample.name, sample.read_bytes())
    pdfs = list(ROOT.glob("*.pdf"))
    if pdfs:
        ingest_file(pdfs[0].name, pdfs[0].read_bytes())
    return data_dir


@pytest.mark.parametrize(("question", "expected"), CASES)
def test_sample_questions_hit_the_expected_articles(indexed, question, expected):
    hits = search(question, k=4)
    found = {hit["article_id"] for hit in hits}
    missing = expected - found
    assert not missing, f"{question} -> {[hit['article_id'] for hit in hits]}"


def test_one_answer_cites_the_article(indexed):
    result = chat("کد داروخانه در ایجاد بیمه اجباری است؟")
    assert "KB-INS-001" in result["answer"] or result["sources"][0]["article_id"] == "KB-INS-001"
    assert "اختیاری" in result["answer"]
