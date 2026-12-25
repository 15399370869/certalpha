import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from certalpha.rag_answer_scope import bounded_answer, unsupported_empirical
from certalpha.rag_evidence import build_evidence_packet, get_index, render_packet
from certalpha.rag_pages import PageLocator, locate_excerpt
from certalpha.rag_public import public_event
from certalpha.rag_usage import Usage
from scripts.rag_corpus_enhance_v13 import scan_literature_files
from scripts.workspace_server import ChatManager


def test_signed_decimal_units_and_ambiguous_pages():
    text = "Estimated net return was -1.25% after fees"
    loc = PageLocator([{"page_number": i, "text": s} for i,s in enumerate(
        [text.replace("-1.25%", "12.5%"), text, text.replace("%", "bps")], 1)])
    assert loc.locate(text)[0] == 2
    assert loc.locate(text.replace("%", "bps"))[0] == 3
    loc = PageLocator([{"text": text}, {"text": text}])
    assert loc.locate(text) is None and loc.matching_pages(text) == [1,2]


def test_sidecar_cache_refreshes_and_exposes_ambiguity(tmp_path):
    note = tmp_path / "papermine_note.md"
    note.write_text("**PDF**: x.pdf")
    sidecar = tmp_path / "rag_pdfs" / "x.pdf.pages.json"
    sidecar.parent.mkdir()
    text = "A complete numerical reference with 0.12% costs"
    for pages, expected in [([{"text":text}],1), ([{"text":text},{"text":text}],None)]:
        sidecar.write_text(json.dumps({"schema":"certalpha-pdf-page-store-v1","pdf_name":"x.pdf","pages":pages}))
        hit = locate_excerpt(tmp_path,note.name,"same-card-version",text)
        assert hit["page_number"] == expected and not hit["page_verified"]
        if expected is None:
            assert hit["page_locator"] == "ambiguous"


@pytest.mark.parametrize("status", ["found","rejected","error"])
def test_public_session_snapshot(status):
    diag={"pit_filter_available_at_future":2, "sample_excluded_docs":[{"heading":"FUTURE_TITLE"}]}
    event={"type":"pit_evidence","status":status,"diagnostic":diag,"error":"FUTURE_TITLE"}
    sess=dict(id="s",status="idle",created="",messages=[],events=[event])
    mgr=MagicMock()
    mgr.workflow.return_value.snapshot.return_value = {}
    snap=ChatManager.snapshot_locked(mgr,sess)
    assert "FUTURE_TITLE" not in json.dumps(snap)
    assert snap["events"][0]["diagnostic"] == {"pit_filter_available_at_future":2}
    assert public_event(event) == snap["events"][0]


def test_title_no_empirical_promotion_and_numeric_binding():
    row=dict(evidence_id="KB1", excerpt="Net return was -1.25% after costs.",retrieval_confidence="exact_title")
    assert "尚无正文" in bounded_answer("显著吗？",[row])
    row["retrieval_confidence"]="strong"
    assert not unsupported_empirical("[KB1] Net return was -1.25% after costs.",[row])
    assert unsupported_empirical("[KB1] Net return was 12.5% after costs.",[row]) == [1]
    assert unsupported_empirical("[KB1] Net return was -1.25%.",[row]) == [1]


def test_permissions_precede_reads_and_separate_indices(tmp_path,monkeypatch):
    root=tmp_path
    names=["papermine_"+k+".md" for k in ("metadata","local","model","new")]
    for n in names:
        (root/n).write_text("# " + n + "\nPortfolio market returns and factor momentum. " + n)
    reg=root/"kb_corpus.json"
    def save(mode):
        reg.write_text(json.dumps({"dirs":[{"dir":"."}],"usage":{"schema":"rag-usage/v1",
            "documents":dict(zip(names,["metadata_only","local_index",mode]))}}))
    save("model_excerpt")
    original=Path.read_bytes
    def checked(p):
        assert p.name not in (names[0],names[3]), "metadata-only body read"
        return original(p)
    monkeypatch.setattr(Path,"read_bytes",checked)
    local=get_index(str(root),purpose="local_index")
    assert {c.doc for c in local.chunks} == set(names[1:3])
    ix=get_index(str(root))
    assert {c.doc for c in ix.chunks} == {names[2]}
    packet=build_evidence_packet("factor momentum",local,include_weak=True)
    assert names[1] not in render_packet(packet)
    inventory=scan_literature_files(root)
    meta=next(r for r in inventory if r["rel_path"]==names[0])
    assert not meta["extracted_text"] and not meta["content_sha256"] and meta["extract_status"] == "metadata_only"
    assert not Usage(root).allows(names[2],"model_fulltext")
    save("local_index")
    assert not get_index(str(root)).chunks
    assert names[2] not in render_packet(packet,notes_dir=root)
    reg.write_text('{"dirs":[],"usage":null}')
    with pytest.raises(ValueError):
        get_index(str(root))


def test_article_reader_and_original_use_same_policy(tmp_path, monkeypatch):
    from scripts import workspace_server as server
    if os.name == "nt" and not str(tmp_path).startswith("//?/") and not tmp_path.as_posix().startswith("//?/"):
        tmp_path = Path("//?/"+tmp_path.as_posix())
    sha = "a"*64
    doc = f"papermine_original_{sha}.md"
    pdf = f"rag_pdfs/original_{sha}.pdf"
    reg = tmp_path/"kb_corpus.json"
    (tmp_path/doc).write_text("Private full text.")
    monkeypatch.setattr("certalpha._paths.NOTES_DIR",str(tmp_path))
    def save(mode):
        reg.write_text(json.dumps({"dirs":[{"dir":"."}],"usage":{"schema":"rag-usage/v1",
            "documents":{doc:"model_fulltext",pdf:mode}}}))
    save("metadata_only")
    assert not Usage(tmp_path).allows(doc)
    assert not Usage(tmp_path).allows(pdf+".pages.json")
    assert server._rag_article_detail(doc) is None
    assert doc not in [r["doc"] for r in server._rag_articles()]
    save("model_excerpt")
    assert Usage(tmp_path).allows(doc,"model_excerpt")
    monkeypatch.setattr(server,"_rag_reader_source",lambda *_: pytest.fail("full-text reader opened"))
    assert "error" in server._rag_reader_start(doc)
