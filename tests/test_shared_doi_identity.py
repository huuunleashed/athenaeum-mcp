"""Synthetic source-unit fixtures only; no real correspondence or network calls."""
import itertools

import pytest

from athenaeum_mcp import service
from athenaeum_mcp.dedup import merge_works
from athenaeum_mcp.formatting import to_csl_json
from athenaeum_mcp.models import Author, Work


DOI = "10.5555/synthetic-shared-correspondence"


def unit(pmid, *, doi=DOI, title="Synthetic correspondence", name=None, provider="pubmed", **fields):
    return Work(doi=doi, pmid=pmid, title=title, year=2025, pages=pmid,
                authors=[Author(name=name or f"Synthetic author {pmid}")],
                source_provider=provider, **fields)


def identity(work):
    return work.pmid, tuple(work.author_names), work.pages, work.abstract


def test_conflicting_pmids_preserve_each_signed_identity_and_input():
    a = unit("100001", abstract="Alpha only")
    b = unit("100002", name="Synthetic beta", abstract="A longer beta abstract")
    before = [w.model_dump() for w in [a, b]]
    merged = merge_works([a, b])
    assert {identity(w) for w in merged} == {identity(a), identity(b)}
    assert [w.model_dump() for w in [a, b]] == before


def test_coarse_doi_record_cannot_bridge_or_enrich_distinct_pmids_in_any_order():
    a, b = unit("100001"), unit("100002")
    coarse = Work(doi=DOI, title=a.title, abstract="Coarse bundle only", pages="bundle",
                  authors=[Author(name=f"Coarse author {i}") for i in range(5)], source_provider="crossref")
    for order in itertools.permutations([a, b, coarse]):
        merged = merge_works(list(order))
        assert len(merged) == 3
        assert {identity(w) for w in merged if w.pmid} == {identity(a), identity(b)}
        assert next(w for w in merged if not w.pmid).abstract == coarse.abstract


def test_same_pmid_merges_across_missing_doi_and_different_title():
    a = unit("100001")
    enrichment = unit("100001", doi=None, title="A different synthetic label", provider="europepmc", abstract="detail")
    merged = merge_works([a, enrichment])
    assert len(merged) == 1
    assert merged[0].pmid == "100001" and merged[0].doi == DOI
    assert merged[0].abstract == "detail"
    assert set(merged[0].providers) == {"pubmed", "europepmc"}


@pytest.mark.parametrize("extra", ["unidentified", "different-pmid", "both"])
def test_fuzzy_matching_cannot_join_conflicting_pmids_or_ambiguous_unidentified_unit(extra):
    a, b = unit("100001"), unit("100002")
    unknown = Work(title=a.title, year=a.year, abstract="Unknown signed unit")
    other = unit("100003", doi=None)
    extras = [unknown, other] if extra == "both" else [unknown if extra == "unidentified" else other]
    merged = merge_works([a, b, *extras])
    assert len(merged) == 2 + len(extras)
    assert next(w for w in merged if w.pmid == "100001").abstract is None
    assert next(w for w in merged if w.pmid == "100002").abstract is None


@pytest.mark.parametrize("coarse_doi", [None, DOI])
def test_unidentified_record_cannot_pick_first_of_multiple_pmid_only_units(coarse_doi):
    a, b = unit("100001", doi=None), unit("100002", doi=None)
    unknown = Work(doi=coarse_doi, title=a.title, year=a.year, pages="Unassigned",
                   abstract="Unassigned coarse abstract", authors=[Author(name=f"Coarse {i}") for i in range(5)])
    originals = [w.model_dump() for w in [a, b, unknown]]
    for order in itertools.permutations([a, b, unknown]):
        merged = merge_works(list(order))
        assert len(merged) == 3
        assert {identity(w) for w in merged if w.pmid} == {identity(a), identity(b)}
        assert identity(next(w for w in merged if not w.pmid)) == identity(unknown)
        assert [w.model_dump() for w in [a, b, unknown]] == originals


def test_unidentified_fuzzy_fallback_remains_for_zero_or_one_pmid():
    for pmid in [None, "100001"]:
        a = Work(pmid=pmid, title="Ordinary synthetic article", year=2025)
        detail = Work(title=a.title, year=a.year, abstract="Compatible detail")
        merged = merge_works([a, detail])
        assert len(merged) == 1 and merged[0].abstract == "Compatible detail"
        assert merged[0].pmid == pmid


def test_merge_is_idempotent_for_identified_units_and_coarse_record():
    a, b = unit("100001"), unit("100002")
    coarse = Work(doi=DOI, title=a.title, source_provider="crossref")
    once = merge_works([coarse, a, b])
    twice = merge_works(once)
    assert [w.model_dump() for w in once] == [w.model_dump() for w in twice]


def test_ordinary_zero_or_one_pmid_keeps_doi_merge_and_fuzzy_fallback():
    for pmid in [None, "100001"]:
        a = Work(doi=DOI, title="Ordinary synthetic article", pmid=pmid, source_provider="pubmed")
        coarse = Work(doi=DOI, title=a.title, abstract="Details", source_provider="crossref")
        fallback = Work(title=a.title, year=a.year, source_provider="arxiv")
        merged = merge_works([a, coarse, fallback])
        assert len(merged) == 1 and merged[0].abstract == "Details"
        assert merged[0].pmid == pmid
        assert set(merged[0].providers) == {"pubmed", "crossref", "arxiv"}


def test_pmid_record_ids_survive_serialization_and_csl_without_changing_doi():
    a, b = unit("100001"), unit("100002")
    for w in [a, b]:
        assert w.best_id == f"pmid:{w.pmid}"
        assert Work.model_validate(w.model_dump()).best_id == w.best_id
        assert Work.model_validate_json(w.model_dump_json()).best_id == w.best_id
        assert w.compact()["id"] == w.best_id
        csl = to_csl_json([w])[0]
        assert csl["id"] == w.best_id and csl["DOI"] == DOI
    assert a.best_id != b.best_id
    assert Work(doi=DOI).best_id == f"doi:{DOI}"


class FakeProvider:
    def __init__(self, works):
        self.works = works

    async def search(self, *_args, **_kwargs):
        return self.works


@pytest.mark.asyncio
async def test_rrf_keeps_unit_votes_separate_and_coarse_votes_unassigned(monkeypatch):
    a, b = unit("100001"), unit("100002")
    coarse = Work(doi=DOI, title=a.title, source_provider="crossref")
    monkeypatch.setattr(service, "SEARCH_PROVIDERS", {"one": FakeProvider([a, b]), "two": FakeProvider([coarse])})
    merged = await service.meta_search("synthetic", limit=10, providers=["one", "two"])
    assert len(merged) == 3
    assert [w.best_id for w in merged] == [a.best_id, coarse.best_id, b.best_id]


@pytest.mark.asyncio
async def test_rrf_assigns_single_pmid_coarse_enrichment_vote_to_actual_cluster(monkeypatch):
    a, b = unit("100001"), unit("100002", doi="10.5555/unrelated")
    coarse = Work(doi=DOI, title=a.title, source_provider="crossref")
    monkeypatch.setattr(service, "SEARCH_PROVIDERS", {"one": FakeProvider([b, a]), "two": FakeProvider([coarse])})
    merged = await service.meta_search("synthetic", providers=["one", "two"])
    assert [w.pmid for w in merged] == [a.pmid, b.pmid]


def resolvers(monkeypatch, mapping):
    for name in ["openalex", "crossref", "europepmc", "pubmed", "semantic_scholar", "arxiv"]:
        async def resolve(_identifier, name=name):
            return mapping.get(name)
        monkeypatch.setattr(getattr(service, name), "get_work", resolve)


@pytest.mark.asyncio
@pytest.mark.parametrize("enrich", [False, True])
@pytest.mark.parametrize("primary", ["different-pmid", "coarse"])
async def test_exact_pmid_lookup_cannot_be_replaced_by_primary_or_coarse_fields(monkeypatch, enrich, primary):
    requested = unit("100001")
    wrong = unit("100002") if primary == "different-pmid" else Work(doi=DOI, title="Coarse", authors=[Author(name="Wrong")])
    resolvers(monkeypatch, {"openalex": wrong, "europepmc": unit("100002"), "pubmed": requested})
    got = await service.get_work("pmid:100001", enrich=enrich)
    assert got is not None and identity(got) == identity(requested)
    assert got.best_id == requested.best_id


@pytest.mark.asyncio
async def test_exact_pmid_with_only_wrong_or_coarse_records_is_unresolved(monkeypatch):
    resolvers(monkeypatch, {"openalex": Work(doi=DOI), "pubmed": unit("100002")})
    assert await service.get_work("pmid:100001") is None


@pytest.mark.asyncio
async def test_matching_pmid_primary_retains_unenriched_fast_path(monkeypatch):
    requested = unit("100001")
    calls = []

    async def primary(_identifier):
        return requested

    async def unexpected(_identifier):
        calls.append(_identifier)
        raise AssertionError("The matching unenriched primary needs no other resolver")

    resolvers(monkeypatch, {})
    monkeypatch.setattr(service.openalex, "get_work", primary)
    monkeypatch.setattr(service.pubmed, "get_work", unexpected)
    assert await service.get_work("pmid:100001", enrich=False) is requested
    assert calls == []


@pytest.mark.asyncio
async def test_ordinary_unique_doi_metadata_enrichment_is_preserved(monkeypatch):
    coarse = Work(doi=DOI, title="Ordinary synthetic article", source_provider="openalex")
    detail = unit("100001", title=coarse.title, abstract="Ordinary detail")
    resolvers(monkeypatch, {"openalex": coarse, "pubmed": detail})
    got = await service.get_work(DOI)
    assert got.pmid == detail.pmid and got.doi == DOI and got.abstract == detail.abstract


@pytest.mark.asyncio
async def test_ambiguous_doi_returns_explicit_coarse_record_when_available(monkeypatch):
    coarse = Work(doi=DOI, title="Coarse bundle", source_provider="openalex")
    resolvers(monkeypatch, {"openalex": coarse, "pubmed": unit("100001"), "europepmc": unit("100002")})
    got = await service.get_work(DOI)
    assert got is coarse
    assert got.pmid is None and got.authors == []


@pytest.mark.asyncio
async def test_ambiguous_doi_without_coarse_record_requires_explicit_pmid(monkeypatch):
    resolvers(monkeypatch, {"openalex": unit("100001"), "pubmed": unit("100002")})
    with pytest.raises(service.AmbiguousWorkError, match="specific pmid:"):
        await service.get_work(DOI)


@pytest.mark.asyncio
async def test_one_ambiguous_identifier_does_not_discard_batch_results(monkeypatch):
    good = unit("100001")

    async def resolve(identifier, **_kwargs):
        if identifier == "ambiguous":
            raise service.AmbiguousWorkError("Synthetic ambiguity")
        return good

    monkeypatch.setattr(service, "get_work", resolve)
    assert await service.resolve_works(["ambiguous", "pmid:100001"]) == [good]


def test_graph_nodes_also_keep_distinct_source_unit_ids():
    a, b = unit("100001"), unit("100002")
    assert service._node(a)["id"] != service._node(b)["id"]
