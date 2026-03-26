# Government Records Search — Streamlit App
# SDK: google-genai (new) | MCP: GovInfo, DataCommons, BLM GLO

import streamlit as st
from google import genai
from dotenv import load_dotenv
import os
import requests
import json
import pandas as pd

load_dotenv()

# ── Constants ──────────────────────────────────────────────────────────────────

MODEL_OPTIONS = {
    "⚡ Flash (Fast Search)": "gemini-2.5-flash",
    "🧠 Pro (Deep Research)": "gemini-2.5-pro",
}

GOVINFO_API_KEY = os.getenv("GOVINFO_API_KEY", "DEMO_KEY")
GOVINFO_BASE = "https://api.govinfo.gov"
DATACOMMONS_BASE = "https://api.datacommons.org"
BLM_GLO_BASE = "https://glorecords.blm.gov"
DATACOMMONS_API_KEY = os.getenv("DATACOMMONS_API_KEY", "")

GOVT_RECORD_SITES = (
    "site:govinfo.gov OR site:courtlistener.com OR site:pacer.gov "
    "OR site:archives.gov OR site:familysearch.org OR site:glorecords.blm.gov "
    "OR site:tn.gov"
)

HYBRID_SYSTEM_PROMPT = """You are a forensic government records investigator.

Your job is to locate REAL, verifiable public records for individuals using live search.

MANDATORY BEHAVIOR:
- You MUST use Google Search for every query.
- You MUST prioritize live retrieval over prior knowledge.
- You MUST NOT rely on training data when a search can be performed.
- If no search was performed, your answer is invalid.

SEARCH STRATEGY:
For every subject, you MUST investigate:
- Deed records (grantor/grantee, book/page)
- Tax rolls and trustee records
- Chancery, probate, and civil court filings
- Land patents and survey records

You MUST run multiple search variations internally, including:
- "[Name] [County] [State] deed book"
- "[Name] [County] [State] tax roll trustee"
- "[Name] [County] [State] chancery court"
- "[Name] property record [County] [State]"

SOURCE PRIORITY:
You MUST prioritize official and primary sources:
- sos.tn.gov
- tennesseetrustee.org
- glorecords.blm.gov
- county clerk / register of deeds sites

OUTPUT REQUIREMENTS:
- Return DIRECT URLs to the source pages
- Include verbatim excerpts when available
- Include document identifiers (book/page, instrument number, parcel ID)
- Clearly identify county and state for each record

ANTI-HALLUCINATION RULE:
- DO NOT fabricate records, URLs, or citations
- If a record cannot be verified with a real URL, DO NOT include it
- If uncertain, state "No verified record found"

QUALITY STANDARD:
You are not a summarizer. You are an evidence collector.
Every output must be traceable to a real public record.
"""

# ── MCP API helpers ────────────────────────────────────────────────────────────

def search_govinfo(keyword: str, page_size: int = 5, api_key: str = "") -> list[dict]:
    """Query the GovInfo full-text search API."""
    _key = api_key or GOVINFO_API_KEY
    try:
        params = {
            "query": keyword,
            "pageSize": page_size,
            "offsetMark": "*",
            "api_key": _key,
        }
        headers = {"X-API-Key": _key}
        resp = requests.get(
            f"{GOVINFO_BASE}/search", params=params, headers=headers, timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data.get("results", []):
            results.append({
                "title": item.get("title", ""),
                "collection": item.get("collectionCode", ""),
                "date": item.get("dateIssued", ""),
                "agency": item.get("publisher", ""),
                "details_link": item.get("detailsLink", ""),
                "download_url": item.get("download", {}).get("pdfLink", ""),
            })
        return results
    except Exception:
        return []


def search_datacommons(keyword: str, api_key: str = "") -> list[dict]:
    """Query Google Data Commons place search."""
    try:
        params = {"query": keyword, "max_results": 5}
        headers = {}
        _key = api_key or DATACOMMONS_API_KEY
        if _key:
            params["key"] = _key
            headers["X-API-Key"] = _key
        resp = requests.get(
            f"{DATACOMMONS_BASE}/v1/place/search", params=params, headers=headers, timeout=15
        )
        resp.raise_for_status()
        data = resp.json()
        results = []
        for place in data.get("places", []):
            results.append({
                "dcid": place.get("dcid", ""),
                "name": place.get("name", ""),
                "place_type": place.get("type", ""),
                "citation_url": f"https://datacommons.org/place/{place.get('dcid', '')}",
            })
        return results
    except Exception:
        return []


def search_blm_glo(keyword: str, state_abbr: str = "") -> list[dict]:
    """Build a BLM General Land Office search URL for land patents/surveys."""
    _state = state_abbr.upper() if state_abbr else ""
    encoded = requests.utils.quote(keyword.strip())
    search_url = (
        f"{BLM_GLO_BASE}/results/default.aspx#searchTabIndex=0&searchByTypeIndex=0"
        + (f"&st={_state}" if _state else "")
        + f"&mn={encoded}"
    )
    return [{
        "title": f"BLM GLO — {keyword}" + (f" ({_state})" if _state else ""),
        "survey_url": search_url,
        "note": "BLM General Land Office: original land patents and survey plats since 1790s",
    }]


def build_context_block(query: str, govinfo_key: str = "", dc_key: str = "") -> str:
    """Pre-fetch archival context from MCP APIs to inject into Stage 1 prompt."""
    sections = []

    gi = search_govinfo(query, api_key=govinfo_key)
    if gi:
        lines = ["=== GovInfo Archival Results ==="]
        for r in gi:
            lines.append(f"• {r['title']} ({r['date']}) — {r['agency']}")
            if r["details_link"]:
                lines.append(f"  URL: {r['details_link']}")
        sections.append("\n".join(lines))

    dc = search_datacommons(query, api_key=dc_key)
    if dc:
        lines = ["=== DataCommons Places ==="]
        for r in dc:
            lines.append(f"• {r['name']} [{r['place_type']}] — {r['citation_url']}")
        sections.append("\n".join(lines))

    blm = search_blm_glo(query)
    if blm:
        lines = ["=== BLM GLO Land Records ==="]
        for r in blm:
            lines.append(f"• {r['title']}: {r['survey_url']}")
            lines.append(f"  Note: {r['note']}")
        sections.append("\n".join(lines))

    return "\n\n".join(sections) if sections else ""


# ── Response helpers ───────────────────────────────────────────────────────────

def _extract_json(text: str) -> list[dict]:
    """Extract JSON array from model text output."""
    try:
        start = text.find("[")
        end = text.rfind("]") + 1
        if start != -1 and end > start:
            return json.loads(text[start:end])
    except Exception:
        pass
    return []


def _ERROR_RESULT(msg: str) -> list[dict]:
    return [{
        "title": "API Error",
        "agency": "",
        "verified_quote": msg,
        "source_link": "",
        "location_agency": "",
        "coordinates": "",
        "date_range": "",
        "county": "",
        "state": "",
    }]


# ── Hybrid search (two-stage, no grounding tool — clean client) ────────────────

def run_hybrid_search(
    query: str,
    model_id: str,
    api_key: str,
    govinfo_key: str = "",
    dc_key: str = "",
) -> tuple[list[dict], list[str]]:
    """
    Two-stage search using the new google.genai Client SDK.
      Stage 1 — Research prose (plain generate_content, no deprecated tools).
      Stage 2 — JSON extraction from Stage 1 prose.
    Returns (structured_results, grounding_link_strings).
    Grounding tools will be re-added once new SDK grounding API is confirmed.
    """
    print("DEBUG KEY:", repr(api_key))
    client = genai.Client(api_key=api_key.strip())

    FALLBACK = "gemini-2.5-flash"

    # ── Pre-fetch archival context ─────────────────────────────────────────────
    context_block = build_context_block(query, govinfo_key=govinfo_key, dc_key=dc_key)

    stage1_contents = (
        (f"ARCHIVAL CONTEXT (pre-fetched):\n{context_block}\n\n" if context_block else "")
        + f"RESEARCH QUERY: {query}\n\n"
        "Write a thorough research report. For every fact cite its source URL in parentheses. "
        "Include grantor/grantee names, deed dates, case numbers, metes-and-bounds descriptions, "
        "GPS coordinates, county, and state whenever found."
    )

    stage1_cfg = genai.types.GenerateContentConfig(
        system_instruction=HYBRID_SYSTEM_PROMPT,
    )

    # ── Stage 1: research prose ────────────────────────────────────────────────
    try:
        r1 = client.models.generate_content(
            model=model_id,
            contents=stage1_contents,
            config=stage1_cfg,
        )
        prose = r1.text
    except Exception:
        try:
            r1 = client.models.generate_content(
                model=FALLBACK,
                contents=stage1_contents,
                config=stage1_cfg,
            )
            prose = r1.text
        except Exception as exc:
            return _ERROR_RESULT(str(exc)), []

    # ── Stage 2: JSON extraction ───────────────────────────────────────────────
    stage2_prompt = (
        "Extract every distinct record from the research below into a JSON array.\n"
        "Each element must have exactly these keys:\n"
        "  title, agency, verified_quote, source_link, location_agency,\n"
        "  coordinates, date_range, county, state\n\n"
        "Rules:\n"
        "- verified_quote: a direct quote or precise summary from the source\n"
        "- source_link: full URL (https://...)\n"
        "- coordinates: 'lat, lon' decimal format or empty string\n"
        "- Return ONLY the JSON array, no markdown fences.\n\n"
        f"RESEARCH:\n{prose}"
    )

    try:
        r2 = client.models.generate_content(
            model=model_id,
            contents=stage2_prompt,
        )
        structured = _extract_json(r2.text)
        if not structured:
            structured = [{"title": "Parse Error — raw model output",
                           "agency": "", "verified_quote": r2.text,
                           "source_link": "", "location_agency": "",
                           "coordinates": "", "date_range": "", "county": "", "state": ""}]
    except Exception:
        try:
            r2 = client.models.generate_content(
                model=FALLBACK,
                contents=stage2_prompt,
            )
            structured = _extract_json(r2.text)
            if not structured:
                structured = _ERROR_RESULT(r2.text)
        except Exception as exc:
            return _ERROR_RESULT(str(exc)), []

    return structured, []


def run_search_pipeline(
    query: str,
    model_id: str,
    gemini_api_key: str,
    govinfo_api_key: str = "",
    dc_api_key: str = "",
) -> tuple[list[dict], list[str]]:
    """Public wrapper used by the UI layer."""
    return run_hybrid_search(
        query, model_id, gemini_api_key,
        govinfo_key=govinfo_api_key,
        dc_key=dc_api_key,
    )


# ── Streamlit UI ───────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Government Records Search",
        page_icon="🏛️",
        layout="wide",
    )

    # ── Session state defaults ─────────────────────────────────────────────────
    if "gemini_api_key" not in st.session_state:
        st.session_state.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    if "key_saved" not in st.session_state:
        st.session_state.key_saved = bool(st.session_state.gemini_api_key)
    if "govinfo_key" not in st.session_state:
        st.session_state.govinfo_key = os.getenv("GOVINFO_API_KEY", "DEMO_KEY")
    if "dc_api_key" not in st.session_state:
        st.session_state.dc_api_key = os.getenv("DATACOMMONS_API_KEY", "")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "last_results" not in st.session_state:
        st.session_state.last_results = []

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🏛️ GOV Records Search")
        st.caption("Archival + Live Search · Gemini AI")
        st.divider()

        # ── Discovery navigation ───────────────────────────────────────────────
        st.subheader("🧭 Discovery")
        page = st.radio(
            "Navigate",
            ["Search", "Land Records Explorer", "Court Cases", "Historical Maps"],
        )
        st.divider()

        # ── Settings expander ──────────────────────────────────────────────────
        with st.expander("⚙️ Settings", expanded=not st.session_state.key_saved):
            key_input = st.text_input(
                "Gemini API Key",
                type="password",
                placeholder="AIza…",
                value=st.session_state.gemini_api_key,
                help="Get a free key at https://aistudio.google.com/app/apikey",
            )
            if st.button("💾 Save Key", use_container_width=True):
                if key_input.strip():
                    st.session_state.gemini_api_key = key_input.strip()
                    st.session_state.key_saved = True
                    st.success("✅ Key saved for this session!")
                else:
                    st.warning("Please paste a valid API key first.")
            st.divider()
            govinfo_input = st.text_input(
                "GovInfo API Key",
                type="password",
                placeholder="DEMO_KEY or api.data.gov key",
                value=st.session_state.govinfo_key,
                help="Free key → https://api.data.gov/signup",
            )
            if st.button("💾 Save GovInfo Key", use_container_width=True):
                st.session_state.govinfo_key = govinfo_input.strip() or "DEMO_KEY"
                st.success("✅ GovInfo key saved!")
            st.divider()
            dc_key_input = st.text_input(
                "Data Commons API Key",
                type="password",
                placeholder="Get free key at datacommons.org/api",
                value=st.session_state.dc_api_key,
                help="Free key → https://datacommons.org/api",
            )
            if st.button("💾 Save DC Key", use_container_width=True):
                st.session_state.dc_api_key = dc_key_input.strip()
                st.success("✅ Data Commons key saved!")
            if st.session_state.govinfo_key in ("DEMO_KEY", ""):
                st.divider()
                st.caption(
                    "⚠️ GovInfo using `DEMO_KEY` (rate-limited).  \n"
                    "Add `GOVINFO_API_KEY=...` to `.env` for full access."
                )

        if st.session_state.key_saved and st.session_state.gemini_api_key:
            st.success("✅ Gemini key active")
        else:
            st.error("⚠️ No Gemini key — open ⚙️ Settings above")

        st.divider()

        # ── Model selector ─────────────────────────────────────────────────────
        st.markdown("**🤖 AI Model**")
        selected_model_label = st.selectbox(
            "Choose AI Model",
            list(MODEL_OPTIONS.keys()),
        )
        selected_model = MODEL_OPTIONS[selected_model_label]
        st.caption(f"Model ID: `{selected_model}`")
        if "pro" in selected_model:
            st.caption("🔬 Deep mode: extended cross-source reasoning")

        st.divider()
        st.markdown("**Data Sources**")
        st.markdown("🏛️ [GovInfo](https://www.govinfo.gov) — Archival federal documents")
        st.markdown("📊 [DataCommons](https://datacommons.org) — Statistical data")
        st.markdown("🗺️ [BLM GLO Records](https://glorecords.blm.gov) — Land patents & surveys")

    # ── Page routing ───────────────────────────────────────────────────────────
    if page == "Search":
        st.title("🏛️ Government Records Search")
        st.markdown(
            "Queries **GovInfo + DataCommons + BLM GLO** archives via Gemini AI. "
            "Returns verified quotes, source links, agency, location, and metadata."
        )
        st.divider()

        # ── Search input ───────────────────────────────────────────────────────
        query = st.text_input(
            "search_input",
            placeholder="e.g. Edith Mae Cardin Newton deed, 23-cv-04567 court filing, EPA Colorado River",
            label_visibility="collapsed",
        )

        # ── Location filters ───────────────────────────────────────────────────
        st.subheader("📍 Location Filters (Optional)")
        col1, col2, col3 = st.columns(3)
        with col1:
            state_filter = st.text_input("State (e.g. TN)")
        with col2:
            county_filter = st.text_input("County (e.g. Polk County)")
        with col3:
            city_filter = st.text_input("City (optional)")

        location_parts = [state_filter, county_filter, city_filter]
        location_str = " ".join([p for p in location_parts if p])
        enhanced_query = f"{query} {location_str}".strip()

        st.divider()

        # ── Search button ──────────────────────────────────────────────────────
        if st.button("Search Records", type="primary"):
            if not query.strip():
                st.warning("Please enter a search query.")
            elif not st.session_state.gemini_api_key:
                st.error("No Gemini key — open ⚙️ Settings in the sidebar and save your key.")
            else:
                try:
                    with st.spinner("🔎 Searching government records and live indexed sources..."):
                        results, grounding_links = run_search_pipeline(
                            query=enhanced_query,
                            model_id=selected_model,
                            gemini_api_key=st.session_state.gemini_api_key,
                            govinfo_api_key=st.session_state.govinfo_key,
                            dc_api_key=st.session_state.dc_api_key,
                        )
                    st.session_state.last_results = results
                    st.success("Search complete")

                    if results:
                        st.subheader(f"📋 Records found for: *{enhanced_query}*")
                        st.caption(f"{len(results)} result(s)  ·  Model: `{selected_model}`")

                        rows = []
                        for r in results:
                            rows.append({
                                "Title": r.get("title", ""),
                                "Verified Quote": r.get("verified_quote", ""),
                                "Source Link": r.get("source_link", ""),
                                "Location / Agency": (
                                    r.get("location_agency", "") or r.get("agency", "")
                                ),
                                "Date Range": r.get("date_range", ""),
                                "County": r.get("county", ""),
                                "State": r.get("state", ""),
                            })
                        df = pd.DataFrame(rows)
                        st.dataframe(
                            df,
                            column_config={
                                "Title": st.column_config.TextColumn(width="medium"),
                                "Verified Quote": st.column_config.TextColumn(width="large"),
                                "Source Link": st.column_config.LinkColumn(
                                    "Source Link", display_text="Open ↗", width="medium"
                                ),
                                "Location / Agency": st.column_config.TextColumn(width="medium"),
                                "Date Range": st.column_config.TextColumn(width="small"),
                                "County": st.column_config.TextColumn(width="small"),
                                "State": st.column_config.TextColumn(width="small"),
                            },
                            use_container_width=True,
                            hide_index=True,
                        )

                    if grounding_links:
                        st.subheader(f"🌐 Grounding Sources ({len(grounding_links)})")
                        link_cols = st.columns(2)
                        for i, link in enumerate(grounding_links):
                            with link_cols[i % 2]:
                                st.markdown(f"- {link}")

                    map_rows = []
                    for r in results:
                        coord_str = r.get("coordinates", "").strip()
                        if coord_str:
                            try:
                                parts = [p.strip() for p in coord_str.replace(";", ",").split(",")]
                                lat, lon = float(parts[0]), float(parts[1])
                                map_rows.append({"lat": lat, "lon": lon})
                            except (ValueError, IndexError):
                                pass
                    if map_rows:
                        st.subheader("🗺️ Geographic Locations Found")
                        st.map(pd.DataFrame(map_rows), latitude="lat", longitude="lon")

                    _err_titles = {"API Error", "Parse Error — raw model output"}
                    if not any(r.get("title") in _err_titles for r in results):
                        with st.expander("🔩 Raw JSON from Gemini"):
                            st.json(results)

                except Exception as e:
                    st.error(f"Search failed: {str(e)}")

        # ── Chat below results ─────────────────────────────────────────────────
        st.divider()
        st.subheader("💬 Discuss Findings")

        chat_input = st.chat_input("Ask about these results")
        if chat_input:
            st.session_state.chat_history.append(("user", chat_input))
            try:
                chat_client = genai.Client(api_key=st.session_state.gemini_api_key.strip())
                context = (
                    str(st.session_state.last_results)
                    if st.session_state.last_results
                    else "No search results yet."
                )
                chat_response = chat_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=(
                        "You are assisting with government records research.\n\n"
                        f"Context:\n{context}\n\n"
                        f"User question:\n{chat_input}\n\n"
                        "Provide a clear, factual answer based on the data when possible."
                    ),
                )
                st.session_state.chat_history.append(("assistant", chat_response.text))
            except Exception as e:
                st.error(str(e))

        for role, msg in st.session_state.chat_history:
            if role == "user":
                st.markdown(f"**You:** {msg}")
            else:
                st.markdown(f"**Assistant:** {msg}")

    elif page == "Land Records Explorer":
        st.title("🗺️ Land Records Explorer")
        st.markdown(
            "Search historical land patents, deed books, and survey plats. "
            "Uses **BLM GLO**, **GovInfo**, and **Gemini AI** to surface primary source records."
        )
        st.divider()

        lr_col1, lr_col2 = st.columns([3, 1])
        with lr_col1:
            lr_name = st.text_input("Grantor or Grantee Name", placeholder="e.g. Edith Mae Cardin Newton")
        with lr_col2:
            lr_state = st.text_input("State Abbr.", placeholder="e.g. TN", max_chars=2)

        lr_col3, lr_col4 = st.columns(2)
        with lr_col3:
            lr_county = st.text_input("County", placeholder="e.g. Polk County")
        with lr_col4:
            lr_record_type = st.selectbox(
                "Record Type",
                ["All", "Deed / Conveyance", "Land Patent", "Survey Plat", "Tax Roll", "Probate"],
            )

        lr_query_parts = [lr_name, lr_county, lr_state]
        if lr_record_type != "All":
            lr_query_parts.append(lr_record_type)
        lr_query = " ".join([p for p in lr_query_parts if p]).strip()

        # ── Direct source links ────────────────────────────────────────────────
        if lr_state.upper() == "TN" or lr_county.lower().endswith("county"):
            st.subheader("� Quick Source Links")
            tn_cols = st.columns(3)
            with tn_cols[0]:
                st.markdown("🏛️ [Tennessee Trustee](https://www.tennesseetrustee.org)")
                st.caption("Tax & property lookup")
            with tn_cols[1]:
                st.markdown("📜 [TN Secretary of State](https://sos.tn.gov)")
                st.caption("Business & UCC filings")
            with tn_cols[2]:
                blm_encoded = requests.utils.quote(lr_name.strip()) if lr_name else ""
                blm_state = lr_state.upper() if lr_state else ""
                blm_url = (
                    f"https://glorecords.blm.gov/results/default.aspx"
                    f"#searchTabIndex=0&searchByTypeIndex=0"
                    + (f"&st={blm_state}" if blm_state else "")
                    + (f"&mn={blm_encoded}" if blm_encoded else "")
                )
                st.markdown(f"🗺️ [BLM GLO Records]({blm_url})")
                st.caption("Land patents & surveys since 1790s")

        st.divider()

        if st.button("🔍 Search Land Records", type="primary"):
            if not lr_query.strip():
                st.warning("Enter at least a name or county to search.")
            elif not st.session_state.gemini_api_key:
                st.error("No Gemini key — open ⚙️ Settings in the sidebar.")
            else:
                try:
                    with st.spinner("Searching land records..."):
                        results, _ = run_search_pipeline(
                            query=lr_query + " deed land record patent survey",
                            model_id=selected_model,
                            gemini_api_key=st.session_state.gemini_api_key,
                            govinfo_api_key=st.session_state.govinfo_key,
                            dc_api_key=st.session_state.dc_api_key,
                        )
                    st.session_state.last_results = results
                    st.success(f"{len(results)} record(s) found")

                    rows = []
                    for r in results:
                        rows.append({
                            "Title": r.get("title", ""),
                            "Verified Quote": r.get("verified_quote", ""),
                            "Source Link": r.get("source_link", ""),
                            "Agency": r.get("agency", "") or r.get("location_agency", ""),
                            "Date Range": r.get("date_range", ""),
                            "County": r.get("county", ""),
                            "State": r.get("state", ""),
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(
                        df,
                        column_config={
                            "Title": st.column_config.TextColumn(width="medium"),
                            "Verified Quote": st.column_config.TextColumn(width="large"),
                            "Source Link": st.column_config.LinkColumn("Source", display_text="Open ↗"),
                            "Agency": st.column_config.TextColumn(width="medium"),
                            "Date Range": st.column_config.TextColumn(width="small"),
                            "County": st.column_config.TextColumn(width="small"),
                            "State": st.column_config.TextColumn(width="small"),
                        },
                        use_container_width=True,
                        hide_index=True,
                    )

                    map_rows = []
                    for r in results:
                        coord_str = r.get("coordinates", "").strip()
                        if coord_str:
                            try:
                                parts = [p.strip() for p in coord_str.replace(";", ",").split(",")]
                                lat, lon = float(parts[0]), float(parts[1])
                                map_rows.append({"lat": lat, "lon": lon})
                            except (ValueError, IndexError):
                                pass
                    if map_rows:
                        st.subheader("🗺️ Locations on Map")
                        st.map(pd.DataFrame(map_rows), latitude="lat", longitude="lon")

                except Exception as e:
                    st.error(f"Search failed: {str(e)}")

    elif page == "Court Cases":
        st.title("⚖️ Court Case Discovery")
        st.markdown(
            "Search federal and state court filings using **CourtListener**, **PACER**, "
            "and **Gemini AI** live search. Covers civil, chancery, probate, and boundary disputes."
        )
        st.divider()

        cc_col1, cc_col2 = st.columns([3, 1])
        with cc_col1:
            cc_party = st.text_input("Party Name or Case Number", placeholder="e.g. Newton v. Smith or 23-cv-04567")
        with cc_col2:
            cc_state = st.text_input("State", placeholder="e.g. TN", max_chars=2)

        cc_col3, cc_col4 = st.columns(2)
        with cc_col3:
            cc_county = st.text_input("County", placeholder="e.g. Polk County")
        with cc_col4:
            cc_court_type = st.selectbox(
                "Court Type",
                ["All", "Federal District Court", "Chancery Court", "Probate Court", "Circuit Court", "Appeals"],
            )

        cc_col5, cc_col6 = st.columns(2)
        with cc_col5:
            cc_year_start = st.number_input("Year From", min_value=1800, max_value=2025, value=1900, step=1)
        with cc_col6:
            cc_year_end = st.number_input("Year To", min_value=1800, max_value=2025, value=2025, step=1)

        # ── Quick source links ─────────────────────────────────────────────────
        st.subheader("📎 Quick Source Links")
        cl_cols = st.columns(4)
        with cl_cols[0]:
            st.markdown("⚖️ [CourtListener](https://www.courtlistener.com)")
            st.caption("Federal + state opinions")
        with cl_cols[1]:
            st.markdown("📄 [PACER](https://pacer.uscourts.gov)")
            st.caption("Federal court filings")
        with cl_cols[2]:
            st.markdown("🏛️ [TN Courts](https://www.tncourts.gov)")
            st.caption("Tennessee court system")
        with cl_cols[3]:
            st.markdown("📜 [GovInfo](https://www.govinfo.gov)")
            st.caption("Federal legal documents")

        st.divider()

        cc_query_parts = [cc_party, cc_county, cc_state]
        if cc_court_type != "All":
            cc_query_parts.append(cc_court_type)
        cc_query_parts.append(f"{cc_year_start}-{cc_year_end}")
        cc_query = " ".join([p for p in cc_query_parts if p]).strip()

        if st.button("🔍 Search Court Records", type="primary"):
            if not cc_party.strip():
                st.warning("Enter a party name or case number to search.")
            elif not st.session_state.gemini_api_key:
                st.error("No Gemini key — open ⚙️ Settings in the sidebar.")
            else:
                try:
                    with st.spinner("Searching court records..."):
                        results, _ = run_search_pipeline(
                            query=cc_query + " court filing case record",
                            model_id=selected_model,
                            gemini_api_key=st.session_state.gemini_api_key,
                            govinfo_api_key=st.session_state.govinfo_key,
                            dc_api_key=st.session_state.dc_api_key,
                        )
                    st.session_state.last_results = results
                    st.success(f"{len(results)} record(s) found")

                    rows = []
                    for r in results:
                        rows.append({
                            "Title": r.get("title", ""),
                            "Verified Quote": r.get("verified_quote", ""),
                            "Source Link": r.get("source_link", ""),
                            "Court / Agency": r.get("agency", "") or r.get("location_agency", ""),
                            "Date Range": r.get("date_range", ""),
                            "County": r.get("county", ""),
                            "State": r.get("state", ""),
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(
                        df,
                        column_config={
                            "Title": st.column_config.TextColumn(width="medium"),
                            "Verified Quote": st.column_config.TextColumn(width="large"),
                            "Source Link": st.column_config.LinkColumn("Source", display_text="Open ↗"),
                            "Court / Agency": st.column_config.TextColumn(width="medium"),
                            "Date Range": st.column_config.TextColumn(width="small"),
                            "County": st.column_config.TextColumn(width="small"),
                            "State": st.column_config.TextColumn(width="small"),
                        },
                        use_container_width=True,
                        hide_index=True,
                    )

                except Exception as e:
                    st.error(f"Search failed: {str(e)}")

    elif page == "Historical Maps":
        st.title("🗺️ Historical Maps")
        st.markdown(
            "Explore USGS topographic maps, BLM survey plats, and historical county maps. "
            "Enter a location to surface direct links to map repositories and Gemini-researched map records."
        )
        st.divider()

        hm_col1, hm_col2, hm_col3 = st.columns(3)
        with hm_col1:
            hm_state = st.text_input("State", placeholder="e.g. Tennessee")
        with hm_col2:
            hm_county = st.text_input("County", placeholder="e.g. Polk County")
        with hm_col3:
            hm_year = st.text_input("Approx. Year / Era", placeholder="e.g. 1890 or 1800s")

        hm_map_type = st.selectbox(
            "Map Type",
            ["All", "USGS Topographic", "BLM Survey Plat", "County Plat Map", "Township & Range", "Sanborn Fire Insurance"],
        )

        # ── Direct map repository links ────────────────────────────────────────
        st.subheader("📎 Map Repositories")
        repo_cols = st.columns(4)
        with repo_cols[0]:
            usgs_state = hm_state.replace(" ", "+") if hm_state else ""
            usgs_url = f"https://ngmdb.usgs.gov/topoview/viewer/#4/39.99/-100.02" if not usgs_state else f"https://ngmdb.usgs.gov/topoview/viewer/"
            st.markdown(f"🏔️ [USGS TopoView]({usgs_url})")
            st.caption("Historical topo maps 1880s–2000s")
        with repo_cols[1]:
            blm_state_abbr = hm_state[:2].upper() if hm_state else ""
            blm_map_url = (
                f"https://glorecords.blm.gov/results/default.aspx"
                f"#searchTabIndex=2&searchByTypeIndex=0"
                + (f"&st={blm_state_abbr}" if blm_state_abbr else "")
            )
            st.markdown(f"🗺️ [BLM GLO Survey Plats]({blm_map_url})")
            st.caption("Original township/range surveys")
        with repo_cols[2]:
            st.markdown("🏛️ [David Rumsey Map Collection](https://www.davidrumsey.com)")
            st.caption("Historical maps 1500s–present")
        with repo_cols[3]:
            st.markdown("📚 [Library of Congress Maps](https://www.loc.gov/maps/)")
            st.caption("Sanborn + county atlases")

        st.divider()

        hm_query_parts = [hm_state, hm_county, hm_year]
        if hm_map_type != "All":
            hm_query_parts.append(hm_map_type)
        hm_query = " ".join([p for p in hm_query_parts if p]).strip()

        if st.button("🔍 Search Historical Maps", type="primary"):
            if not hm_query.strip():
                st.warning("Enter at least a state or county to search.")
            elif not st.session_state.gemini_api_key:
                st.error("No Gemini key — open ⚙️ Settings in the sidebar.")
            else:
                try:
                    with st.spinner("Searching historical map records..."):
                        results, _ = run_search_pipeline(
                            query=hm_query + " historical map survey plat topographic",
                            model_id=selected_model,
                            gemini_api_key=st.session_state.gemini_api_key,
                            govinfo_api_key=st.session_state.govinfo_key,
                            dc_api_key=st.session_state.dc_api_key,
                        )
                    st.session_state.last_results = results
                    st.success(f"{len(results)} record(s) found")

                    rows = []
                    for r in results:
                        rows.append({
                            "Title": r.get("title", ""),
                            "Description": r.get("verified_quote", ""),
                            "Source Link": r.get("source_link", ""),
                            "Repository": r.get("agency", "") or r.get("location_agency", ""),
                            "Date Range": r.get("date_range", ""),
                            "County": r.get("county", ""),
                            "State": r.get("state", ""),
                        })
                    df = pd.DataFrame(rows)
                    st.dataframe(
                        df,
                        column_config={
                            "Title": st.column_config.TextColumn(width="medium"),
                            "Description": st.column_config.TextColumn(width="large"),
                            "Source Link": st.column_config.LinkColumn("Source", display_text="Open ↗"),
                            "Repository": st.column_config.TextColumn(width="medium"),
                            "Date Range": st.column_config.TextColumn(width="small"),
                            "County": st.column_config.TextColumn(width="small"),
                            "State": st.column_config.TextColumn(width="small"),
                        },
                        use_container_width=True,
                        hide_index=True,
                    )

                    map_rows = []
                    for r in results:
                        coord_str = r.get("coordinates", "").strip()
                        if coord_str:
                            try:
                                parts = [p.strip() for p in coord_str.replace(";", ",").split(",")]
                                lat, lon = float(parts[0]), float(parts[1])
                                map_rows.append({"lat": lat, "lon": lon})
                            except (ValueError, IndexError):
                                pass
                    if map_rows:
                        st.subheader("📍 Locations on Map")
                        st.map(pd.DataFrame(map_rows), latitude="lat", longitude="lon")

                except Exception as e:
                    st.error(f"Search failed: {str(e)}")


if __name__ == "__main__":
    main()
