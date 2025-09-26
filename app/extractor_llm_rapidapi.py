# file: extractor_llm_rapidapi.py
"""
TikTok → Restaurant Name Extractor (3-stage cascade)

Stages
------
1) Caption LLM (also scores POI/Author candidates up front)
   - LLM returns:
       text: { restaurant_names[], confidence, notes }
       candidates: [{ name, source: "poi"|"author", confidence, reason }]
   - If text.restaurant_names == [], clamp text.confidence = 0.0.
   - Accept (method="description") only if names present AND confidence >= threshold.

2) Audio fallback (download music play URL → transcribe → LLM on transcript)
   - If transcript LLM returns any names (empty => clamp 0.0), accept (method="audio").

3) POI/Author fallback
   - Choose highest-confidence candidate from Stage-1 candidates (no new LLM call).
   - method = "poi" or "author".

Output JSON
-----------
{
  success: bool,
  method: "description" | "audio" | "poi" | "author" | "none",
  confidence: float,
  restaurant_names: string[],
  addresses: string[],
  description: string,
  transcript: string,        # only when method == "audio"
  author: string,
  video_duration: int,
  video_id: string,
  expanded_url: string,
  poi: { name, address, city, country, id, category },
  llm: { model, notes, preprocess_hashtags },
  stt: { model, file },      # only if audio was used
  steps: {
    desc_confidence,
    audio_confidence,
    threshold,
    audio_triggered,
    candidate_top
  },
  desc_result: {...},        # Stage-1 text block
  audio_result: {...},       # Stage-2 results
  candidates: [...]          # Stage-1 candidate scoring list
}

Secrets
-------
Provide via environment variables or flags:
- RAPIDAPI_KEY
- OPENAI_API_KEY

CLI
---
python extractor_llm_rapidapi.py https://www.tiktok.com/@user/video/7312...
python extractor_llm_rapidapi.py --threshold 0.8 --json https://www.tiktok.com/@user/video/...
python extractor_llm_rapidapi.py --model gpt-5 --stt-model gpt-4o-transcribe <url>
python extractor_llm_rapidapi.py --rapidapi-key ... --openai-key ...

Notes
-----
- Confidence is forcibly set to 0.0 when no names are extracted.
- Caption acceptance requires (names_present AND confidence >= threshold).
"""

import os
import re
import sys
import json
import time
import argparse
import pathlib
import urllib.parse
import requests
from typing import Optional, List, Dict, Any


class TikTokRestaurantExtractor:
    def __init__(
        self,
        rapidapi_key: Optional[str] = None,
        openai_key: Optional[str] = None,
        openai_model: Optional[str] = None,
        stt_model: Optional[str] = None,
    ):
        # === KEYS: read from args or env ===
        self.rapidapi_key = rapidapi_key or os.getenv('RAPIDAPI_KEY')
        self.openai_api_key = openai_key or os.getenv('OPENAI_API_KEY')

        # RapidAPI endpoints
        self.rapidapi_host = "tiktok-api23.p.rapidapi.com"
        self.post_detail_url = f"https://{self.rapidapi_host}/api/post/detail"
        self.music_download_url = f"https://{self.rapidapi_host}/api/download/music"

        # OpenAI models/endpoints
        self.openai_model = openai_model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
        self.stt_model = stt_model or os.getenv("OPENAI_STT_MODEL", "gpt-4o-transcribe")
        self.openai_chat_url = "https://api.openai.com/v1/chat/completions"
        self.openai_stt_url = "https://api.openai.com/v1/audio/transcriptions"

        if not self.rapidapi_key:
            raise RuntimeError("RAPIDAPI_KEY missing. Set env or pass --rapidapi-key.")
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY missing. Set env or pass --openai-key.")

    # -----------------------------
    # Utils
    # -----------------------------
    def _http_raise_detail(self, r: requests.Response, context: str):
        txt = r.text
        snippet = txt if len(txt) < 1200 else txt[:1200] + "...[truncated]"
        raise requests.HTTPError(f"{context} | {r.request.method} {r.url} -> HTTP {r.status_code}\nResponse: {snippet}")

    def _require(self, cond: bool, msg: str):
        if not cond:
            raise RuntimeError(msg)

    # -----------------------------
    # URL/ID helpers
    # -----------------------------
    def expand_short_url(self, short_url: str) -> str:
        try:
            if "@" in short_url and "/video/" in short_url:
                expanded_url = short_url
            else:
                try:
                    resp = requests.head(short_url, allow_redirects=True, timeout=15)
                    expanded_url = resp.url or short_url
                except Exception:
                    resp = requests.get(short_url, allow_redirects=True, timeout=15)
                    expanded_url = getattr(resp, "url", short_url) or short_url
            if "?" in expanded_url:
                expanded_url = expanded_url.split("?", 1)[0]
            return expanded_url
        except Exception as e:
            raise RuntimeError(f"URL expand failed for {short_url}: {e}")

    def extract_video_id(self, tiktok_url: str) -> str:
        url = self.expand_short_url(tiktok_url)
        m = re.search(r"/video/(\d+)", url)
        if m:
            return m.group(1)
        m = re.search(r"(?:item_id|video_id)=(\d+)", url)
        if m:
            return m.group(1)
        raise ValueError(f"Could not find video ID in URL: {url}")

    # -----------------------------
    # Internal: fetch itemStruct
    # -----------------------------
    def _get_item_struct(self, tiktok_url: str) -> Dict[str, Any]:
        video_id = self.extract_video_id(tiktok_url)
        headers = {"x-rapidapi-key": self.rapidapi_key, "x-rapidapi-host": self.rapidapi_host}
        params = {"videoId": video_id}
        r = requests.get(self.post_detail_url, headers=headers, params=params, timeout=30)
        if not r.ok:
            self._http_raise_detail(r, "RapidAPI post/detail failed")
        js = r.json()
        item_struct = (js.get("itemInfo", {}) or {}).get("itemStruct", {}) or {}
        if not item_struct:
            raise RuntimeError(f"post/detail empty itemStruct for video_id={video_id} | raw={str(js)[:500]}")
        return item_struct

    # -----------------------------
    # POI normalization
    # -----------------------------
    def _extract_poi_fields(self, item_struct: Dict[str, Any]) -> Dict[str, str]:
        poi_raw = item_struct.get("poi") or {}
        if isinstance(poi_raw, list) and poi_raw:
            poi_raw = poi_raw[0]
        if not isinstance(poi_raw, dict):
            poi_raw = {}
        content_loc = item_struct.get("contentLocation") or {}
        if not isinstance(content_loc, dict):
            content_loc = {}

        def first(*vals):
            for v in vals:
                if isinstance(v, str) and v.strip():
                    return v.strip()
            return ""

        name = first(poi_raw.get("name"), poi_raw.get("poiName"), poi_raw.get("locationName"), content_loc.get("name"))
        address = first(poi_raw.get("address"), poi_raw.get("fullAddress"), content_loc.get("address"))
        city = first(
            poi_raw.get("city"),
            (poi_raw.get("addressInfo") or {}).get("city") if isinstance(poi_raw.get("addressInfo"), dict) else "",
            content_loc.get("city"),
        )
        country = first(
            poi_raw.get("country"),
            (poi_raw.get("addressInfo") or {}).get("country") if isinstance(poi_raw.get("addressInfo"), dict) else "",
            content_loc.get("country"),
        )
        category = first(poi_raw.get("category"), poi_raw.get("poiType"), poi_raw.get("ttTypeName"))

        poi_id = ""
        for k in ("id", "poiId", "poi_id"):
            v = poi_raw.get(k)
            if v:
                poi_id = str(v)
                break

        return {"name": name, "address": address, "city": city, "country": country, "id": poi_id, "category": category}

    # -----------------------------
    # Author cleanup → candidate name
    # -----------------------------
    def _author_to_candidate(self, author: str) -> str:
        s = author.strip().lstrip("@")
        s = re.sub(r"[_\-.]+", " ", s)
        s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
        words = [w for w in s.split() if w]
        if not words:
            return author.strip().lstrip("@")
        return " ".join(w.capitalize() for w in words)

    # -----------------------------
    # Caption / Metadata
    # -----------------------------
    def get_video_metadata(self, tiktok_url: str) -> Dict:
        item_struct = self._get_item_struct(tiktok_url)
        description = (item_struct.get("desc") or "").strip()
        author = ((item_struct.get("author") or {}).get("uniqueId") or "").strip()
        duration = ((item_struct.get("video") or {}).get("duration") or 0) or 0
        poi = self._extract_poi_fields(item_struct)
        return {
            "description": description,
            "author": author,
            "video_id": self.extract_video_id(tiktok_url),
            "duration": duration,
            "expanded_url": self.expand_short_url(tiktok_url),
            "poi": poi,
        }

    # -----------------------------
    # Audio link (download/music → fallback to itemStruct.music.playUrl)
    # -----------------------------
    def get_audio_play_url(self, tiktok_url: str) -> str:
        expanded = self.expand_short_url(tiktok_url)
        headers = {"x-rapidapi-key": self.rapidapi_key, "x-rapidapi-host": self.rapidapi_host}
        params = {"url": expanded}

        r = requests.get(self.music_download_url, headers=headers, params=params, timeout=30)
        if not r.ok:
            self._http_raise_detail(r, "RapidAPI download/music failed")
        js = r.json()

        candidates = [
            ((js.get("data") or {}).get("play") or "").strip(),
            ((js.get("data") or {}).get("url") or "").strip(),
            (js.get("play") or "").strip(),
            (js.get("url") or "").strip(),
        ]
        for c in candidates:
            if c:
                return c

        # Fallback: post/detail.music.*
        item_struct = self._get_item_struct(tiktok_url)
        music = (item_struct.get("music") or {})
        for key in ("playUrl", "play_url", "url", "downloadAddr", "downloadUrl"):
            val = music.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

        raise RuntimeError(f"download/music had no usable link and music.playUrl missing. raw={str(js)[:500]}")

    # -----------------------------
    # Download audio
    # -----------------------------
    def download_audio(self, play_url: str, outdir: str = "downloads", filename: Optional[str] = None) -> str:
        out_dir = pathlib.Path(outdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = filename or pathlib.PurePosixPath(urllib.parse.urlparse(play_url).path).name or f"audio_{int(time.time())}.mp3"
        if not name.endswith(".mp3"):
            name += ".mp3"
        dest = out_dir / name

        with requests.get(
            play_url,
            headers={"User-Agent": "Mozilla/5.0"},
            stream=True,
            timeout=120,
            allow_redirects=True,
        ) as r:
            if not r.ok:
                self._http_raise_detail(r, "Audio download failed")
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

        size = dest.stat().st_size
        self._require(size > 0, f"Downloaded file is empty: {dest}")
        return str(dest)

    # -----------------------------
    # Addresses (regex-only)
    # -----------------------------
    def extract_addresses(self, text: str) -> List[str]:
        if not text:
            return []
        patterns = [
            r"\b\d+\s+[A-Za-z0-9\.\-'\s]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct)\b",
            r"\b\d+\s+[A-Za-z0-9\.\-'\s]+,\s*[A-Za-z\.\-'\s]+,?\s*\d{5}(?:-\d{4})?\b",
            r"\b[A-Za-z\.\-'\s]+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln)\s*,\s*[A-Za-z\.\-'\s]+\b",
        ]
        results: List[str] = []
        for p in patterns:
            results.extend(re.findall(p, text, flags=re.IGNORECASE))
        return sorted(set(results))

    # -----------------------------
    # Hashtag normalization (off by default)
    # -----------------------------
    def _normalize_hashtags(self, text: str) -> str:
        def split_camel(s: str) -> str:
            return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)

        def repl(m):
            word = m.group(1)
            word = word.replace("_", " ")
            word = re.sub(r"[^A-Za-z0-9\s]", "", word)
            return split_camel(word)

        return re.sub(r"#([A-Za-z0-9_]+)", repl, text)

    # -----------------------------
    # LLM extraction WITH candidate scoring (caption stage)
    # -----------------------------
    def _llm_extract_with_candidates(self, text: str, candidates: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Returns:
        {
          "text": { "restaurant_names": [...], "confidence": 0..1, "notes": "..." },
          "candidates": [ { "name": "...", "source": "poi"|"author", "confidence": 0..1, "reason": "..." }, ... ]
        }
        """
        headers = {"Authorization": f"Bearer {self.openai_api_key}", "Content-Type": "application/json"}
        system_msg = (
            "You are a precise extractor. You will receive TEXT and CANDIDATE NAMES.\n"
            "Task A (TEXT ONLY): Extract restaurant/food venue names that appear in the TEXT. Do not guess.\n"
            "Task B (CANDIDATES): For each candidate name provided, score how likely it is to be the venue for this post, "
            "based on the TEXT semantics and typical venue naming, even if the name does not appear verbatim in the text.\n"
            "Rules:\n"
            "  • TEXT extraction must only include names present in the TEXT (hashtags count; ignore @usernames unless a business name).\n"
            "  • If TEXT extraction yields an empty list, set its confidence to 0.0 and explain why in notes.\n"
            "  • Candidate scores are independent of Task A; always return a score 0..1 with a short reason.\n"
            "Return strict JSON with keys: text, candidates."
        )
        user_payload = {"text": text, "candidates": candidates, "instructions": "Return JSON only."}
        payload = {
            "model": self.openai_model,
            "temperature": 1,  # lower randomness for extraction
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }

        r = requests.post(self.openai_chat_url, headers=headers, data=json.dumps(payload), timeout=60)
        if not r.ok:
            self._http_raise_detail(r, "OpenAI ChatCompletions (caption+candidates) failed")

        try:
            content = r.json()["choices"][0]["message"]["content"]
            res = json.loads(content)
        except Exception as e:
            raise RuntimeError(f"OpenAI LLM JSON parse error: {e} | raw={r.text[:800]}")

        # Normalize + clamp
        text_block = (res.get("text") or {})
        names = text_block.get("restaurant_names") or []
        if not isinstance(names, list):
            names = []
        if not names:
            text_block["confidence"] = 0.0
        res["text"] = {
            "restaurant_names": names,
            "confidence": float(text_block.get("confidence", 0.0) or 0.0),
            "notes": text_block.get("notes", ""),
        }

        cand_list = res.get("candidates") or []
        norm_cands = []
        for c in cand_list:
            name = (c.get("name") or "").strip()
            source = (c.get("source") or "").strip() or "unknown"
            conf = float(c.get("confidence", 0.0) or 0.0)
            reason = (c.get("reason") or "").strip()
            if name:
                norm_cands.append({"name": name, "source": source, "confidence": conf, "reason": reason})
        res["candidates"] = norm_cands
        return res

    # -----------------------------
    # LLM extraction over arbitrary text (audio transcript stage)
    # -----------------------------
    def _llm_extract_from_text_only(self, text: str) -> Dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.openai_api_key}", "Content-Type": "application/json"}
        system_msg = (
            "You are a precise extractor. From the GIVEN TEXT ONLY, extract restaurant/food venue names.\n"
            "Rules:\n"
            "  • Only names present in the TEXT (hashtags count; ignore @usernames unless a business name).\n"
            "  • If none, return an empty list and confidence 0.0 with a brief note.\n"
            "Return strict JSON with keys: restaurant_names (string[]), confidence (0..1), notes (string)."
        )
        user_msg = f"Text:\n---\n{text}\n---\nReturn JSON only."

        payload = {
            "model": self.openai_model,
            "temperature": 1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }

        r = requests.post(self.openai_chat_url, headers=headers, data=json.dumps(payload), timeout=60)
        if not r.ok:
            self._http_raise_detail(r, "OpenAI ChatCompletions (transcript only) failed")
        try:
            content = r.json()["choices"][0]["message"]["content"]
            res = json.loads(content)
        except Exception as e:
            raise RuntimeError(f"OpenAI LLM JSON parse error: {e} | raw={r.text[:800]}")

        names = res.get("restaurant_names") or []
        if not isinstance(names, list):
            names = []
        if not names:
            res["confidence"] = 0.0
        return {
            "restaurant_names": names,
            "confidence": float(res.get("confidence", 0.0) or 0.0),
            "notes": res.get("notes", ""),
        }

    # -----------------------------
    # STT: local file
    # -----------------------------
    def transcribe_audio_file(self, filepath: str, stt_model: Optional[str] = None) -> str:
        model = stt_model or self.stt_model
        headers = {"Authorization": f"Bearer {self.openai_api_key}"}
        path = pathlib.Path(filepath)
        self._require(path.exists(), f"File not found: {filepath}")
        mime = "audio/mpeg" if path.suffix.lower() in (".mp3", ".mpeg") else "application/octet-stream"

        with open(path, "rb") as f:
            files = {"file": (path.name, f, mime)}
            data = {"model": model}
            r = requests.post(self.openai_stt_url, headers=headers, files=files, data=data, timeout=300)
            if not r.ok:
                self._http_raise_detail(r, "OpenAI STT transcribe failed")
            try:
                js = r.json()
                text = (js.get("text") or "").strip()
                self._require(bool(text), f"STT returned empty transcript for {filepath}")
                return text
            except Exception as e:
                raise RuntimeError(f"OpenAI STT parse error: {e} | raw={r.text[:800]}")

    # -----------------------------
    # E2E transcribe from TikTok URL
    # -----------------------------
    def transcribe_tiktok_audio(self, tiktok_url: str, outdir: str = "downloads", stt_model: Optional[str] = None) -> Dict[str, str]:
        play = self.get_audio_play_url(tiktok_url)
        try:
            vid = self.extract_video_id(tiktok_url)
        except Exception:
            vid = None
        fname = f"{vid}.mp3" if vid else None
        local = self.download_audio(play, outdir=outdir, filename=fname)
        text = self.transcribe_audio_file(local, stt_model=stt_model)
        return {"file": local, "transcript": text}

    # -----------------------------
    # Helpers: candidate selection/summary
    # -----------------------------
    def _pick_best_candidate(self, cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not cands:
            return None
        return sorted(cands, key=lambda c: (-float(c.get("confidence", 0.0) or 0.0), c.get("name", "")))[0]

    def _top_candidate(self, cands: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return self._pick_best_candidate(cands)

    # -----------------------------
    # Single-entry 3-stage cascade
    # -----------------------------
    def run_cascade(self, tiktok_url: str, threshold: float = 0.75, preprocess: bool = False, outdir: str = "downloads") -> Dict:
        meta = self.get_video_metadata(tiktok_url)
        desc = meta.get("description", "") or ""
        author = meta.get("author", "") or ""
        poi = meta.get("poi", {}) or {}

        # Build candidates once (sent in the FIRST LLM call)
        candidates: List[Dict[str, str]] = []
        if poi.get("name"):
            candidates.append({"name": poi["name"], "source": "poi"})
        if author:
            candidates.append({"name": self._author_to_candidate(author), "source": "author"})

        text_for_llm = self._normalize_hashtags(desc) if preprocess else desc
        stage1 = self._llm_extract_with_candidates(text_for_llm, candidates)

        # TEXT extraction result (with clamp already applied)
        text_block = stage1["text"]
        desc_names = text_block.get("restaurant_names", [])
        desc_conf = float(text_block.get("confidence", 0.0) or 0.0)
        desc_addresses = self.extract_addresses(desc)

        # Accept caption ONLY if names present AND confidence >= threshold
        accept_caption = bool(desc_names) and (desc_conf >= threshold)
        if accept_caption:
            return {
                "success": True,
                "method": "description",
                "confidence": desc_conf,
                "restaurant_names": desc_names,
                "addresses": desc_addresses,
                "description": desc,
                "transcript": "",
                "author": meta.get("author", ""),
                "video_duration": meta.get("duration", 0),
                "video_id": meta.get("video_id", ""),
                "expanded_url": meta.get("expanded_url", ""),
                "poi": poi,
                "llm": {"model": self.openai_model, "notes": text_block.get("notes", ""), "preprocess_hashtags": preprocess},
                "stt": {},
                "steps": {
                    "desc_confidence": desc_conf,
                    "audio_confidence": None,
                    "threshold": threshold,
                    "audio_triggered": False,
                    "candidate_top": self._top_candidate(stage1.get("candidates", [])),
                },
                "desc_result": text_block,
                "audio_result": {},
                "candidates": stage1.get("candidates", []),
            }

        # Otherwise, try AUDIO
        e2e = self.transcribe_tiktok_audio(tiktok_url, outdir=outdir, stt_model=self.stt_model)
        transcript = e2e["transcript"]
        stage2 = self._llm_extract_from_text_only(transcript)
        audio_names = stage2.get("restaurant_names", [])
        audio_conf = float(stage2.get("confidence", 0.0) or 0.0)
        audio_addresses = self.extract_addresses(transcript)

        if audio_names:
            return {
                "success": True,
                "method": "audio",
                "confidence": audio_conf,
                "restaurant_names": audio_names,
                "addresses": audio_addresses,
                "description": desc,
                "transcript": transcript,
                "author": meta.get("author", ""),
                "video_duration": meta.get("duration", 0),
                "video_id": meta.get("video_id", ""),
                "expanded_url": meta.get("expanded_url", ""),
                "poi": poi,
                "llm": {"model": self.openai_model, "notes": stage2.get("notes", ""), "preprocess_hashtags": preprocess},
                "stt": {"model": self.stt_model, "file": e2e.get("file", "")},
                "steps": {
                    "desc_confidence": desc_conf,
                    "audio_confidence": audio_conf,
                    "threshold": threshold,
                    "audio_triggered": True,
                    "candidate_top": self._top_candidate(stage1.get("candidates", [])),
                },
                "desc_result": text_block,
                "audio_result": stage2,
                "candidates": stage1.get("candidates", []),
            }

        # Stage 3: choose best candidate from Stage-1
        best = self._pick_best_candidate(stage1.get("candidates", []))
        if best:
            method = best["source"]  # "poi" or "author"
            return {
                "success": True,
                "method": method,
                "confidence": float(best.get("confidence", 0.0) or 0.0),
                "restaurant_names": [best["name"]],
                "addresses": [],  # unknown in candidate-only path
                "description": desc,
                "transcript": "",
                "author": meta.get("author", ""),
                "video_duration": meta.get("duration", 0),
                "video_id": meta.get("video_id", ""),
                "expanded_url": meta.get("expanded_url", ""),
                "poi": poi,
                "llm": {"model": self.openai_model, "notes": best.get("reason", ""), "preprocess_hashtags": preprocess},
                "stt": {},
                "steps": {
                    "desc_confidence": desc_conf,
                    "audio_confidence": audio_conf,
                    "threshold": threshold,
                    "audio_triggered": True,
                    "candidate_top": best,
                },
                "desc_result": text_block,
                "audio_result": stage2,
                "candidates": stage1.get("candidates", []),
            }

        # Nothing found anywhere
        return {
            "success": True,
            "method": "none",
            "confidence": 0.0,
            "restaurant_names": [],
            "addresses": [],
            "description": desc,
            "transcript": transcript if 'transcript' in locals() else "",
            "author": meta.get("author", ""),
            "video_duration": meta.get("duration", 0),
            "video_id": meta.get("video_id", ""),
            "expanded_url": meta.get("expanded_url", ""),
            "poi": poi,
            "llm": {"model": self.openai_model, "notes": "No names in caption or audio; no viable candidates.", "preprocess_hashtags": preprocess},
            "stt": {"model": self.stt_model, "file": e2e.get("file", "")} if 'e2e' in locals() else {},
            "steps": {
                "desc_confidence": desc_conf,
                "audio_confidence": audio_conf if 'audio_conf' in locals() else None,
                "threshold": threshold,
                "audio_triggered": True,
                "candidate_top": None,
            },
            "desc_result": text_block,
            "audio_result": stage2 if 'stage2' in locals() else {},
            "candidates": stage1.get("candidates", []),
        }


def main():
    p = argparse.ArgumentParser(description="Caption → (optional) Audio → (optional) POI/Author fallback; single entry with candidates scored upfront.")
    p.add_argument("--threshold", type=float, default=0.75, help="Confidence cutoff for caption acceptance (names must also be present).")
    p.add_argument("--preprocess", action="store_true", help="Split hashtags in caption before LLM (off by default).")
    p.add_argument("--model", default=None, help="Override OpenAI model for LLM extraction (default: gpt-5-mini).")
    p.add_argument("--stt-model", default=None, help="Override STT model (default: gpt-4o-transcribe).")
    p.add_argument("--outdir", default="downloads", help="Directory to save downloaded audio.")
    p.add_argument("--json", action="store_true", help="Emit NDJSON (one JSON object per line).")

    # Keys
    p.add_argument("--rapidapi-key", default=None, help="RapidAPI key (or set RAPIDAPI_KEY env).")
    p.add_argument("--openai-key", default=None, help="OpenAI API key (or set OPENAI_API_KEY env).")

    p.add_argument("urls", nargs="+", help="TikTok URLs")
    args = p.parse_args()

    extractor = TikTokRestaurantExtractor(
        rapidapi_key=args.rapidapi_key,
        openai_key=args.openai_key,
        openai_model=args.model,
        stt_model=args.stt_model,
    )

    def print_result(res: Dict[str, Any]):
        if args.json:
            print(json.dumps(res, ensure_ascii=False))
        else:
            print(f"URL: {res.get('expanded_url')}")
            print(f"Method: {res.get('method')}  Confidence: {res.get('confidence')}")
            print(f"Restaurants: {', '.join(res.get('restaurant_names', [])) or '<none>'}")
            print(f"Addresses: {', '.join(res.get('addresses', [])) or '<none>'}")
            if res.get("method") == "audio":
                t = res.get("transcript", "")
                print(f"Transcript (first 200): {t[:200]}{'...' if len(t) > 200 else ''}")
                print(f"STT: {res.get('stt', {}).get('model')}  File: {res.get('stt', {}).get('file')}")
            print(f"LLM: {res.get('llm', {}).get('model')}  Notes: {res.get('llm', {}).get('notes', '')}")
            print(f"Author: {res.get('author')}  Duration: {res.get('video_duration')}s  VideoID: {res.get('video_id')}")
            print("POI:")
            poi = res.get("poi") or {}
            if any(poi.get(k) for k in ["name", "address", "city", "country", "id", "category"]):
                for k in ["name", "address", "city", "country", "category", "id"]:
                    v = poi.get(k)
                    if v:
                        print(f"  {k}: {v}")
            else:
                print("  <none>")
            cand_top = (res.get("steps") or {}).get("candidate_top")
            if cand_top:
                print("Top Candidate:", f"{cand_top.get('name')} ({cand_top.get('source')}, conf={cand_top.get('confidence')})")
            print("-" * 60)

    exit_code = 0
    for url in args.urls:
        try:
            res = extractor.run_cascade(url, threshold=args.threshold, preprocess=args.preprocess, outdir=args.outdir)
            print_result(res)
        except Exception as e:
            exit_code = 1
            print(f"ERROR: {e}", file=sys.stderr)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
