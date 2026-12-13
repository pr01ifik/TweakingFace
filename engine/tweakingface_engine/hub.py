"""Hugging Face model search / detail (LM Studio "Model Search" style). See docs/SPEC.md section 2."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import settings

CACHE_TTL = 600.0
NET_TIMEOUT = 15.0
HTTP_TIMEOUT = 8.0
FORMATS = ("gguf", "mlx", "safetensors")
SORTS = {"trending": "trendingScore", "downloads": "downloads", "likes": "likes", "updated": "lastModified"}
SEARCH_EXPAND = ["downloads", "likes", "lastModified", "tags", "pipeline_tag", "gated", "library_name",
                 "safetensors", "gguf", "trendingScore"]
TEXT_PIPELINES = ("text-generation", "image-text-to-text")

_pool = ThreadPoolExecutor(max_workers=12, thread_name_prefix="hub")


class HubError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------- cache
_cache: Dict[Any, Tuple[float, Any]] = {}
_cache_lock = threading.Lock()


def _cache_get(key):
    with _cache_lock:
        v = _cache.get(key)
        if v and time.time() - v[0] < CACHE_TTL:
            return v[1]
        _cache.pop(key, None)
    return None


def _cache_put(key, value):
    with _cache_lock:
        if len(_cache) > 300:
            for k in sorted(_cache, key=lambda k: _cache[k][0])[:100]:
                _cache.pop(k, None)
        _cache[key] = (time.time(), value)
    return value


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
    _avatar_cache.clear()


def _call(fn: Callable, *a, timeout: float = NET_TIMEOUT, **kw):
    """Run a possibly-blocking network call in the pool with a hard timeout."""
    fut = _pool.submit(fn, *a, **kw)
    try:
        return fut.result(timeout=timeout)
    except FutureTimeout:
        raise HubError(504, "Hugging Face did not answer in time.")


def _api():
    from huggingface_hub import HfApi
    return HfApi(token=settings.hf_token())


def _wrap_error(e: Exception, what: str) -> HubError:
    if isinstance(e, HubError):
        return e
    name = type(e).__name__
    status = getattr(getattr(e, "response", None), "status_code", None)
    if name == "RepositoryNotFoundError" or status == 404:
        return HubError(404, f"{what}: repository not found (or private).")
    if name == "GatedRepoError" or status in (401, 403):
        return HubError(403, f"{what}: access denied. The repository is gated or private; "
                             f"set a Hugging Face token in Settings and accept the licence on huggingface.co.")
    if status == 429:
        return HubError(429, f"{what}: Hugging Face rate limit reached, try again shortly.")
    return HubError(502, f"{what}: {name}: {e}")


# ---------------------------------------------------------------- memory
_mem: Dict[str, int] = {}


def memory_bytes() -> int:
    if "v" in _mem:
        return _mem["v"]
    v = 0
    try:
        if sys.platform == "darwin":
            v = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                   timeout=3).stdout.strip())
    except Exception:
        v = 0
    if not v:
        try:
            v = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except Exception:
            v = 0
    _mem["v"] = int(v)
    return _mem["v"]


def fit_budget_bytes() -> int:
    return int(memory_bytes() * 0.75)


# ---------------------------------------------------------------- pure helpers
def format_params(n: Optional[float]) -> Optional[str]:
    if not n or n <= 0:
        return None
    if n >= 1e12:
        v, u = n / 1e12, "T"
    elif n >= 1e9:
        v, u = n / 1e9, "B"
    elif n >= 1e6:
        v, u = n / 1e6, "M"
        if v >= 100:
            return f"{v:.0f}M"
    else:
        v, u = n / 1e3, "K"
        return f"{v:.0f}K"
    s = f"{v:.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    return s + u


_NAME_PARAM_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*([BMK])(?![a-zA-Z])", re.I)
_NAME_PARAM_MULT = {"B": 1e9, "M": 1e6, "K": 1e3}


def parse_params_from_name(name: str) -> Optional[str]:
    for m in _NAME_PARAM_RE.finditer(name):
        # skip "A3B" active-parameter markers (preceded by a letter) -- handled by lookbehind \w
        return f"{m.group(1)}{m.group(2).upper()}"
    return None


def _params_count_from_label(label: Optional[str]) -> Optional[float]:
    if not label:
        return None
    m = re.match(r"^(\d+(?:\.\d+)?)([BMKT])$", label)
    if not m:
        return None
    return float(m.group(1)) * {"B": 1e9, "M": 1e6, "K": 1e3, "T": 1e12}[m.group(2)]


def _get(obj: Any, key: str, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def param_count(info: Any) -> Optional[float]:
    st = _get(info, "safetensors")
    t = _get(st, "total")
    if t:
        return float(t)
    g = _get(info, "gguf")
    t = _get(g, "total")
    if t:
        return float(t)
    return None


def parameters_label(info: Any, repo_id: str) -> Optional[str]:
    n = param_count(info)
    if n:
        return format_params(n)
    return parse_params_from_name(repo_id.split("/")[-1])


def detect_formats(tags: Iterable[str], library_name: Optional[str], repo_id: str) -> List[str]:
    tl = {str(t).lower() for t in (tags or [])}
    lib = (library_name or "").lower()
    name = repo_id.lower()
    author = name.split("/")[0]
    out = []
    if "gguf" in tl or lib == "gguf" or name.endswith("-gguf") or "-gguf" in name or name.endswith(".gguf"):
        out.append("gguf")
    if "mlx" in tl or lib == "mlx" or author == "mlx-community" or re.search(r"(^|[-_/])mlx($|[-_])", name):
        out.append("mlx")
    if "safetensors" in tl and "mlx" not in out:
        out.append("safetensors")
    elif "safetensors" in tl and ("mlx" in out):
        # mlx repos are safetensors too; the card shows only "mlx"
        pass
    return out


_VISION_TAGS = {"vision", "multimodal", "image-text-to-text", "vlm", "image-to-text", "visual-question-answering"}
_TOOL_TAGS = {"tool", "tools", "function-calling", "tool-use", "tool-calling", "function_calling", "tool_use"}
_REASON_TAGS = {"reasoning", "thinking", "reasoner", "chain-of-thought"}


def detect_capabilities(tags: Iterable[str], pipeline_tag: Optional[str],
                        chat_template: Optional[str] = None, has_mmproj: bool = False) -> Dict[str, bool]:
    tl = {str(t).lower() for t in (tags or [])}
    tpl = chat_template or ""
    vision = pipeline_tag == "image-text-to-text" or bool(tl & _VISION_TAGS) or has_mmproj
    tool = bool(tl & _TOOL_TAGS) or bool(re.search(r"\btools?\b", tpl))
    reasoning = bool(tl & _REASON_TAGS) or "<think>" in tpl or "reasoning" in tpl.lower()
    return {"vision": vision, "tool_use": tool, "reasoning": reasoning}


_BASE_SUFFIX = re.compile(
    r"(?i)[-_.](gguf|mlx|awq|gptq|exl2|bnb|\d+bit|\d+-bit|bf16|fp16|fp8|fp4|int[48]|w\d+a\d+|dwq|"
    r"q\d(_[a-z0-9]+)*|i1|imatrix|unsloth|ud|4bit-dwq|mxfp\d|nvfp4|mlc|onnx|quantized|\d+\.\d+bpw)$")


def base_model_name(repo_id: str) -> str:
    name = repo_id.split("/")[-1]
    prev = None
    while prev != name:
        prev = name
        name = _BASE_SUFFIX.sub("", name)
    return name


_QUANT_RE = re.compile(
    r"(?i)(?:^|[^a-z0-9])((?:UD-)?(?:IQ\d|Q\d|MXFP\d|NVFP\d|TQ\d)(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![a-z0-9])")
_SHARD_RE = re.compile(r"(?i)[-_.]0*(\d+)-of-0*(\d+)(?=\.gguf$)")


def parse_gguf_quant(path: str) -> Optional[str]:
    """Quantisation label from a GGUF path (file name first, then parent folders)."""
    parts = path.split("/")
    stem = re.sub(r"(?i)\.gguf$", "", parts[-1])
    stem = re.sub(r"(?i)[-_.]\d+-of-\d+$", "", stem)
    for cand in [stem] + [p for p in reversed(parts[:-1])]:
        ms = list(_QUANT_RE.finditer(cand))
        if ms:
            q = ms[-1].group(1)
            return q.upper()
    return None


def shard_key(path: str) -> str:
    return _SHARD_RE.sub("", path)


def _sid(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]


def _sib(s: Any) -> Tuple[str, int]:
    name = _get(s, "rfilename")
    size = _get(s, "size")
    if size is None:
        lfs = _get(s, "lfs")
        size = _get(lfs, "size") or 0
    return name, int(size or 0)


def build_gguf_variants(files: List[Tuple[str, int]], budget: int) -> List[dict]:
    ggufs = [(n, s) for n, s in files if n.lower().endswith(".gguf")]
    mm = [(n, s) for n, s in ggufs if "mmproj" in n.lower().split("/")[-1]]
    main = [(n, s) for n, s in ggufs if (n, s) not in mm]
    mmproj = None
    if mm:
        mmproj = next((x for x in mm if "f16" in x[0].lower()), None) or \
                 next((x for x in mm if "bf16" in x[0].lower()), None) or sorted(mm, key=lambda x: x[1])[0]
    groups: Dict[Tuple[str, str], List[Tuple[str, int]]] = {}
    for n, s in main:
        q = parse_gguf_quant(n) or "GGUF"
        d = n.rsplit("/", 1)[0] if "/" in n else ""
        groups.setdefault((q, shard_key(n) if not _SHARD_RE.search(n) else shard_key(n)), []).append((n, s))
    # merge shard groups by (quant, directory); different base files with the same quant stay separate
    variants: List[dict] = []
    label_count: Dict[str, int] = {}
    for (q, _k), items in groups.items():
        label_count[q] = label_count.get(q, 0) + 1
    for (q, k), items in sorted(groups.items(), key=lambda kv: (sum(s for _, s in kv[1]), kv[0][0])):
        items = sorted(items)
        names = [n for n, _ in items]
        size = sum(s for _, s in items)
        label = q
        if label_count[q] > 1:
            label = f"{q} ({k.rsplit('/', 1)[-1]})"
        if mmproj:
            names.append(mmproj[0])
            size += mmproj[1]
        variants.append({"id": _sid("gguf", k), "label": label, "format": "gguf", "quantization": q,
                         "files": names, "size_bytes": size, "fits": size <= budget,
                         "editable": False, "recommended": False})
    return variants


_WEIGHT_EXT = (".safetensors",)


def _bits_from_name(name: str) -> Optional[int]:
    m = re.search(r"(?i)(?<![a-z0-9])(\d+)-?bit", name)
    return int(m.group(1)) if m else None


def config_bits(cfg: Optional[dict]) -> Optional[int]:
    if not isinstance(cfg, dict):
        return None
    for key in ("quantization", "quantization_config"):
        q = cfg.get(key)
        if isinstance(q, dict) and isinstance(q.get("bits"), int):
            return q["bits"]
    return None


def build_weight_variant(files: List[Tuple[str, int]], is_mlx: bool, repo_id: str,
                         cfg: Optional[dict], budget: int) -> Optional[dict]:
    st = [(n, s) for n, s in files if n.endswith(".safetensors")]
    if st:
        sel = st + [(n, s) for n, s in files if n.endswith(".safetensors.index.json")]
    else:
        sel = [(n, s) for n, s in files if n.endswith((".bin", ".pt", ".pth")) and "/" not in n
               and not n.startswith("training_args")]
        sel = [x for x in sel if "optimizer" not in x[0]]
    if not sel:
        return None
    size = sum(s for _, s in sel)
    quant: Optional[str] = None
    editable = True
    bits = config_bits(cfg) or (_bits_from_name(repo_id.split("/")[-1]) if is_mlx else None)
    if bits:
        quant = f"{bits}bit"
        editable = False
    elif isinstance(cfg, dict) and isinstance(cfg.get("quantization_config"), dict):
        quant = str(cfg["quantization_config"].get("quant_method") or "quantized")
        editable = False
    fmt = "mlx" if is_mlx else "safetensors"
    return {"id": _sid(fmt, quant or "full"), "label": quant or "full precision", "format": fmt,
            "quantization": quant, "files": [n for n, _ in sel], "size_bytes": size,
            "fits": size <= budget, "editable": editable, "recommended": False}


def mark_recommended(variants: List[dict]) -> List[dict]:
    if not variants:
        return variants
    fitting = [v for v in variants if v["fits"]]
    best = max(fitting, key=lambda v: v["size_bytes"]) if fitting else min(variants, key=lambda v: v["size_bytes"])
    for v in variants:
        v["recommended"] = v is best
    return variants


_FM_RE = re.compile(r"\A\s*---\s*\n.*?\n---\s*(?:\n|\Z)", re.S)


def strip_front_matter(md: str) -> str:
    md = md.lstrip("﻿")
    return _FM_RE.sub("", md, count=1).lstrip("\n")


def readme_summary(md: str) -> Optional[str]:
    text = strip_front_matter(md)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    para: List[str] = []
    for raw in text.splitlines() + [""]:
        line = raw.strip()
        if not line:
            if para:
                s = _clean_paragraph(" ".join(para))
                para = []
                if s:
                    return s
            continue
        if line.startswith(("#", ">", "|", "![", "[![", "<", "---", "***", "===", "- [", "* [")):
            if para:
                para.append("")  # break paragraph
                s = _clean_paragraph(" ".join(para))
                para = []
                if s:
                    return s
            continue
        para.append(line)
    return None


def _clean_paragraph(p: str) -> Optional[str]:
    p = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", p)
    p = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", p)
    p = re.sub(r"<[^>]+>", "", p)
    p = re.sub(r"[*_`]+", "", p)
    p = re.sub(r"\s+", " ", p).strip()
    if len(re.findall(r"[A-Za-zÀ-ɏ]{3,}", p)) < 4:
        return None
    m = re.match(r"(.+?[.!?])(\s|$)", p)
    s = m.group(1) if m and len(m.group(1)) >= 20 else p
    if len(s) > 300:
        s = s[:297].rstrip() + "…"
    return s


# ---------------------------------------------------------------- size estimate (search only)
def estimate_min_size(info: Any, formats: List[str], repo_id: str) -> Optional[int]:
    n = param_count(info) or _params_count_from_label(parse_params_from_name(repo_id.split("/")[-1]))
    if not n or not formats:
        return None
    sizes = []
    if "gguf" in formats:
        g_total = _get(_get(info, "gguf"), "totalFileSize")
        sizes.append(n * 0.4)  # ~ smallest common quant (Q2/Q3 range)
    if "mlx" in formats:
        bits = _bits_from_name(repo_id.split("/")[-1]) or 16
        sizes.append(n * (bits / 8) * (1.07 if bits < 16 else 1.0))
    if "safetensors" in formats:
        sizes.append(n * 2.0)
    return int(min(sizes)) if sizes else None


# ---------------------------------------------------------------- HubModel
def _iso(d: Any) -> Optional[str]:
    if d is None:
        return None
    return d.isoformat() if hasattr(d, "isoformat") else str(d)


def to_hub_model(info: Any, budget: int, has_mmproj: bool = False,
                 chat_template: Optional[str] = None) -> dict:
    repo_id = _get(info, "id") or _get(info, "modelId")
    tags = list(_get(info, "tags") or [])
    lib = _get(info, "library_name")
    pipe = _get(info, "pipeline_tag")
    formats = detect_formats(tags, lib, repo_id)
    gated = _get(info, "gated")
    mn = estimate_min_size(info, formats, repo_id)
    author, _, name = repo_id.partition("/")
    if not name:
        author, name = "", repo_id
    tpl = chat_template or _get(_get(info, "gguf"), "chat_template")
    return {
        "repo_id": repo_id, "author": author, "name": name,
        "downloads": int(_get(info, "downloads") or 0), "likes": int(_get(info, "likes") or 0),
        "last_modified": _iso(_get(info, "last_modified")), "pipeline_tag": pipe,
        "formats": formats, "parameters": parameters_label(info, repo_id),
        "gated": bool(gated), "capabilities": detect_capabilities(tags, pipe, tpl, has_mmproj),
        "summary": None, "min_size_bytes": mn, "fits": (mn <= budget) if mn is not None else None,
    }


# ---------------------------------------------------------------- search
def _list(api, **kw):
    return list(api.list_models(expand=SEARCH_EXPAND, **kw))


def _sort_key(sort: str) -> Callable[[Any], Any]:
    if sort == "trending":
        return lambda m: _get(m, "trending_score") or 0
    if sort == "downloads":
        return lambda m: _get(m, "downloads") or 0
    if sort == "likes":
        return lambda m: _get(m, "likes") or 0
    return lambda m: _iso(_get(m, "last_modified")) or ""


def search(q: str = "", sort: str = "trending", formats: Optional[List[str]] = None,
           fits_only: bool = False, limit: int = 40) -> dict:
    q = (q or "").strip()
    sort = sort if sort in SORTS else "trending"
    fmts = tuple(sorted(f for f in (formats or []) if f in FORMATS))
    limit = max(1, min(int(limit or 40), 100))
    key = ("search", q.lower(), sort, fmts, bool(fits_only), limit)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    budget = fit_budget_bytes()
    fetch_n = min(100, limit * 3 if (fits_only or len(fmts) > 1) else limit + 10)
    api = _api()
    jobs: List[dict] = []
    tag_filters = list(fmts) or [None]
    pipes = [None] if q else list(TEXT_PIPELINES)
    for tf in tag_filters:
        for p in pipes:
            kw: Dict[str, Any] = {"sort": SORTS[sort], "limit": fetch_n}
            if q:
                kw["search"] = q
            if tf:
                kw["filter"] = tf
            if p:
                kw["pipeline_tag"] = p
            jobs.append(kw)
    futs = [_pool.submit(_list, api, **kw) for kw in jobs]
    lists: List[list] = []
    first_err: Optional[Exception] = None
    for f in futs:
        try:
            lists.append(f.result(timeout=NET_TIMEOUT))
        except FutureTimeout:
            first_err = first_err or HubError(504, "Hugging Face did not answer in time.")
        except Exception as e:  # noqa: BLE001
            first_err = first_err or e
    if not lists and first_err:
        raise _wrap_error(first_err, "Hugging Face search")
    # merge: dedupe, order by the sort key (stable round-robin tiebreak keeps source order)
    seen, merged = set(), []
    kf = _sort_key(sort)
    rr = []
    for lst in lists:
        for i, m in enumerate(lst):
            rr.append((i, m))
    rr.sort(key=lambda t: t[0])
    for _, m in rr:
        rid = _get(m, "id")
        if rid in seen:
            continue
        seen.add(rid)
        merged.append(m)
    if len(lists) > 1:
        merged.sort(key=kf, reverse=True)
    results = []
    for m in merged:
        hm = to_hub_model(m, budget)
        if fmts and not set(hm["formats"]) & set(fmts):
            continue
        if fits_only and hm["fits"] is False:
            continue
        results.append(hm)
        if len(results) >= limit:
            break
    return _cache_put(key, {"results": results, "fit_budget_bytes": budget})


# ---------------------------------------------------------------- raw file fetch (no HF cache pollution)
def _fetch_text(repo_id: str, filename: str, max_bytes: int = 400_000) -> Optional[str]:
    import httpx
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(repo_id, filename)
    headers = {"User-Agent": "TweakingFace"}
    tok = settings.hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        with httpx.stream("GET", url, headers=headers, timeout=HTTP_TIMEOUT, follow_redirects=True) as r:
            if r.status_code != 200:
                return None
            buf = b""
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > max_bytes:
                    break
            return buf[:max_bytes].decode("utf-8", "replace")
    except Exception:
        return None


def _fetch_json(repo_id: str, filename: str) -> Optional[dict]:
    t = _fetch_text(repo_id, filename, 2_000_000)
    if not t:
        return None
    try:
        d = json.loads(t)
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def _template_text(tc: Optional[dict]) -> Optional[str]:
    if not tc:
        return None
    ct = tc.get("chat_template")
    if isinstance(ct, str):
        return ct
    if isinstance(ct, list):
        return "\n".join(str(x.get("template", "")) for x in ct if isinstance(x, dict))
    return None


def _cfg_get(cfg: Optional[dict], key: str):
    if not cfg:
        return None
    if cfg.get(key) is not None:
        return cfg[key]
    for sub in ("text_config", "language_config", "llm_config"):
        s = cfg.get(sub)
        if isinstance(s, dict) and s.get(key) is not None:
            return s[key]
    return None


def _license(info: Any) -> Optional[str]:
    cd = _get(info, "card_data")
    lic = _get(cd, "license")
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    if lic:
        return str(lic)
    for t in _get(info, "tags") or []:
        if str(t).startswith("license:"):
            return str(t)[8:]
    return None


# ---------------------------------------------------------------- related
def related_models(repo_id: str, limit: int = 8) -> List[dict]:
    base = base_model_name(repo_id)
    if not base:
        return []
    api = _api()
    try:
        res = _call(lambda: list(api.list_models(search=base, sort="downloads", limit=30,
                                                 expand=["downloads", "tags", "library_name"])))
    except Exception:
        return []
    out = []
    bl = base.lower()
    for m in res:
        rid = _get(m, "id")
        if not rid or rid == repo_id:
            continue
        if bl not in rid.split("/")[-1].lower():
            continue
        out.append({"repo_id": rid, "formats": detect_formats(_get(m, "tags") or [], _get(m, "library_name"), rid),
                    "downloads": int(_get(m, "downloads") or 0)})
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- model detail
def model_detail(repo_id: str) -> dict:
    repo_id = repo_id.strip().strip("/")
    key = ("model", repo_id)
    hit = _cache_get(key)
    if hit is not None:
        return hit
    api = _api()
    try:
        info = _call(lambda: api.model_info(repo_id, files_metadata=True))
    except Exception as e:  # noqa: BLE001
        raise _wrap_error(e, f"Cannot read '{repo_id}'")
    budget = fit_budget_bytes()
    files = [_sib(s) for s in (_get(info, "siblings") or [])]
    names = [n for n, _ in files]
    tags = list(_get(info, "tags") or [])
    lib = _get(info, "library_name")
    formats = detect_formats(tags, lib, repo_id)
    has_gguf = any(n.lower().endswith(".gguf") for n in names)
    has_st = any(n.endswith(".safetensors") for n in names)
    if has_gguf and "gguf" not in formats:
        formats.append("gguf")
    is_mlx = "mlx" in formats
    if has_st and not has_gguf and not is_mlx and "safetensors" not in formats:
        formats.append("safetensors")

    gguf_info = _get(info, "gguf")
    gguf_tpl = _get(gguf_info, "chat_template")
    # parallel small fetches
    f_readme = _pool.submit(_fetch_text, repo_id, "README.md")
    f_cfg = _pool.submit(_fetch_json, repo_id, "config.json") if (has_st or not has_gguf) else None
    f_tok = None
    if not gguf_tpl:
        if "tokenizer_config.json" in names or not names:
            f_tok = _pool.submit(_fetch_json, repo_id, "tokenizer_config.json")
        elif "chat_template.jinja" in names:
            f_tok = _pool.submit(_fetch_text, repo_id, "chat_template.jinja")
    f_rel = _pool.submit(related_models, repo_id)

    def _res(f, d=None):
        if f is None:
            return d
        try:
            return f.result(timeout=HTTP_TIMEOUT + 4)
        except Exception:
            return d

    readme = _res(f_readme) or ""
    cfg = _res(f_cfg)
    tok = _res(f_tok)
    related = _res(f_rel, []) or []
    info_cfg = _get(info, "config")
    info_cfg = info_cfg if isinstance(info_cfg, dict) else {}
    if not cfg and info_cfg:
        cfg = {k: v for k, v in info_cfg.items() if k != "tokenizer_config"}
    template = gguf_tpl
    if template is None and tok is not None:
        template = tok if isinstance(tok, str) else _template_text(tok)
    if template is None and isinstance(info_cfg.get("tokenizer_config"), dict):
        template = _template_text(info_cfg["tokenizer_config"])

    variants: List[dict] = []
    if has_gguf:
        variants += build_gguf_variants(files, budget)
    else:
        v = build_weight_variant(files, is_mlx, repo_id, cfg, budget)
        if v:
            variants.append(v)
    mark_recommended(variants)
    has_mm = any("mmproj" in n.lower() for n in names)

    hm = to_hub_model(info, budget, has_mmproj=has_mm, chat_template=template)
    hm["formats"] = formats or hm["formats"]
    if variants:
        mn = min(v["size_bytes"] for v in variants)
        hm["min_size_bytes"] = mn
        hm["fits"] = mn <= budget
    hm["summary"] = readme_summary(readme) if readme else None
    arch = None
    if cfg and isinstance(cfg.get("architectures"), list) and cfg["architectures"]:
        arch = str(cfg["architectures"][0])
    elif _get(gguf_info, "architecture"):
        arch = str(_get(gguf_info, "architecture"))
    ctx = _cfg_get(cfg, "max_position_embeddings")
    if ctx is None:
        ctx = _get(gguf_info, "context_length")
    hm.update({
        "architecture": arch,
        "context_length": int(ctx) if isinstance(ctx, (int, float)) else None,
        "license": _license(info),
        "readme": strip_front_matter(readme),
        "variants": variants,
        "related": related,
    })
    return _cache_put(key, hm)


# ---------------------------------------------------------------- avatar
_avatar_cache: Dict[str, Optional[str]] = {}
_avatar_lock = threading.Lock()


def avatar(author: str) -> dict:
    author = author.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", author):
        return {"url": None}
    with _avatar_lock:
        if author in _avatar_cache:
            return {"url": _avatar_cache[author]}
    import httpx
    url = None
    for kind in ("organizations", "users"):
        try:
            r = httpx.get(f"https://huggingface.co/api/{kind}/{author}/avatar", timeout=HTTP_TIMEOUT,
                          follow_redirects=True, headers={"User-Agent": "TweakingFace"})
            if r.status_code == 200:
                u = r.json().get("avatarUrl")
                if u:
                    url = u
                    break
        except Exception:
            continue
    with _avatar_lock:
        _avatar_cache[author] = url
    return {"url": url}
