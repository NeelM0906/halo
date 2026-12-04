#!/usr/bin/env python
"""The Firecrawl errands slice: every errand family, built on stores, brands, product types and prices, add-on offers,
booking services and maker model lines that Firecrawl extracts from live public web pages, none of which any train or
eval vocabulary pool holds. ``scrape`` writes the extraction into the sources file; ``build`` reads only that file, so
the slice rebuilds the same without a key.

    FIRECRAWL_API_KEY=fc-... python scripts/environments/mference_assistant/build_firecrawl_split.py scrape
    python scripts/environments/mference_assistant/build_firecrawl_split.py build --out <dir>
"""

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import random
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

from mference_assistant.catalog import STAGE2_SURFACES, build_toolset
from mference_assistant.grading import grade
from mference_assistant.oracle import solve
from mference_assistant.tasks import vocabulary
from mference_assistant.tasks.errands import CATEGORY_LINES
from mference_assistant.tasks.generator import build_split, rl_row, schedule
from mference_assistant.tasks.leakage import content_fingerprint, is_clean, report
from mference_assistant.tasks.worlds import WorldBuilder

REPO = pathlib.Path(__file__).resolve().parents[3]
SOURCES = REPO / "mference_assistant/sources/firecrawl_errands.json"
SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
SPLIT = "eval-firecrawl"
# Clear of every SPLIT_SEED_BASE range, so no world shares a seed with a train or eval task.
SEED_BASE = 40_000_000
# The vocabulary pools the pages replace, each with the full pool (both halves) it must not overlap.
COMMERCE_POOLS = {
    "stores": vocabulary.STORES,
    "brands": vocabulary.BRANDS,
    "product_types": vocabulary.PRODUCT_TYPES,
    "booking_sites": vocabulary.BOOKING_SITES,
    "makers": vocabulary.MAKERS,
    "addons": vocabulary.ADDONS,
}
_MONEY = {"type": "number", "description": "Price in the page's currency, as a number without the symbol."}
SCHEMAS = {
    "store": {
        "type": "object",
        "properties": {
            "store_name": {"type": "string", "description": "The retailer's name as the page shows it."},
            "products": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "brand": {"type": "string", "description": "The maker's brand, without the product name."},
                        "product_type": {
                            "type": "string",
                            "description": "What the product is, in two to four lowercase words, without the brand or "
                            "model name, e.g. 'gooseneck kettle' or 'rain jacket'.",
                        },
                        "category": {"type": "string", "enum": sorted(CATEGORY_LINES)},
                        "price": _MONEY,
                        "variant_dimension": {
                            "type": ["string", "null"],
                            "description": "What the buyer chooses between, e.g. Size, Colour, Finish, Length, "
                            "Weight; null when the product comes in one version.",
                        },
                        "variant_options": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["brand", "product_type", "category", "price"],
                },
            },
            "addons": {
                "type": "array",
                "description": "Optional paid services offered on top of a product: protection plans, warranties, gift wrap, "
                "assembly, shipping protection. Not other products.",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "price": _MONEY},
                    "required": ["name", "price"],
                },
            },
        },
        "required": ["store_name", "products"],
    },
    "booking": {
        "type": "object",
        "properties": {
            "business_name": {"type": "string"},
            "business_kind": {
                "type": "string",
                "description": "What the business is, e.g. 'bike workshop', 'barber'.",
            },
            "services": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "minutes": {"type": "integer", "description": "Duration in minutes."},
                        "price": _MONEY,
                    },
                    "required": ["name", "minutes", "price"],
                },
            },
        },
        "required": ["business_name", "business_kind", "services"],
    },
    "maker": {
        "type": "object",
        "properties": {
            "maker": {"type": "string", "description": "The manufacturer's brand."},
            "product_type": {"type": "string", "description": "The product line in lowercase, e.g. 'robot vacuum'."},
            "models": {"type": "array", "items": {"type": "string"}, "description": "Model names on the page."},
        },
        "required": ["maker", "product_type", "models"],
    },
}
PROMPTS = {
    "store": "Extract the store, the products listed with their price and buyer-selectable variants, and any paid "
    "add-ons offered with them.",
    "booking": "Extract the business and its bookable services with duration in minutes and price.",
    "maker": "Extract the manufacturer, the product line and the model names this page lists.",
}
_DIMENSIONS = {"color": "Colour", "colour": "Colour", "blanket weight": "Weight"}
# An add-on is a paid service on top of the product, as the template's protection plan or gift wrap, not another
# product the page cross-sells.
ADDON_WORDS = re.compile(
    r"protection|warranty|guarantee|plan|wrap|gift box|assembly|install|insurance|shipping|handling|returns|care|engraving|personali[sz]"
)
# Half-width of the price band a product type seen at one price gets, as a share of that price.
PRICE_BAND = 0.15


def _firecrawl(url: str, role: str, key: str) -> dict:
    """One page through Firecrawl's JSON extraction, with the page's markdown for checking it; raises on any failure,
    after three tries."""
    body = json.dumps(
        {
            "url": url,
            "onlyMainContent": True,
            "formats": ["markdown", {"type": "json", "schema": SCHEMAS[role], "prompt": PROMPTS[role]}],
        }
    ).encode()
    request = urllib.request.Request(
        SCRAPE_URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.loads(response.read())
            break
        except urllib.error.HTTPError as error:
            if attempt == 2 or error.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Firecrawl refused {url}: HTTP {error.code} {error.read()[:300]!r}") from error
            time.sleep(10 * (attempt + 1))
    data = payload.get("data") or {}
    if not payload.get("success") or "json" not in data:
        raise RuntimeError(f"Firecrawl returned no extraction for {url}: {json.dumps(payload)[:300]}")
    metadata = data.get("metadata") or {}
    if metadata.get("statusCode") != 200:
        raise RuntimeError(f"{url} answered HTTP {metadata.get('statusCode')}")
    markdown = data.get("markdown") or ""
    extracted, dropped = ground(role, data["json"], f"{metadata.get('title') or ''}\n{markdown}")
    return {
        "url": url,
        "role": role,
        "status": metadata.get("statusCode"),
        "title": metadata.get("title"),
        "scraped_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "markdown_sha256": hashlib.sha256(markdown.encode()).hexdigest(),
        "extracted": extracted,
        "dropped": dropped,
        "markdown": markdown,
    }


def _fold(text: str) -> str:
    text = re.sub(r"[\u00ae\u2122\u00a9*_]", "", str(text)).replace("\u2019", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def _price_on(price, page: str) -> bool:
    value = float(price)
    forms = {f"{value:.2f}", f"{value:,.2f}"} | ({f"{value:.0f}", f"{value:,.0f}"} if value.is_integer() else set())
    return value > 0 and any(re.search(rf"\$ ?{re.escape(form)}(?![0-9])", page) for form in forms)


def ground(role: str, found: dict, page: str) -> tuple[dict, list[str]]:
    """The extraction with every item the page text does not hold left out, and what was left out. The extraction is a
    model's reading of the page and can invent prices, services or models; an item stays only if its name and its
    price (with a dollar sign) appear on the page, and a variant only if its option does. An add-on must also name a
    paid service (``ADDON_WORDS``), not a cross-sold product, and a booking service its length near its name."""
    text = _fold(page)
    lines = [_fold(line) for line in page.splitlines()]

    def on(value: str) -> bool:
        return bool(_fold(value)) and _fold(value) in text

    def words_on(value: str) -> bool:
        words = [word for word in re.findall(r"[a-z0-9]+", _fold(value)) if len(word) >= 3]
        return bool(words) and all(re.search(rf"\b{word}\b", text) for word in words)

    def lasts(service: dict) -> bool:
        """The service's duration is on the line that names it or one of the three after it."""
        minutes = rf"\b{int(service.get('minutes') or 0)} ?-?(min|mins|minute|minutes)\b"
        name = _fold(service.get("name", ""))
        return any(
            name and name in line and any(re.search(minutes, near) for near in lines[index : index + 4])
            for index, line in enumerate(lines)
        )

    kept, dropped = dict(found), []
    if role == "store":
        products = []
        for product in found.get("products") or []:
            if on(product.get("brand", "")) and _price_on(product.get("price", 0), page):
                options = [option for option in product.get("variant_options") or [] if on(option)]
                products.append({**product, "variant_options": options})
            else:
                dropped.append(f"product {product.get('brand')} {product.get('product_type')} {product.get('price')}")
        addons = [
            a
            for a in found.get("addons") or []
            if ADDON_WORDS.search(_fold(a.get("name", ""))) and words_on(a.get("name", ""))
            and _price_on(a.get("price", 0), page)
        ]  # fmt: skip
        dropped += [f"addon {a.get('name')} {a.get('price')}" for a in found.get("addons") or [] if a not in addons]
        kept.update(products=products, addons=addons)
    elif role == "booking":
        services = [
            s
            for s in found.get("services") or []
            if on(s.get("name", "")) and _price_on(s.get("price", 0), page) and lasts(s)
        ]  # fmt: skip
        dropped += [
            f"service {s.get('name')} {s.get('price')}" for s in found.get("services") or [] if s not in services
        ]
        kept["services"] = services
    elif role == "maker":
        models = [model for model in found.get("models") or [] if on(model)]
        dropped += [f"model {model}" for model in found.get("models") or [] if model not in models]
        kept["models"] = models if on(found.get("maker", "")) else []
    return kept, dropped


def scrape(sources: pathlib.Path, markdown_dir: pathlib.Path | None) -> None:
    """Scrapes every target into the sources file. A page Firecrawl cannot read is listed under ``failed`` with its
    error; the page text goes to ``markdown_dir`` for checking the extraction, never into the sources file."""
    key = os.environ.get("FIRECRAWL_API_KEY")
    if not key:
        raise SystemExit("scrape needs FIRECRAWL_API_KEY in the environment")
    spec = json.loads(sources.read_text(encoding="utf-8"))
    spec["pages"], spec["failed"] = [], []
    for target in spec["targets"]:
        try:
            page = _firecrawl(target["url"], target["role"], key)
        except RuntimeError as error:
            spec["failed"].append({"url": target["url"], "error": str(error)[:300]})
            print(f"FAILED {target['url']}: {error}", file=sys.stderr)
            continue
        markdown = page.pop("markdown")
        if markdown_dir is not None:
            markdown_dir.mkdir(parents=True, exist_ok=True)
            (markdown_dir / f"{len(spec['pages']):02d}.md").write_text(markdown, encoding="utf-8")
        spec["pages"].append(page)
    sources.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(spec['pages'])} pages extracted, {len(spec['failed'])} failed, into {sources}")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\u00ae\u2122\u00a9]", "", str(text))).strip()


def _name(entry) -> str:
    return (entry if isinstance(entry, str) else entry[0]).lower()


def _price_range(prices: list[int]) -> tuple[int, int]:
    low, high = min(prices), max(prices)
    if high - low < 2 * PRICE_BAND * low:
        low, high = round(low * (1 - PRICE_BAND)), round(high * (1 + PRICE_BAND))
    return low, high


def pools_from_pages(pages: list[dict]) -> dict[str, tuple]:
    """The commerce pools the pages hold, deduplicated in page order (a service listed at several lengths keeps its
    first). A product type's price range runs from the
    lowest to the highest price the pages show for it, widened to ``PRICE_BAND`` either side when narrower, since the
    budget errand prices four rivals across the range; prices are whole units, and the store builder adds cents."""
    stores, brands, kinds, prices, addons, booking, makers = {}, {}, {}, {}, {}, {}, {}
    for page in pages:
        found = page["extracted"]
        if page["role"] == "store":
            stores.setdefault(_clean(found["store_name"]), None)
            for product in found.get("products") or []:
                brand, kind = _clean(product["brand"]), _clean(product["product_type"]).lower()
                options = tuple(_clean(option) for option in product.get("variant_options") or ())
                raw = _clean(product.get("variant_dimension") or "")
                dimension = _DIMENSIONS.get(raw.lower(), raw.title()) if raw and len(options) >= 2 else None
                price = int(float(product["price"]))
                if not brand or not kind or price <= 0 or product["category"] not in CATEGORY_LINES:
                    continue
                brands.setdefault(brand, None)
                kinds.setdefault(kind, (kind, product["category"], dimension, options if dimension else ()))
                prices.setdefault(kind, []).append(price)
            for addon in found.get("addons") or []:
                if float(addon["price"]) > 0:
                    addons.setdefault(_clean(addon["name"]).lower(), float(addon["price"]))
        elif page["role"] == "booking":
            services = {}
            for service in found["services"]:
                if int(service["minutes"]) > 0:
                    name = _clean(service["name"])
                    services.setdefault(name, (name, int(service["minutes"]), float(service["price"])))
            services = tuple(services.values())
            if len(services) >= 2:
                booking.setdefault(
                    _clean(found["business_name"]),
                    (_clean(found["business_name"]), _clean(found["business_kind"]).lower(), services[:3]),
                )
        elif page["role"] == "maker":
            models = tuple(dict.fromkeys(re.sub(r"^the ", "", _clean(model)) for model in found["models"]))
            if len(models) >= 2:
                makers.setdefault(
                    _clean(found["maker"]), (_clean(found["maker"]), _clean(found["product_type"]).lower(), models[:3])
                )
    return {
        "stores": tuple(stores),
        "brands": tuple(brands),
        "product_types": tuple((*kind, *_price_range(prices[name])) for name, kind in kinds.items()),
        "booking_sites": tuple(booking.values()),
        "makers": tuple(makers.values()),
        "addons": tuple(addons.items()),
    }


def without_shared(pools: dict[str, tuple]) -> tuple[dict[str, tuple], dict[str, list[str]]]:
    """The pools without any entry whose name either split's pool of that kind already holds, and the names dropped:
    a real page can sell a product type the synthetic vocabulary also names."""
    kept, dropped = {}, {}
    for field, pool in pools.items():
        taken = {_name(entry) for entry in COMMERCE_POOLS[field]}
        kept[field] = tuple(entry for entry in pool if _name(entry) not in taken)
        if len(kept[field]) < len(pool):
            dropped[field] = sorted(_name(entry) for entry in pool if _name(entry) in taken)
    return kept, dropped


def verify_disjoint(pools: dict[str, tuple]) -> None:
    """Raises if a page's name equals any entry, of either split, of the pool it replaces."""
    for field, pool in pools.items():
        if not pool:
            raise ValueError(f"the pages give no {field}; add a source page that has them")
        taken = {_name(entry) for entry in COMMERCE_POOLS[field]}
        shared = sorted({_name(entry) for entry in pool} & taken)
        if shared:
            raise ValueError(f"{field} {shared} are in the train or eval vocabulary; drop those pages")


def build_tasks(pools: dict[str, tuple], total: int) -> list[dict]:
    """``total`` tasks in the eval-errands family schedule, on the eval half of every other pool."""
    words = dataclasses.replace(vocabulary.build_vocabulary("eval"), **pools)
    tasks = []
    for index, entry in enumerate(schedule("eval-errands", total)):
        seed = SEED_BASE + index
        builder = WorldBuilder(random.Random(seed), words, seed)
        task = entry.build(builder, "eval").to_dict(builder.finish())
        task.update(id=f"firecrawl-errands-{index:05d}", split=SPLIT, seed=seed)
        tasks.append(task)
    return tasks


def verify_oracles(tasks: list[dict]) -> None:
    """Raises unless every task's oracle transcript scores full marks, so each task is solvable as written."""
    toolset = build_toolset(STAGE2_SURFACES)
    for task in tasks:
        messages, world = solve(task, toolset)
        result = grade(task, world, messages, toolset.names)
        if not (result.success and result.objective == 1.0):
            raise ValueError(f"{task['id']} ({task['family']}): its oracle does not score full marks: {result}")


def overlap_report(tasks: list[dict]) -> dict:
    """Leakage against the train splits (must be clean) and duplicates against the eval splits (must be none). The
    slice reuses the eval splits' held-out templates, so only its prompts and worlds are compared with them."""
    train = build_split("train", 1000) + build_split("train-errands", 1000)
    evaluation = build_split("eval", 144) + build_split("eval-errands", 120)
    against_train = report(train, tasks)
    prompts = {task["prompt"].lower() for task in evaluation}
    worlds = {content_fingerprint(task["world"]) for task in evaluation}
    against_eval = {
        "exact_prompt_duplicates": sorted(task["id"] for task in tasks if task["prompt"].lower() in prompts),
        "exact_world_duplicates": sorted(task["id"] for task in tasks if content_fingerprint(task["world"]) in worlds),
    }
    if not is_clean(against_train) or any(against_eval.values()):
        print(json.dumps({"train": against_train, "eval": against_eval}, indent=2), file=sys.stderr)
        raise ValueError("the Firecrawl slice overlaps the train or eval splits")
    return {"train": against_train, "eval": against_eval}


def build(sources: pathlib.Path, out: pathlib.Path, total: int) -> None:
    spec = json.loads(sources.read_text(encoding="utf-8"))
    if not spec.get("pages"):
        raise SystemExit(f"{sources} holds no extracted pages; run scrape first")
    pools, dropped = without_shared(pools_from_pages(spec["pages"]))
    verify_disjoint(pools)
    tasks = build_tasks(pools, total)
    verify_oracles(tasks)
    overlap = overlap_report(tasks)
    out.mkdir(parents=True, exist_ok=True)
    rows = "".join(json.dumps(rl_row(task), ensure_ascii=False) + "\n" for task in tasks)
    (out / "eval_firecrawl.jsonl").write_text(rows, encoding="utf-8")
    manifest = {
        "split": SPLIT,
        "tasks": len(tasks),
        "families": {
            family: sum(task["family"] == family for task in tasks) for family in {t["family"] for t in tasks}
        },
        "pages": [{key: page[key] for key in ("url", "role", "status", "scraped_at")} for page in spec["pages"]],
        "pools": {field: len(pool) for field, pool in pools.items()},
        "dropped_as_shared": dropped,
        "sha256": hashlib.sha256(rows.encode()).hexdigest(),
        "overlap": overlap,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{len(tasks)} tasks from {len(spec['pages'])} pages into {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Firecrawl-seeded errands eval slice.")
    parser.add_argument("action", choices=("scrape", "build"))
    parser.add_argument("--sources", type=pathlib.Path, default=SOURCES, help="Targets and extraction (JSON).")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="build: directory for the slice and manifest.")
    parser.add_argument("--size", type=int, default=36, help="build: tasks in the slice (default: %(default)s).")
    parser.add_argument(
        "--markdown-dir", type=pathlib.Path, default=None, help="scrape: where to keep each page's text for checking."
    )
    args = parser.parse_args()
    if args.action == "scrape":
        scrape(args.sources, args.markdown_dir)
    else:
        if args.out is None:
            parser.error("build needs --out")
        build(args.sources, args.out, args.size)


if __name__ == "__main__":
    main()
