#!/usr/bin/env python
"""The Firecrawl errands slice: page extractions become the commerce pools, a name either split already holds is
refused, and every family builds on the page pools alone with an oracle that scores full marks."""

import json

import pytest

from mference_assistant.tasks import vocabulary
from scripts.environments.mference_assistant import build_firecrawl_split as firecrawl


def _store(name: str, products: list[tuple], addons: list[tuple] = ()) -> dict:
    return {
        "role": "store",
        "extracted": {
            "store_name": name,
            "products": [
                {
                    "brand": brand,
                    "product_type": kind,
                    "category": category,
                    "price": price,
                    "variant_dimension": dimension,
                    "variant_options": list(options),
                }
                for brand, kind, category, price, dimension, options in products
            ],
            "addons": [{"name": addon, "price": price} for addon, price in addons],
        },
    }


PAGES = [
    _store(
        "Summit Outfitter",
        [
            ("Cascadia", "Packable Rain Jacket", "Outdoor", 179.0, "Size", ("S", "M", "L", "XL")),
            ("Cascadia", "fleece pullover", "Outdoor", 119.5, "color", ("Navy", "Moss", "Rust")),
        ],
        [("Cascadia Ironclad Guarantee repair", 15.0)],
    ),
    _store(
        "Kettle Works",
        [
            ("Brewlight", "electric pour-over kettle", "Kitchen", 165.0, "Colour", ("Matte Black", "Polished Steel")),
            ("Brewlight", "ceramic dripper", "Kitchen", 29.95, None, ()),
        ],
    ),
    _store(
        "Linen Loft",
        [
            ("Sleepwell", "washed linen duvet cover", "Bedroom", 249.0, "Size", ("Twin", "Full/Queen", "King")),
            ("Calmweigh", "cooling weighted blanket", "Bedroom", 199.0, "Weight", ("15 lb", "20 lb", "25 lb")),
        ],
        [("Sleepwell gift box", 12.0)],
    ),
    _store(
        "Desk Studio",
        [
            ("Oakform", "walnut desk shelf", "Home office", 220.0, "Finish", ("Walnut", "Maple")),
            ("Tidybay", "under-desk cable basket", "Home office", 39.0, None, ()),
            ("Softstep", "turkish cotton bath towel", "Bathroom", 34.0, "Colour", ("Bone", "Sky", "Clay")),
        ],
    ),
    {
        "role": "booking",
        "extracted": {
            "business_name": "Blowout Bar",
            "business_kind": "Blow-dry bar",
            "services": [
                {"name": "Signature blowout", "minutes": 45, "price": 55.0},
                {"name": "Updo", "minutes": 60, "price": 90.0},
            ],
        },
    },
    {
        "role": "maker",
        "extracted": {"maker": "Sweepbot", "product_type": "Robot Vacuum", "models": ["S8", "S8", "J9+", "Q5"]},
    },
]


def test_pages_become_the_commerce_pools():
    pools = firecrawl.pools_from_pages(PAGES)
    assert pools["stores"] == ("Summit Outfitter", "Kettle Works", "Linen Loft", "Desk Studio")
    kinds = {kind[0]: kind for kind in pools["product_types"]}
    assert kinds["packable rain jacket"] == (
        "packable rain jacket",
        "Outdoor",
        "Size",
        ("S", "M", "L", "XL"),
        152,
        206,
    )
    assert kinds["fleece pullover"][2] == "Colour", "a page's US spelling maps onto the template's dimension"
    assert kinds["ceramic dripper"][2:4] == (None, ())
    assert pools["makers"] == (("Sweepbot", "robot vacuum", ("S8", "J9+", "Q5")),), "duplicate models collapse"
    assert ("sleepwell gift box", 12.0) in pools["addons"]


def test_a_name_either_split_holds_is_refused():
    pools = firecrawl.pools_from_pages(PAGES)
    train_only = vocabulary.split_pool(vocabulary.STORES, "train")[0]
    with pytest.raises(ValueError, match="stores .* are in the train or eval vocabulary"):
        firecrawl.verify_disjoint({**pools, "stores": (*pools["stores"], train_only)})
    with pytest.raises(ValueError, match="no makers"):
        firecrawl.verify_disjoint({**pools, "makers": ()})


def test_every_family_builds_on_the_page_pools_and_its_oracle_scores_full_marks():
    pools = firecrawl.pools_from_pages(PAGES)
    firecrawl.verify_disjoint(pools)
    tasks = firecrawl.build_tasks(pools, 36)
    firecrawl.verify_oracles(tasks)
    assert len({task["family"] for task in tasks}) == 14
    assert all(task["split"] == "eval-firecrawl" and task["seed"] >= firecrawl.SEED_BASE for task in tasks)
    page_names = {*pools["stores"], *(maker[0] for maker in pools["makers"]), "Blowout Bar"}
    synthetic = {*vocabulary.STORES, *(maker[0] for maker in vocabulary.MAKERS)}
    worlds = json.dumps([task["world"] for task in tasks])
    assert any(name in worlds for name in page_names)
    assert not any(f'"{name}"' in worlds for name in synthetic), "no store or maker comes from the synthetic pools"


def test_grounding_keeps_only_what_the_page_text_shows():
    page = """# Kettle Works
Brewlight electric pour-over kettle $165.00
Colour: Matte Black | Polished Steel
Add a 2 Year Protection Plan for $19.99
Pairs well with: Brewlight ceramic dripper $29.95
"""
    found = {
        "store_name": "Kettle Works",
        "products": [
            {
                "brand": "Brewlight",
                "product_type": "kettle",
                "price": 165.0,
                "variant_options": ["Matte Black", "Gold"],
            },
            {"brand": "Brewlight", "product_type": "grinder", "price": 249.0, "variant_options": []},
        ],
        "addons": [{"name": "2 Year Protection Plan", "price": 19.99}, {"name": "Ceramic dripper", "price": 29.95}],
    }
    kept, dropped = firecrawl.ground("store", found, page)
    assert [(p["product_type"], p["variant_options"]) for p in kept["products"]] == [("kettle", ["Matte Black"])]
    assert [a["name"] for a in kept["addons"]] == ["2 Year Protection Plan"], "a cross-sold product is no add-on"
    assert "product Brewlight grinder 249.0" in dropped, "a price the page never shows is invented"


def test_a_booking_service_keeps_only_a_length_printed_beside_it():
    page = "Swedish Massage\n60 minutes $90\n\nHot Stone Therapy $100\n\n\n\n\nAll sessions run 15 min early check-in"
    found = {
        "business_name": "Peace Studio",
        "business_kind": "massage",
        "services": [
            {"name": "Swedish Massage", "minutes": 60, "price": 90},
            {"name": "Hot Stone Therapy", "minutes": 15, "price": 100},
            {"name": "Reiki", "minutes": 30, "price": 40},
        ],
    }
    kept, dropped = firecrawl.ground("booking", found, page)
    assert [s["name"] for s in kept["services"]] == ["Swedish Massage"]
    assert len(dropped) == 2


def test_a_name_the_vocabulary_already_holds_is_dropped_and_recorded():
    pools = firecrawl.pools_from_pages(PAGES)
    shared_kind = vocabulary.split_pool(vocabulary.PRODUCT_TYPES, "eval")[0]
    kept, dropped = firecrawl.without_shared({**pools, "product_types": (*pools["product_types"], shared_kind)})
    assert kept["product_types"] == pools["product_types"]
    assert dropped == {"product_types": [shared_kind[0].lower()]}


def test_a_service_listed_at_several_lengths_keeps_its_first():
    booking = {
        "role": "booking",
        "extracted": {
            "business_name": "Unwind Spa",
            "business_kind": "Spa",
            "services": [
                {"name": "Massage", "minutes": 60, "price": 119.0},
                {"name": "Massage", "minutes": 90, "price": 169.0},
                {"name": "Facial", "minutes": 45, "price": 89.0},
            ],
        },
    }
    (site,) = firecrawl.pools_from_pages([booking])["booking_sites"]
    assert site == ("Unwind Spa", "spa", (("Massage", 60, 119.0), ("Facial", 45, 89.0)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
