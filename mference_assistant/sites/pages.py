"""What a site page is made of: its numbered elements (links, buttons, checkboxes, text fields, selects), the page
fields the browser keeps for one answer, and the form state a site saves in ``world["forms"]``."""

from __future__ import annotations

from datetime import date

from mference_assistant.world import ToolInputError


def link(label: str, href: str) -> dict:
    return {"kind": "link", "label": label, "href": href}


def button(label: str, action: str, **params) -> dict:
    return {"kind": "button", "label": label, "action": action, **params}


def final_button(label: str, action: str) -> dict:
    """The button that places an order, books or submits: the browser records every press of it."""
    return {**button(label, action), "final": True}


def checkbox(label: str, checked: bool, action: str, **params) -> dict:
    return {"kind": "checkbox", "label": label, "checked": checked, "action": action, **params}


def text_field(label: str, value: str, field: str, scope: str) -> dict:
    """``scope`` is ``page`` (the browser keeps the value for this answer) or ``form`` (the site saves it)."""
    return {"kind": "text", "label": label, "value": value, "field": field, "scope": scope}


def select(label: str, options: list[str], selected: str | None, field: str, scope: str) -> dict:
    return {"kind": "select", "label": label, "options": options, "selected": selected, "field": field, "scope": scope}


def page_value(world: dict, site: dict, field: str, default: str = "") -> str:
    return world["session"]["browser"]["fields"].get(f"{site['domain']}|{field}", default)


def set_page_value(world: dict, site: dict, field: str, value: str) -> None:
    world["session"]["browser"]["fields"][f"{site['domain']}|{field}"] = value


def find_form(world: dict, site: dict, form: str) -> dict | None:
    return next((item for item in world.get("forms", []) if item["id"] == f"form-{site['domain']}-{form}"), None)


def require_form(world: dict, site: dict, form: str) -> dict:
    """The site's saved state of ``form``, made on first use."""
    item = find_form(world, site, form)
    if item is None:
        item = {
            "id": f"form-{site['domain']}-{form}",
            "site": site["domain"],
            "form": form,
            "values": {},
            "checks": {},
        }
        world.setdefault("forms", []).append(item)
    return item


def form_value(world: dict, site: dict, form: str, field: str) -> str:
    item = find_form(world, site, form)
    return item["values"].get(field, "") if item else ""


def form_checked(world: dict, site: dict, form: str, box: str, default: bool) -> bool:
    item = find_form(world, site, form)
    return item["checks"].get(box, default) if item else default


def match_option(options: list[str], wanted: str) -> str:
    """The option ``wanted`` names: equal ignoring case and spacing, else the one option it starts."""
    key = " ".join(str(wanted).lower().split())
    exact = [option for option in options if " ".join(option.lower().split()) == key]
    if exact:
        return exact[0]
    prefixed = [option for option in options if option.lower().startswith(key)] if key else []
    if len(prefixed) == 1:
        return prefixed[0]
    raise ToolInputError(f"{wanted!r} is not one of the options: {' | '.join(options)}")


def short_day(day: date) -> str:
    """``Thu, Oct 14``: how sites name a delivery day or a slot's day."""
    return f"{day.strftime('%a')}, {day.strftime('%b')} {day.day}"
