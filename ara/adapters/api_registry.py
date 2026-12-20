"""Registry of typed internal API functions exposed to the agent through one ``call_api`` tool.

Each function declares a pydantic input model (-> JSON schema for the tool definition and
runtime validation) and an async handler returning a dict. ``render`` turns the result into
a short factual sentence so it can be cited and verified like any other evidence.

The sample backend is a fake "internal directory + ticket system" loaded from JSON. In a
real deployment the handlers would call HTTP services; the registry and tool are unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ApiCallError(RuntimeError):
    pass


@dataclass(frozen=True)
class ApiFunction:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], Awaitable[dict[str, Any]]]
    render: Callable[[dict[str, Any]], str]

    def arguments_schema(self) -> dict[str, Any]:
        """A strict-mode-friendly JSON schema (no titles, closed objects, all required)."""
        raw = self.input_model.model_json_schema()
        props = {
            k: {kk: vv for kk, vv in v.items() if kk != "title"}
            for k, v in raw.get("properties", {}).items()
        }
        return {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }


class ApiRegistry:
    def __init__(self) -> None:
        self._fns: dict[str, ApiFunction] = {}

    def register(self, fn: ApiFunction) -> None:
        self._fns[fn.name] = fn

    @property
    def names(self) -> list[str]:
        return sorted(self._fns)

    def describe(self) -> str:
        return "\n".join(f"- {f.name}: {f.description}" for f in self._fns.values())

    def tool_input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "function": {"type": "string", "enum": self.names},
                "arguments": {"anyOf": [self._fns[n].arguments_schema() for n in self.names]},
            },
            "required": ["function", "arguments"],
            "additionalProperties": False,
        }

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], str]:
        fn = self._fns.get(name)
        if fn is None:
            raise ApiCallError(f"unknown function {name!r}; available: {', '.join(self.names)}")
        try:
            args = fn.input_model.model_validate(arguments)
        except ValidationError as exc:
            raise ApiCallError(f"invalid arguments for {name}: {exc.errors(include_url=False)}") from exc
        data = await fn.handler(args)
        return data, fn.render(data)


# --------------------------------------------------------------------------- sample backend


class LookupEmployee(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Full name of the employee, e.g. 'Priya Raman'")


class GetTicketStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(description="Ticket ID such as INC-1042, IT-2210 or SEC-311")


class ListTeamMembers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    team: str = Field(description="Team name, e.g. 'Payments' or 'Security'")


class FakeBackend:
    """In-memory directory + ticket data (fictional)."""

    def __init__(self, employees: list[dict[str, Any]], tickets: list[dict[str, Any]]) -> None:
        self.employees = {e["name"].lower(): e for e in employees}
        self.tickets = {t["id"].upper(): t for t in tickets}

    @classmethod
    def from_file(cls, path: str | Path) -> FakeBackend:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["employees"], data["tickets"])

    async def lookup_employee(self, args: LookupEmployee) -> dict[str, Any]:
        e = self.employees.get(args.name.strip().lower())
        if e is None:
            raise ApiCallError(f"no employee named {args.name!r}")
        return e

    async def get_ticket_status(self, args: GetTicketStatus) -> dict[str, Any]:
        t = self.tickets.get(args.ticket_id.strip().upper())
        if t is None:
            raise ApiCallError(f"ticket {args.ticket_id!r} not found")
        return t

    async def list_team_members(self, args: ListTeamMembers) -> dict[str, Any]:
        members = [e["name"] for e in self.employees.values() if e["team"].lower() == args.team.lower()]
        if not members:
            raise ApiCallError(f"no team named {args.team!r}")
        return {"team": args.team, "members": members}


def build_sample_registry(backend: FakeBackend) -> ApiRegistry:
    reg = ApiRegistry()
    reg.register(ApiFunction(
        name="lookup_employee",
        description="Internal directory: email, job title, team, manager and office of an employee.",
        input_model=LookupEmployee,
        handler=backend.lookup_employee,
        render=lambda e: (
            f"{e['name']} is the {e['title']} on the {e['team']} team; email {e['email']}; "
            f"manager {e['manager']}; office {e['office']}."
        ),
    ))
    reg.register(ApiFunction(
        name="get_ticket_status",
        description="Ticket system: status, priority, assignee and last update of a ticket "
                    "(IDs look like INC-1042, IT-2210, SEC-311).",
        input_model=GetTicketStatus,
        handler=backend.get_ticket_status,
        render=lambda t: (
            f"Ticket {t['id']} ({t['title']}) has status {t['status']}, priority {t['priority']}, "
            f"assigned to {t['assignee']}, last updated {t['updated_at']}."
        ),
    ))
    reg.register(ApiFunction(
        name="list_team_members",
        description="Internal directory: the members of a team.",
        input_model=ListTeamMembers,
        handler=backend.list_team_members,
        render=lambda d: f"The {d['team']} team members are {', '.join(d['members'])}.",
    ))
    return reg
