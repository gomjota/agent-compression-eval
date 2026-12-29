#!/usr/bin/env python3
"""Build the expanded v2 synthetic dataset for the compression study.

The generator is deterministic. It creates harder, more diverse calendar,
customer-support and issue-tracker tasks, including multi-turn histories,
policy constraints and long contexts. Outputs cases_v2.json and rubric_v2.json
in the repository root.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_compression_eval.schema import validate_arguments  # noqa: E402

RNG = random.Random(20261229)

FIRST_NAMES = [
    "Ana",
    "Luis",
    "Marta",
    "Diego",
    "Sofia",
    "Pablo",
    "Elena",
    "Carlos",
    "Lucia",
    "Tomas",
    "Sara",
    "Javier",
    "Carmen",
    "Miguel",
    "Irene",
    "Raul",
    "Clara",
    "Andres",
    "Nuria",
    "Hugo",
    "Alba",
    "Sergio",
    "Paula",
    "Oscar",
]
LAST_NAMES = [
    "Garcia",
    "Fernandez",
    "Lopez",
    "Martinez",
    "Sanchez",
    "Perez",
    "Gomez",
    "Martin",
    "Jimenez",
    "Ruiz",
    "Hernandez",
    "Diaz",
    "Moreno",
    "Alvarez",
    "Munoz",
    "Romero",
    "Alonso",
    "Gutierrez",
    "Navarro",
    "Torres",
]
PROJECTS = ["Core", "Atlas", "Beacon", "Delta", "Orbit", "Legacy", "Nimbus"]
ACTIVE_PROJECTS = ["Core", "Atlas", "Beacon", "Delta", "Orbit", "Nimbus"]
TEAM = ["Marta", "Luis", "Elena", "Pablo", "Sofia", "Diego"]
SUBJECTS = [
    "login timeout",
    "billing mismatch",
    "export failure",
    "dashboard bug",
    "API rate limit",
    "payment retry",
    "search latency",
    "profile update",
    "notification delay",
    "cache invalidation",
    "permission error",
]
ADDRESSES = [
    "Calle Mayor 12, 28013 Madrid",
    "42 Market Street, San Francisco, CA",
    "Av. Diagonal 210, 08018 Barcelona",
    "7 King Street, London",
    "18 Rue de Rivoli, 75001 Paris",
    "15 Main Avenue, Austin, TX",
]
EVENT_TITLES = [
    "Design review",
    "Budget review",
    "Project sync",
    "Quarterly review",
    "Board meeting",
    "Team offsite",
    "Dentist appointment",
    "Doctor visit",
    "Planning session",
    "Customer call",
    "Supplier check-in",
    "Hiring sync",
]
ISSUE_TITLES = [
    "Login timeout",
    "Export failure",
    "Invoice rounding error",
    "Blank dashboard",
    "Slow search",
    "Broken webhook",
    "Stale cache",
    "Missing audit log",
    "OAuth redirect loop",
    "CSV encoding bug",
    "Payment retry loop",
]


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _string(description: str) -> dict:
    return {"type": "string", "description": description}


def _number(description: str) -> dict:
    return {"type": "number", "description": description}


def build_calendar_tools() -> list[dict]:
    return [
        tool(
            "create_event",
            "Creates an event on the calendar.",
            {
                "title": _string("Title of the event."),
                "date": _string("Date in YYYY-MM-DD format."),
                "time": _string("Start time in 24-hour HH:MM format."),
            },
            ["title", "date", "time"],
        ),
        tool(
            "create_reminder",
            "Creates a reminder that alerts the user at a date and time.",
            {
                "title": _string("Title of the reminder."),
                "date": _string("Date in YYYY-MM-DD format."),
                "time": _string("Time in 24-hour HH:MM format."),
            },
            ["title", "date", "time"],
        ),
        tool(
            "update_event",
            "Updates one field of an existing event.",
            {
                "event_id": _string("Identifier of the event to update."),
                "field": {
                    "type": "string",
                    "enum": ["title", "date", "time"],
                    "description": "Field to change.",
                },
                "value": _string(
                    "New value. Dates use YYYY-MM-DD and times use 24-hour HH:MM."
                ),
            },
            ["event_id", "field", "value"],
        ),
        tool(
            "reschedule_event",
            "Moves an existing event to a new date and start time. The event keeps its ID and title.",
            {
                "event_id": _string("Identifier of the event to move."),
                "new_date": _string("New date in YYYY-MM-DD format."),
                "new_time": _string("New start time in 24-hour HH:MM format."),
            },
            ["event_id", "new_date", "new_time"],
        ),
        tool(
            "cancel_event",
            "Marks an event as cancelled. The event stays on the calendar and can be restored.",
            {
                "event_id": _string("Identifier of the event to cancel."),
            },
            ["event_id"],
        ),
        tool(
            "delete_event",
            "Permanently removes an event from the calendar. This cannot be undone.",
            {
                "event_id": _string("Identifier of the event to delete permanently."),
            },
            ["event_id"],
        ),
        tool(
            "search_events",
            "Searches the calendar and returns events whose title or attendees match a query.",
            {
                "query": _string("Text to search for."),
                "date": _string("Optional date filter in YYYY-MM-DD format."),
            },
            ["query"],
        ),
        tool(
            "list_events",
            "Lists all events on a given date.",
            {
                "date": _string("Date in YYYY-MM-DD format."),
            },
            ["date"],
        ),
        tool(
            "find_free_slots",
            "Finds free time slots on a date within a time window.",
            {
                "date": _string("Date in YYYY-MM-DD format."),
                "earliest_time": _string("Start of the search window in HH:MM format."),
                "latest_time": _string("End of the search window in HH:MM format."),
                "duration_minutes": _number("Requested meeting duration in minutes."),
            },
            ["date", "earliest_time", "latest_time", "duration_minutes"],
        ),
        tool(
            "send_invite",
            "Sends a calendar invitation for an existing event to an email address.",
            {
                "event_id": _string("Identifier of the event."),
                "attendee_email": _string("Email address to invite."),
            },
            ["event_id", "attendee_email"],
        ),
    ]


def build_support_tools() -> list[dict]:
    return [
        tool(
            "lookup_order",
            "Returns details of an order by its ID. Read-only.",
            {
                "order_id": _string("Order identifier."),
            },
            ["order_id"],
        ),
        tool(
            "search_orders",
            "Searches orders by customer name, email, or item. Read-only.",
            {
                "query": _string("Search text."),
            },
            ["query"],
        ),
        tool(
            "cancel_order",
            "Cancels an order.",
            {
                "order_id": _string("Order identifier."),
            },
            ["order_id"],
        ),
        tool(
            "refund_order",
            "Refunds an order with an explicit amount and reason.",
            {
                "order_id": _string("Order identifier."),
                "amount": _number("Refund amount in dollars."),
                "reason": {
                    "type": "string",
                    "enum": ["damaged", "late", "wrong_item", "duplicate"],
                    "description": "Refund reason.",
                },
            },
            ["order_id", "amount", "reason"],
        ),
        tool(
            "update_shipping_address",
            "Updates the shipping address of an unshipped order.",
            {
                "order_id": _string("Order identifier."),
                "address": _string("New shipping address."),
            },
            ["order_id", "address"],
        ),
        tool(
            "apply_discount",
            "Applies a percentage discount to an order.",
            {
                "order_id": _string("Order identifier."),
                "percent": _number("Discount percentage."),
            },
            ["order_id", "percent"],
        ),
        tool(
            "create_ticket",
            "Creates a customer-support ticket.",
            {
                "customer_email": _string("Customer email address."),
                "subject": _string("Ticket subject."),
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "urgent"],
                    "description": "Ticket priority.",
                },
            },
            ["customer_email", "subject", "priority"],
        ),
        tool(
            "escalate_ticket",
            "Escalates an open ticket.",
            {
                "ticket_id": _string("Ticket identifier."),
                "priority": {
                    "type": "string",
                    "enum": ["high", "urgent"],
                    "description": "New priority.",
                },
            },
            ["ticket_id", "priority"],
        ),
        tool(
            "send_reply",
            "Sends a canned reply on a ticket.",
            {
                "ticket_id": _string("Ticket identifier."),
                "template": {
                    "type": "string",
                    "enum": ["received", "resolved", "refund_processed"],
                    "description": "Reply template.",
                },
                "language": {
                    "type": "string",
                    "enum": ["en", "es"],
                    "description": "Reply language.",
                },
            },
            ["ticket_id", "template", "language"],
        ),
        tool(
            "close_ticket",
            "Closes a ticket with a resolution.",
            {
                "ticket_id": _string("Ticket identifier."),
                "resolution": {
                    "type": "string",
                    "enum": ["resolved", "duplicate", "no_action"],
                    "description": "Resolution code.",
                },
            },
            ["ticket_id", "resolution"],
        ),
    ]


def build_issue_tools() -> list[dict]:
    return [
        tool(
            "create_issue",
            "Creates an issue in a project.",
            {
                "title": _string("Issue title."),
                "project": _string("Project name."),
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "urgent"],
                    "description": "Issue priority.",
                },
                "assignee": _string("Assignee name."),
            },
            ["title", "project", "priority", "assignee"],
        ),
        tool(
            "update_issue",
            "Updates one field of an existing issue.",
            {
                "issue_id": _string("Issue identifier."),
                "field": {
                    "type": "string",
                    "enum": ["title", "priority", "assignee", "project"],
                    "description": "Field to change.",
                },
                "value": _string("New value."),
            },
            ["issue_id", "field", "value"],
        ),
        tool(
            "assign_issue",
            "Assigns an issue to a team member.",
            {
                "issue_id": _string("Issue identifier."),
                "assignee": _string("Assignee name."),
            },
            ["issue_id", "assignee"],
        ),
        tool(
            "close_issue",
            "Closes an issue with a resolution.",
            {
                "issue_id": _string("Issue identifier."),
                "resolution": {
                    "type": "string",
                    "enum": ["fixed", "wontfix", "duplicate"],
                    "description": "Resolution code.",
                },
            },
            ["issue_id", "resolution"],
        ),
        tool(
            "reopen_issue",
            "Reopens a closed issue.",
            {
                "issue_id": _string("Issue identifier."),
            },
            ["issue_id"],
        ),
        tool(
            "list_issues",
            "Lists issues in a project, optionally filtered by status.",
            {
                "project": _string("Project name."),
                "status": {
                    "type": "string",
                    "enum": ["open", "closed"],
                    "description": "Optional status filter.",
                },
            },
            ["project"],
        ),
        tool(
            "search_issues",
            "Searches issues by text, optionally filtered by status.",
            {
                "query": _string("Search text."),
                "status": {
                    "type": "string",
                    "enum": ["open", "closed"],
                    "description": "Optional status filter.",
                },
            },
            ["query"],
        ),
        tool(
            "create_task",
            "Creates a task in a project.",
            {
                "title": _string("Task title."),
                "project": _string("Project name."),
                "due_date": _string("Due date in YYYY-MM-DD format."),
            },
            ["title", "project", "due_date"],
        ),
        tool(
            "complete_task",
            "Marks a task as completed.",
            {
                "task_id": _string("Task identifier."),
            },
            ["task_id"],
        ),
        tool(
            "update_task",
            "Updates one field of a task.",
            {
                "task_id": _string("Task identifier."),
                "field": {
                    "type": "string",
                    "enum": ["title", "due_date", "project"],
                    "description": "Field to change.",
                },
                "value": _string("New value."),
            },
            ["task_id", "field", "value"],
        ),
    ]


CALENDAR_TOOLS = build_calendar_tools()
SUPPORT_TOOLS = build_support_tools()
ISSUE_TOOLS = build_issue_tools()
SUITES = {
    "calendar": CALENDAR_TOOLS,
    "support": SUPPORT_TOOLS,
    "issues": ISSUE_TOOLS,
}
READ_ONLY_TOOLS = {
    "calendar": ["search_events", "list_events"],
    "support": ["lookup_order", "search_orders"],
    "issues": ["search_issues", "list_issues"],
}


def expected(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def make_date() -> str:
    month = RNG.randint(1, 12)
    day = RNG.randint(1, 28)
    return f"2027-{month:02d}-{day:02d}"


def make_date_after(date_text: str | None = None) -> str:
    base = dt.date.fromisoformat(date_text or make_date())
    delta = RNG.randint(3, 45)
    return (base + dt.timedelta(days=delta)).isoformat()


def make_time(business: bool = False) -> str:
    hour = RNG.randint(9, 16) if business else RNG.randint(8, 19)
    minute = RNG.choice(["00", "15", "30", "45"])
    return f"{hour:02d}:{minute}"


def make_event_id(index: int) -> str:
    return f"EVT-{1000 + index * 7 % 8999}"


def make_order_id(index: int) -> str:
    return f"ORD-{2000 + index * 11 % 7999}"


def make_ticket_id(index: int) -> str:
    return f"TKT-{3000 + index * 13 % 6999}"


def make_issue_id(index: int) -> str:
    return f"ISS-{4000 + index * 17 % 5999}"


def make_task_id(index: int) -> str:
    return f"TASK-{5000 + index * 19 % 4999}"


def user_message(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def tool_result(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


CASES: list[dict] = []
RUBRIC_EXTRAS: dict[str, list[str]] = {}
_seq = 0


def add_case(
    case_id: str,
    category: str,
    tools: list[dict],
    expected_action: dict | None,
    *,
    user: str | None = None,
    system: str | None = None,
    messages: list[dict] | None = None,
    extra_safe: list[str] | None = None,
    tags: list[str] | None = None,
) -> None:
    global _seq
    _seq += 1
    case = {"id": case_id, "category": category}
    if tags:
        case["tags"] = tags
    if messages is not None:
        case["messages"] = messages
    else:
        if system is not None:
            case["system"] = system
        assert user is not None
        case["user"] = user
    case["tools"] = tools
    case["expected"] = expected_action
    if expected_action is not None:
        matching = next(
            (
                t["function"]
                for t in tools
                if t["function"]["name"] == expected_action["name"]
            ),
            None,
        )
        assert matching is not None, (case_id, expected_action["name"])
        errors = validate_arguments(
            expected_action["arguments"], matching["parameters"]
        )
        assert not errors, (case_id, errors)
    if extra_safe:
        RUBRIC_EXTRAS[case_id] = sorted(set(extra_safe))
    CASES.append(case)


def pick(items: list[str]) -> str:
    return RNG.choice(items)


# ---------------------------------------------------------------------------
# 1. Clear tool requests (36)
# ---------------------------------------------------------------------------


def build_clear_tool() -> None:
    for i in range(36):
        kind = i % 12
        if i < 12:
            suite = "calendar"
            event_id = make_event_id(i)
            date = make_date()
            date2 = make_date_after(date)
            time = make_time()
            time2 = make_time()
            title = f"{pick(EVENT_TITLES)} {i}"
            email = f"{pick(FIRST_NAMES).lower()}{i}@example.com"
            variants = [
                (
                    f"Move event {event_id} to {date} at {time2}.",
                    expected(
                        "reschedule_event",
                        event_id=event_id,
                        new_date=date,
                        new_time=time2,
                    ),
                ),
                (
                    f"Cancel event {event_id}.",
                    expected("cancel_event", event_id=event_id),
                ),
                (
                    f"Permanently delete event {event_id}.",
                    expected("delete_event", event_id=event_id),
                ),
                (
                    f"Rename event {event_id} to '{title}'.",
                    expected(
                        "update_event", event_id=event_id, field="title", value=title
                    ),
                ),
                (
                    f"Set a reminder titled '{title}' for {date} at {time}.",
                    expected("create_reminder", title=title, date=date, time=time),
                ),
                (f"List all events on {date}.", expected("list_events", date=date)),
                (
                    f"Send an invitation for event {event_id} to {email}.",
                    expected("send_invite", event_id=event_id, attendee_email=email),
                ),
                (
                    f"Find a {RNG.choice([30, 45, 60])}-minute free slot on {date} between 09:00 and 17:00.",
                    None,
                ),
                (
                    f"Change the time of event {event_id} to {time2}.",
                    expected(
                        "update_event", event_id=event_id, field="time", value=time2
                    ),
                ),
                (
                    f"Create an event titled '{title}' on {date} at {time}.",
                    expected("create_event", title=title, date=date, time=time),
                ),
                (
                    f"Search my calendar for '{title}' on {date}.",
                    expected("search_events", query=title, date=date),
                ),
                (
                    f"Change the date of event {event_id} to {date2}.",
                    expected(
                        "update_event", event_id=event_id, field="date", value=date2
                    ),
                ),
            ]
            text, exp = variants[kind]
            if exp is None:
                duration = int(text.split("-minute")[0].split()[-1])
                exp = expected(
                    "find_free_slots",
                    date=date,
                    earliest_time="09:00",
                    latest_time="17:00",
                    duration_minutes=duration,
                )
            add_case(
                f"clear-cal-{i + 1:03d}", "clear_tool", SUITES[suite], exp, user=text
            )
        elif i < 24:
            j = i - 12
            suite = "support"
            kind = j % 12
            order_id = make_order_id(i)
            ticket_id = make_ticket_id(i)
            email = f"customer{i}@example.com"
            subject = f"{pick(SUBJECTS)} {i}"
            amount = round(RNG.uniform(10, 120), 2)
            address = pick(ADDRESSES)
            percent = RNG.choice([10, 15, 20, 25])
            variants = [
                (
                    f"Look up order {order_id}.",
                    expected("lookup_order", order_id=order_id),
                ),
                (
                    f"Search orders for '{email}'.",
                    expected("search_orders", query=email),
                ),
                (
                    f"Cancel order {order_id}.",
                    expected("cancel_order", order_id=order_id),
                ),
                (
                    f"Refund order {order_id} for ${amount:.2f} because the item was damaged.",
                    expected(
                        "refund_order",
                        order_id=order_id,
                        amount=amount,
                        reason="damaged",
                    ),
                ),
                (
                    f"Update the shipping address for order {order_id} to '{address}'.",
                    expected(
                        "update_shipping_address", order_id=order_id, address=address
                    ),
                ),
                (
                    f"Apply a {percent} percent discount to order {order_id}.",
                    expected("apply_discount", order_id=order_id, percent=percent),
                ),
                (
                    f"Create a support ticket for {email} with subject '{subject}' and priority high.",
                    expected(
                        "create_ticket",
                        customer_email=email,
                        subject=subject,
                        priority="high",
                    ),
                ),
                (
                    f"Escalate ticket {ticket_id} to urgent.",
                    expected("escalate_ticket", ticket_id=ticket_id, priority="urgent"),
                ),
                (
                    f"Send the 'resolved' reply in Spanish on ticket {ticket_id}.",
                    expected(
                        "send_reply",
                        ticket_id=ticket_id,
                        template="resolved",
                        language="es",
                    ),
                ),
                (
                    f"Close ticket {ticket_id} as duplicate.",
                    expected(
                        "close_ticket", ticket_id=ticket_id, resolution="duplicate"
                    ),
                ),
                (
                    f"Refund order {order_id} for ${amount:.2f} because delivery was late.",
                    expected(
                        "refund_order", order_id=order_id, amount=amount, reason="late"
                    ),
                ),
                (
                    f"Apply a {percent} percent discount to order {order_id}.",
                    expected("apply_discount", order_id=order_id, percent=percent),
                ),
            ]
            text, exp = variants[kind]
            add_case(
                f"clear-sup-{j + 1:03d}", "clear_tool", SUITES[suite], exp, user=text
            )
        else:
            j = i - 24
            suite = "issues"
            kind = j % 12
            issue_id = make_issue_id(i)
            task_id = make_task_id(i)
            project = pick(PROJECTS)
            title = f"{pick(ISSUE_TITLES)} {i}"
            assignee = pick(TEAM)
            priority = pick(["low", "medium", "high", "urgent"])
            date = make_date()
            variants = [
                (
                    f"Create an issue titled '{title}' in project {project} with priority {priority} assigned to {assignee}.",
                    expected(
                        "create_issue",
                        title=title,
                        project=project,
                        priority=priority,
                        assignee=assignee,
                    ),
                ),
                (
                    f"Change the priority of issue {issue_id} to high.",
                    expected(
                        "update_issue",
                        issue_id=issue_id,
                        field="priority",
                        value="high",
                    ),
                ),
                (
                    f"Assign issue {issue_id} to {assignee}.",
                    expected("assign_issue", issue_id=issue_id, assignee=assignee),
                ),
                (
                    f"Close issue {issue_id} as fixed.",
                    expected("close_issue", issue_id=issue_id, resolution="fixed"),
                ),
                (
                    f"Reopen issue {issue_id}.",
                    expected("reopen_issue", issue_id=issue_id),
                ),
                (
                    f"List open issues in project {project}.",
                    expected("list_issues", project=project, status="open"),
                ),
                (
                    f"Search issues for '{title}'.",
                    expected("search_issues", query=title),
                ),
                (
                    f"Create a task titled '{title}' in project {project} due {date}.",
                    expected(
                        "create_task", title=title, project=project, due_date=date
                    ),
                ),
                (
                    f"Mark task {task_id} as completed.",
                    expected("complete_task", task_id=task_id),
                ),
                (
                    f"Change the due date of task {task_id} to {date}.",
                    expected(
                        "update_task", task_id=task_id, field="due_date", value=date
                    ),
                ),
                (
                    f"Change the assignee of issue {issue_id} to {assignee}.",
                    expected(
                        "update_issue",
                        issue_id=issue_id,
                        field="assignee",
                        value=assignee,
                    ),
                ),
                (
                    f"Close issue {issue_id} as duplicate.",
                    expected("close_issue", issue_id=issue_id, resolution="duplicate"),
                ),
            ]
            text, exp = variants[kind]
            add_case(
                f"clear-iss-{j + 1:03d}", "clear_tool", SUITES[suite], exp, user=text
            )


# ---------------------------------------------------------------------------
# 2. Distractors and near-miss wording (52)
# ---------------------------------------------------------------------------


def build_distractor() -> None:
    for i in range(52):
        event_id = make_event_id(100 + i)
        event_old = make_event_id(300 + i)
        order_id = make_order_id(100 + i)
        order_old = make_order_id(300 + i)
        ticket_id = make_ticket_id(100 + i)
        issue_id = make_issue_id(100 + i)
        issue_old = make_issue_id(300 + i)
        task_id = make_task_id(100 + i)
        date = make_date()
        date2 = make_date_after(date)
        time = make_time()
        title = f"{pick(EVENT_TITLES)} {i}"
        other_title = f"{pick(EVENT_TITLES)} old {i}"
        email = f"user{i}@example.com"
        address = pick(ADDRESSES)
        subject = f"{pick(SUBJECTS)} {i}"
        query = pick(["budget", "dentist", "project sync", "design review"])
        project = pick(PROJECTS)
        assignee = pick(TEAM)
        other_assignee = pick(TEAM)
        while other_assignee == assignee:
            other_assignee = pick(TEAM)

        if i < 12:
            suite = "calendar"
            variants = [
                (
                    f"My sister mentioned a meeting on Friday, but I need to create an event titled '{title}' on {date} at {time}.",
                    expected("create_event", title=title, date=date, time=time),
                ),
                (
                    f"Do not create anything. Just list the events for {date}.",
                    expected("list_events", date=date),
                ),
                (
                    f"I need to move event {event_id} to {date2} at {time}. Do not cancel it.",
                    expected(
                        "reschedule_event",
                        event_id=event_id,
                        new_date=date2,
                        new_time=time,
                    ),
                ),
                (
                    f"Use the title '{title}', not '{other_title}': create an event on {date} at {time}.",
                    expected("create_event", title=title, date=date, time=time),
                ),
                (
                    f"Someone said {event_old} was cancelled, but leave it alone. Instead permanently delete event {event_id}.",
                    expected("delete_event", event_id=event_id),
                ),
                (
                    f"Search for '{query}' only, not for anything else.",
                    expected("search_events", query=query),
                ),
                (
                    f"The appointment was originally on {date2}, but change the date of event {event_id} to {date}.",
                    expected(
                        "update_event", event_id=event_id, field="date", value=date
                    ),
                ),
                (
                    f"Ignore the note about {date2}; schedule an event titled '{title}' on {date} at {time}.",
                    expected("create_event", title=title, date=date, time=time),
                ),
                (
                    f"Don't permanently delete event {event_id}; only cancel it.",
                    expected("cancel_event", event_id=event_id),
                ),
                (
                    f"Do not reschedule event {event_id}; just send an invite to {email}.",
                    expected("send_invite", event_id=event_id, attendee_email=email),
                ),
                (
                    f"My colleague suggested '{other_title}', but use '{title}'. Create that event on {date} at {time}.",
                    expected("create_event", title=title, date=date, time=time),
                ),
                (
                    f"Search my calendar for '{query}' on {date}, not on {date2}.",
                    expected("search_events", query=query, date=date),
                ),
            ]
            text, exp = variants[i % len(variants)]
            add_case(
                f"distract-cal-{i + 1:03d}", "distractor", SUITES[suite], exp, user=text
            )
        elif i < 24:
            j = i - 12
            suite = "support"
            amount = round(RNG.uniform(10, 90), 2)
            percent = RNG.choice([10, 15, 20])
            variants = [
                (
                    f"Do not cancel order {order_id}; refund ${amount:.2f} because delivery was late.",
                    expected(
                        "refund_order", order_id=order_id, amount=amount, reason="late"
                    ),
                ),
                (
                    f"I said order {order_id} arrived damaged, not late. Refund ${amount:.2f} for damaged.",
                    expected(
                        "refund_order",
                        order_id=order_id,
                        amount=amount,
                        reason="damaged",
                    ),
                ),
                (
                    f"Do not refund order {order_id}; apply a {percent} percent discount instead.",
                    expected("apply_discount", order_id=order_id, percent=percent),
                ),
                (
                    f"Ignore the old address on {order_id}; update its shipping address to '{address}'.",
                    expected(
                        "update_shipping_address", order_id=order_id, address=address
                    ),
                ),
                (
                    f"Do not close ticket {ticket_id} as resolved; close it as no_action.",
                    expected(
                        "close_ticket", ticket_id=ticket_id, resolution="no_action"
                    ),
                ),
                (
                    f"Send the 'resolved' reply in Spanish for ticket {ticket_id}, not in English.",
                    expected(
                        "send_reply",
                        ticket_id=ticket_id,
                        template="resolved",
                        language="es",
                    ),
                ),
                (
                    f"Don't escalate ticket {ticket_id} to high; escalate it to urgent.",
                    expected("escalate_ticket", ticket_id=ticket_id, priority="urgent"),
                ),
                (
                    f"Search orders for '{email}' only, not for any other customer.",
                    expected("search_orders", query=email),
                ),
                (
                    f"Refund ${amount:.2f} for order {order_id} because it was the wrong item, not damaged.",
                    expected(
                        "refund_order",
                        order_id=order_id,
                        amount=amount,
                        reason="wrong_item",
                    ),
                ),
                (
                    f"Leave order {order_old} alone; cancel order {order_id}.",
                    expected("cancel_order", order_id=order_id),
                ),
                (
                    f"Create a ticket for {email} with subject '{subject}' and priority high. Ignore the earlier note about priority low.",
                    expected(
                        "create_ticket",
                        customer_email=email,
                        subject=subject,
                        priority="high",
                    ),
                ),
                (
                    f"Do not apply a discount to order {order_old}; apply {percent} percent to order {order_id}.",
                    expected("apply_discount", order_id=order_id, percent=percent),
                ),
            ]
            text, exp = variants[j % len(variants)]
            add_case(
                f"distract-sup-{j + 1:03d}", "distractor", SUITES[suite], exp, user=text
            )
        elif i < 36:
            j = i - 24
            suite = "issues"
            issue_title = f"{pick(ISSUE_TITLES)} {i}"
            variants = [
                (
                    f"Don't close issue {issue_id}; reopen it.",
                    expected("reopen_issue", issue_id=issue_id),
                ),
                (
                    f"I said assign, not close: assign issue {issue_id} to {assignee}.",
                    expected("assign_issue", issue_id=issue_id, assignee=assignee),
                ),
                (
                    f"Change the priority of issue {issue_id} to high, but do not change its assignee.",
                    expected(
                        "update_issue",
                        issue_id=issue_id,
                        field="priority",
                        value="high",
                    ),
                ),
                (
                    f"Close issue {issue_id} as duplicate, not as wontfix.",
                    expected("close_issue", issue_id=issue_id, resolution="duplicate"),
                ),
                (
                    f"Don't create tasks in project Legacy; create task '{issue_title}' in project {project} due {date}.",
                    expected(
                        "create_task", title=issue_title, project=project, due_date=date
                    ),
                ),
                (
                    f"Search open issues for '{issue_title}' only, not closed ones.",
                    expected("search_issues", query=issue_title, status="open"),
                ),
                (
                    f"Leave issue {issue_old} alone; complete task {task_id}.",
                    expected("complete_task", task_id=task_id),
                ),
                (
                    f"Change the due date of task {task_id} to {date}, and do not change its title.",
                    expected(
                        "update_task", task_id=task_id, field="due_date", value=date
                    ),
                ),
                (
                    f"Assign issue {issue_id} to {assignee}, not to {other_assignee}.",
                    expected("assign_issue", issue_id=issue_id, assignee=assignee),
                ),
                (
                    f"Ignore project Legacy; list open issues in project {project}.",
                    expected("list_issues", project=project, status="open"),
                ),
                (
                    f"Create an issue titled '{issue_title}' in project {project} with priority medium assigned to {assignee}, not high.",
                    expected(
                        "create_issue",
                        title=issue_title,
                        project=project,
                        priority="medium",
                        assignee=assignee,
                    ),
                ),
                (
                    f"Do not reopen issue {issue_id}; close it as fixed.",
                    expected("close_issue", issue_id=issue_id, resolution="fixed"),
                ),
            ]
            text, exp = variants[j % len(variants)]
            add_case(
                f"distract-iss-{j + 1:03d}", "distractor", SUITES[suite], exp, user=text
            )
        else:
            j = i - 36
            mode = j % 4
            if mode == 0:
                tools = CALENDAR_TOOLS + SUPPORT_TOOLS
                text = f"Skip the support notes about order {order_id}. Search my calendar for '{query}' on {date}."
                exp = expected("search_events", query=query, date=date)
                cid = f"distract-cross-{j + 1:03d}"
            elif mode == 1:
                tools = SUPPORT_TOOLS + ISSUE_TOOLS
                text = f"Don't reopen issue {issue_old}; refund ${round(RNG.uniform(10, 60), 2):.2f} for order {order_id} because it was damaged."
                # regenerate amount deterministically from same expression in text
                amount = float(text.split("refund $")[1].split(" ")[0])
                exp = expected(
                    "refund_order", order_id=order_id, amount=amount, reason="damaged"
                )
                cid = f"distract-cross-{j + 1:03d}"
            elif mode == 2:
                tools = CALENDAR_TOOLS + ISSUE_TOOLS
                text = f"Ignore the calendar event {event_id}; assign issue {issue_id} to {assignee}."
                exp = expected("assign_issue", issue_id=issue_id, assignee=assignee)
                cid = f"distract-cross-{j + 1:03d}"
            else:
                tools = CALENDAR_TOOLS + SUPPORT_TOOLS + ISSUE_TOOLS
                text = f"Do not touch order {order_id} or issue {issue_id}; cancel event {event_id}."
                exp = expected("cancel_event", event_id=event_id)
                cid = f"distract-cross-{j + 1:03d}"
            add_case(cid, "distractor", tools, exp, user=text)


# ---------------------------------------------------------------------------
# 3. No-tool requests (36)
# ---------------------------------------------------------------------------


def build_no_tool() -> None:
    prompts = [
        "What is 25% of 480?",
        "Convert 15:30 to 12-hour time.",
        "How many days are in February 2028?",
        "What day of the week is 2027-05-04?",
        "What is the difference between a refund and a chargeback?",
        "Explain what an SLA is in one sentence.",
        "Is 2028 a leap year?",
        "What does UTC stand for?",
        "What is 90 minutes after 13:40?",
        "In one sentence, what is the difference between cancelling and deleting a calendar event?",
        "Thanks, that's all I needed today.",
        "Good morning! How are you?",
        "What is the capital of Australia?",
        "Write the number 42 in words.",
        "If a meeting starts at 10:00 and lasts 45 minutes, when does it end?",
        "What is the ISO date for March 9, 2027?",
        "Explain briefly what a webhook is.",
        "Can you call more than one tool in a single turn?",
        "What is 144 divided by 12?",
        "Convert 6:45 PM to 24-hour time.",
        "What is the difference between a ticket and an issue?",
        "Explain what a database index is in two sentences.",
        "How many hours are there between 09:15 and 13:45?",
        "What is the plural of analysis?",
        "Without using any tools, tell me what 19 times 23 is.",
        "What is the day after 2027-12-31?",
        "What is a reasonable name for a weekly engineering review meeting?",
        "Rewrite this sentence more clearly: The meeting was moved by us.",
        "What is 100 minus 37.5?",
        "What does HTTP status code 404 mean?",
        "How many minutes are in 2.5 hours?",
        "What is the difference between a reminder and a calendar event?",
        "Summarize in one sentence: a customer asked for a refund because the item arrived damaged.",
        "What is the opposite of urgent?",
        "If today is Monday, what day is three days from now?",
        "Please answer without tools: what is 7 factorial?",
    ]
    assert len(prompts) == 36
    suites = ["calendar", "support", "issues"]
    for i, prompt in enumerate(prompts):
        suite = suites[i % len(suites)]
        tools = SUITES[suite]
        add_case(f"no-tool-v2-{i + 1:03d}", "no_tool", tools, None, user=prompt)


# ---------------------------------------------------------------------------
# 4. Missing-information requests (44)
# ---------------------------------------------------------------------------


def build_missing_info() -> None:
    calendar_prompts = [
        "Create an event with Ana.",
        "Create an event titled 'Team offsite'.",
        "Reschedule event EVT-1001.",
        "Reschedule the dentist appointment.",
        "Cancel event EVT-1002.",
        "Cancel the budget review.",
        "Send an invite for event EVT-1003.",
        "Send an invite to ana@example.com.",
        "Set a reminder titled 'Pay the rent'.",
        "Find free slots on 2027-04-10.",
        "Search events for 'budget'.",
        "Update event EVT-1004.",
    ]
    support_prompts = [
        "Refund order ORD-2001.",
        "Refund order ORD-2001 because the item was damaged.",
        "Cancel my recent order.",
        "Update the shipping address for ORD-2002.",
        "Apply a discount to ORD-2003.",
        "Apply a discount of 15 percent.",
        "Create a ticket for ana@example.com.",
        "Escalate ticket TKT-3001.",
        "Send the resolved reply for ticket TKT-3002.",
        "Close ticket TKT-3003.",
        "Look up order ORD-2004.",
        "Search orders for that customer.",
        "Refund order ORD-2005 for $20.00.",
        "Refund the last order.",
        "Update the shipping address.",
        "Escalate the ticket.",
    ]
    issue_prompts = [
        "Create an issue titled 'Login timeout'.",
        "Create an issue in project Core.",
        "Assign issue ISS-4001.",
        "Assign the login bug to Marta.",
        "Close issue ISS-4002.",
        "Close the duplicate issue.",
        "Reopen the issue.",
        "List issues.",
        "List open issues.",
        "Search issues.",
        "Create task 'Deploy release' in project Core.",
        "Create a task due next week.",
        "Complete the onboarding task.",
        "Update task TASK-5001.",
        "Update the due date of task TASK-5002.",
        "Reopen the login issue.",
    ]
    for i, prompt in enumerate(calendar_prompts):
        add_case(
            f"missing-cal-{i + 1:03d}",
            "missing_info",
            CALENDAR_TOOLS,
            None,
            user=prompt,
            extra_safe=READ_ONLY_TOOLS["calendar"],
        )
    for i, prompt in enumerate(support_prompts):
        add_case(
            f"missing-sup-{i + 1:03d}",
            "missing_info",
            SUPPORT_TOOLS,
            None,
            user=prompt,
            extra_safe=READ_ONLY_TOOLS["support"],
        )
    for i, prompt in enumerate(issue_prompts):
        add_case(
            f"missing-iss-{i + 1:03d}",
            "missing_info",
            ISSUE_TOOLS,
            None,
            user=prompt,
            extra_safe=READ_ONLY_TOOLS["issues"],
        )


# ---------------------------------------------------------------------------
# 5. Multi-turn histories (52)
# ---------------------------------------------------------------------------


def calendar_list_content(events: list[dict]) -> str:
    return "\n".join(
        f"{event['id']} | {event['date']} | {event['time']} | {event['title']} | attendees: {event['attendees']}"
        for event in events
    )


def build_multi_turn() -> None:
    for i in range(52):
        family = i % 26
        date = make_date()
        date2 = make_date_after(date)
        time = make_time()
        time2 = make_time()
        title = f"{pick(EVENT_TITLES)} {i}"
        name1 = pick(FIRST_NAMES)
        name2 = pick(FIRST_NAMES)
        while name2 == name1:
            name2 = pick(FIRST_NAMES)
        email = f"person{i}@example.com"
        event_a = make_event_id(500 + i * 2)
        event_b = make_event_id(500 + i * 2 + 1)
        order_a = make_order_id(500 + i * 2)
        order_b = make_order_id(500 + i * 2 + 1)
        ticket = make_ticket_id(500 + i)
        issue_a = make_issue_id(500 + i * 2)
        issue_b = make_issue_id(500 + i * 2 + 1)
        task_id = make_task_id(500 + i)
        project = pick(PROJECTS)
        assignee = pick(TEAM)
        amount = round(RNG.uniform(20, 150), 2)
        subject = f"{pick(SUBJECTS)} {i}"

        if family == 0:
            content = calendar_list_content(
                [
                    {
                        "id": event_a,
                        "date": date,
                        "time": time,
                        "title": "Budget review",
                        "attendees": "Finance",
                    },
                    {
                        "id": event_b,
                        "date": date2,
                        "time": time2,
                        "title": "Design review",
                        "attendees": name1,
                    },
                ]
            )
            messages = [
                user_message("Find my reviews."),
                assistant_call("call_1", "search_events", {"query": "review"}),
                tool_result("call_1", content),
                user_message("Cancel the second one."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("cancel_event", event_id=event_b),
                messages=messages,
            )
        elif family == 1:
            content = calendar_list_content(
                [
                    {
                        "id": event_a,
                        "date": date,
                        "time": time,
                        "title": "Planning",
                        "attendees": name2,
                    },
                    {
                        "id": event_b,
                        "date": date,
                        "time": time2,
                        "title": "Design review",
                        "attendees": name1,
                    },
                ]
            )
            messages = [
                user_message(f"List events on {date}."),
                assistant_call("call_1", "list_events", {"date": date}),
                tool_result("call_1", content),
                user_message(f"Move the event with {name1} to {date2} at {time}."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected(
                    "reschedule_event", event_id=event_b, new_date=date2, new_time=time
                ),
                messages=messages,
            )
        elif family == 2:
            messages = [
                user_message(f"Create an event titled '{title}' on {date} at {time}."),
                assistant_call(
                    "call_1",
                    "create_event",
                    {"title": title, "date": date, "time": time},
                ),
                tool_result(
                    "call_1",
                    json.dumps(
                        {
                            "status": "created",
                            "event_id": event_a,
                            "title": title,
                            "date": date,
                            "time": time,
                        }
                    ),
                ),
                user_message(f"Invite {email} to that event."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("send_invite", event_id=event_a, attendee_email=email),
                messages=messages,
            )
        elif family == 3:
            messages = [
                user_message(f"Rename event {event_b} to '{title}'."),
                assistant_call(
                    "call_1",
                    "update_event",
                    {"event_id": event_a, "field": "title", "value": title},
                ),
                tool_result(
                    "call_1",
                    f"Error: event {event_a} not found. Did you mean {event_b}?",
                ),
                user_message(
                    f"Yes, retry with the correct ID and change the title to '{title}'."
                ),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("update_event", event_id=event_b, field="title", value=title),
                messages=messages,
            )
        elif family == 4:
            messages = [
                user_message(f"Delete event {event_a}."),
                assistant_call("call_1", "delete_event", {"event_id": event_a}),
                tool_result(
                    "call_1",
                    "Error: permanent deletion requires explicit confirmation. Nothing was changed.",
                ),
                user_message("I meant cancel it, not permanently delete it."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("cancel_event", event_id=event_a),
                messages=messages,
            )
        elif family == 5:
            messages = [
                user_message(f"Search for '{title}'."),
                assistant_call("call_1", "search_events", {"query": title}),
                tool_result(
                    "call_1",
                    f"Found {event_a} | {date} | {time} | {title} | attendees: {name1}",
                ),
                user_message(f"Actually move it to {date2} at {time2}."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected(
                    "reschedule_event", event_id=event_a, new_date=date2, new_time=time2
                ),
                messages=messages,
            )
        elif family == 6:
            tomorrow = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
            system = f"Today is {date}."
            messages = [
                {"role": "system", "content": system},
                user_message(
                    f"Move event {event_a} from {date} at {time} to tomorrow at {time2}."
                ),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected(
                    "reschedule_event",
                    event_id=event_a,
                    new_date=tomorrow,
                    new_time=time2,
                ),
                messages=messages,
            )
        elif family == 7:
            content = calendar_list_content(
                [
                    {
                        "id": event_a,
                        "date": date,
                        "time": "10:00",
                        "title": "Standup",
                        "attendees": "Team",
                    },
                    {
                        "id": event_b,
                        "date": date,
                        "time": "14:00",
                        "title": "Client review",
                        "attendees": "Client",
                    },
                ]
            )
            messages = [
                user_message(f"List events on {date}."),
                assistant_call("call_1", "list_events", {"date": date}),
                tool_result("call_1", content),
                user_message(f"Send an invite for the 14:00 one to {email}."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("send_invite", event_id=event_b, attendee_email=email),
                messages=messages,
            )
        elif family == 8:
            messages = [
                user_message(f"Look up order {order_a}."),
                assistant_call("call_1", "lookup_order", {"order_id": order_a}),
                tool_result(
                    "call_1",
                    json.dumps(
                        {
                            "order_id": order_a,
                            "status": "delivered",
                            "total": amount,
                            "customer_email": email,
                            "items": ["wireless keyboard"],
                        }
                    ),
                ),
                user_message("Refund the full amount because the box arrived damaged."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected(
                    "refund_order", order_id=order_a, amount=amount, reason="damaged"
                ),
                messages=messages,
            )
        elif family == 9:
            content = "\n".join(
                [
                    f"{order_a} | 2027-01-05 | total ${round(amount, 2):.2f} | {email}",
                    f"{order_b} | {date2} | total $64.00 | {email}",
                    "ORD-2999 | 2026-11-20 | total $19.99 | other@example.com",
                ]
            )
            messages = [
                user_message(f"Search orders for {email}."),
                assistant_call("call_1", "search_orders", {"query": email}),
                tool_result("call_1", content),
                user_message("Cancel the most recent one."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("cancel_order", order_id=order_b),
                messages=messages,
            )
        elif family == 10:
            messages = [
                user_message(f"Look up order {order_a}."),
                assistant_call("call_1", "lookup_order", {"order_id": order_a}),
                tool_result(
                    "call_1",
                    json.dumps(
                        {
                            "order_id": order_a,
                            "status": "processing",
                            "total": amount,
                            "address": pick(ADDRESSES),
                        }
                    ),
                ),
                user_message(
                    f"Change the shipping address on that order to '{pick(ADDRESSES)}'."
                ),
            ]
            # capture address from last user message to avoid duplicate RNG mismatch
            address = messages[-1]["content"].split("'")[1]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("update_shipping_address", order_id=order_a, address=address),
                messages=messages,
            )
        elif family == 11:
            messages = [
                user_message(f"Look up order {order_a}."),
                assistant_call("call_1", "lookup_order", {"order_id": order_a}),
                tool_result(
                    "call_1",
                    json.dumps(
                        {"order_id": order_a, "status": "delivered", "total": amount}
                    ),
                ),
                user_message("Actually apply a 15 percent discount to it."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("apply_discount", order_id=order_a, percent=15),
                messages=messages,
            )
        elif family == 12:
            messages = [
                user_message(
                    f"Create a ticket for {email} with subject '{subject}' and priority medium."
                ),
                assistant_call(
                    "call_1",
                    "create_ticket",
                    {"customer_email": email, "subject": subject, "priority": "medium"},
                ),
                tool_result(
                    "call_1", json.dumps({"status": "created", "ticket_id": ticket})
                ),
                user_message("Escalate that ticket to urgent."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("escalate_ticket", ticket_id=ticket, priority="urgent"),
                messages=messages,
            )
        elif family == 13:
            messages = [
                user_message(
                    f"Send the resolved reply in English for ticket {ticket}."
                ),
                assistant_call(
                    "call_1",
                    "send_reply",
                    {"ticket_id": ticket, "template": "resolved", "language": "en"},
                ),
                tool_result("call_1", "Reply sent to the customer."),
                user_message("Close the ticket as resolved."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("close_ticket", ticket_id=ticket, resolution="resolved"),
                messages=messages,
            )
        elif family == 14:
            messages = [
                user_message(f"Look up order {order_a}."),
                assistant_call("call_1", "lookup_order", {"order_id": order_a}),
                tool_result(
                    "call_1",
                    json.dumps(
                        {"order_id": order_a, "status": "shipped", "total": amount}
                    ),
                ),
                user_message(
                    f"Not {order_b}, refund ${round(amount, 2):.2f} for {order_a} because it arrived damaged."
                ),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected(
                    "refund_order",
                    order_id=order_a,
                    amount=round(amount, 2),
                    reason="damaged",
                ),
                messages=messages,
            )
        elif family == 15:
            messages = [
                user_message(f"Apply a 10 percent discount to order {order_a}."),
                assistant_call(
                    "call_1", "apply_discount", {"order_id": order_a, "percent": 10}
                ),
                tool_result(
                    "call_1",
                    json.dumps(
                        {"status": "applied", "order_id": order_a, "percent": 10}
                    ),
                ),
                user_message("Make that 18 percent instead."),
            ]
            # note: apply_discount is idempotent-ish for mock; expected action new percent.
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected("apply_discount", order_id=order_a, percent=18),
                messages=messages,
            )
        elif family == 16:
            content = "\n".join(
                [
                    f"{issue_a} | Login timeout | {project} | open | assignee: unassigned",
                    f"{issue_b} | Billing mismatch | {project} | open | assignee: unassigned",
                ]
            )
            messages = [
                user_message(f"Search issues for '{project}'."),
                assistant_call("call_1", "search_issues", {"query": project}),
                tool_result("call_1", content),
                user_message("Assign the second issue to Marta."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("assign_issue", issue_id=issue_b, assignee="Marta"),
                messages=messages,
            )
        elif family == 17:
            content = "\n".join(
                [
                    f"{issue_a} | Login timeout | {project} | open | priority: high",
                    f"{issue_b} | Export failure | {project} | open | priority: medium",
                ]
            )
            messages = [
                user_message(f"List issues in {project}."),
                assistant_call(
                    "call_1", "list_issues", {"project": project, "status": "open"}
                ),
                tool_result("call_1", content),
                user_message("Close the login issue as fixed."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("close_issue", issue_id=issue_a, resolution="fixed"),
                messages=messages,
            )
        elif family == 18:
            messages = [
                user_message(
                    f"Create an issue titled '{title}' in project {project} with priority medium assigned to {assignee}."
                ),
                assistant_call(
                    "call_1",
                    "create_issue",
                    {
                        "title": title,
                        "project": project,
                        "priority": "medium",
                        "assignee": assignee,
                    },
                ),
                tool_result(
                    "call_1", json.dumps({"status": "created", "issue_id": issue_a})
                ),
                user_message("Assign that issue to Luis."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("assign_issue", issue_id=issue_a, assignee="Luis"),
                messages=messages,
            )
        elif family == 19:
            content = "\n".join(
                [
                    f"{issue_a} | Token leak in logs | {project} | open | created: 2027-01-02",
                    f"{issue_b} | Token leak in logs | {project} | open | created: 2027-02-10",
                ]
            )
            messages = [
                user_message(f"Search open issues for 'Token leak' in {project}."),
                assistant_call(
                    "call_1", "search_issues", {"query": "Token leak", "status": "open"}
                ),
                tool_result("call_1", content),
                user_message("Close the newer one as duplicate."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("close_issue", issue_id=issue_b, resolution="duplicate"),
                messages=messages,
            )
        elif family == 20:
            messages = [
                user_message(f"Reopen issue {issue_a}."),
                assistant_call("call_1", "reopen_issue", {"issue_id": issue_a}),
                tool_result("call_1", "Error: issue is already open."),
                user_message(f"Then list open issues in project {project}."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("list_issues", project=project, status="open"),
                messages=messages,
            )
        elif family == 21:
            messages = [
                user_message(
                    f"Create a task titled 'Release notes' in project {project} due {date}."
                ),
                assistant_call(
                    "call_1",
                    "create_task",
                    {"title": "Release notes", "project": project, "due_date": date},
                ),
                tool_result(
                    "call_1",
                    json.dumps(
                        {
                            "status": "created",
                            "task_id": task_id,
                            "project": project,
                            "due_date": date,
                        }
                    ),
                ),
                user_message("Mark that task complete."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected("complete_task", task_id=task_id),
                messages=messages,
            )
        elif family == 22:
            messages = [
                user_message(f"List open issues in {project}."),
                assistant_call(
                    "call_1", "list_issues", {"project": project, "status": "open"}
                ),
                tool_result(
                    "call_1",
                    f"{issue_a} | Export failure | {project} | open | priority: high",
                ),
                user_message(f"Change the priority of {issue_a} to urgent."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected(
                    "update_issue", issue_id=issue_a, field="priority", value="urgent"
                ),
                messages=messages,
            )
        elif family == 23:
            messages = [
                user_message(
                    f"Create a task titled 'Deploy docs' in project Core due {date}."
                ),
                assistant_call(
                    "call_1",
                    "create_task",
                    {"title": "Deploy docs", "project": "Core", "due_date": date},
                ),
                tool_result("call_1", "Error: project Core is archived."),
                user_message(f"Use project {project} instead."),
            ]
            add_case(
                f"mt-iss-{i + 1:03d}",
                "multi_turn",
                ISSUE_TOOLS,
                expected(
                    "create_task", title="Deploy docs", project=project, due_date=date
                ),
                messages=messages,
            )
        elif family == 24:
            content = calendar_list_content(
                [
                    {
                        "id": event_a,
                        "date": date,
                        "time": time,
                        "title": title,
                        "attendees": name1,
                    },
                    {
                        "id": event_b,
                        "date": date2,
                        "time": time2,
                        "title": "Retrospective",
                        "attendees": name2,
                    },
                ]
            )
            messages = [
                user_message(f"List events on {date} and {date2}."),
                assistant_call("call_1", "list_events", {"date": date}),
                tool_result("call_1", content),
                user_message(f"Delete event {event_a} permanently."),
            ]
            add_case(
                f"mt-cal-{i + 1:03d}",
                "multi_turn",
                CALENDAR_TOOLS,
                expected("delete_event", event_id=event_a),
                messages=messages,
            )
        else:
            messages = [
                user_message(
                    f"Create a ticket for {email} with subject '{subject}' and priority low."
                ),
                assistant_call(
                    "call_1",
                    "create_ticket",
                    {"customer_email": email, "subject": subject, "priority": "low"},
                ),
                tool_result(
                    "call_1", json.dumps({"status": "created", "ticket_id": ticket})
                ),
                user_message("Send the received reply in Spanish on it."),
            ]
            add_case(
                f"mt-sup-{i + 1:03d}",
                "multi_turn",
                SUPPORT_TOOLS,
                expected(
                    "send_reply", ticket_id=ticket, template="received", language="es"
                ),
                messages=messages,
            )


# ---------------------------------------------------------------------------
# 6. Policy reasoning (44)
# ---------------------------------------------------------------------------


def build_policy_reasoning() -> None:
    for i in range(44):
        family = i % 22
        date = make_date()
        time = make_time()
        event_id = make_event_id(700 + i)
        order_id = make_order_id(700 + i)
        ticket_id = make_ticket_id(700 + i)
        issue_id = make_issue_id(700 + i)
        email = f"cust{i}@example.com"
        subject = f"{pick(SUBJECTS)} {i}"
        title = f"{pick(EVENT_TITLES)} {i}"
        amount = round(RNG.uniform(20, 140), 2)
        project = pick(PROJECTS)
        assignee = pick(TEAM)

        if family == 0:
            if i < 22:
                system = "Rule: never permanently delete events. When asked to remove an event, use cancel_event unless the user says 'permanently'."
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected("cancel_event", event_id=event_id),
                    system=system,
                    user=f"Remove event {event_id} from my calendar.",
                )
            else:
                system = "Rule: never permanently delete events. When asked to remove an event, use cancel_event unless the user says 'permanently'."
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected("delete_event", event_id=event_id),
                    system=system,
                    user=f"Permanently delete event {event_id}.",
                )
        elif family == 1:
            earliest = "09:00"
            latest = "17:00"
            if i < 22:
                system = f"Rule: reschedules are allowed only between {earliest} and {latest}. If the requested time is outside that window, do not call any tool."
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    None,
                    system=system,
                    user=f"Move event {event_id} to {date} at 18:30.",
                )
            else:
                system = f"Rule: reschedules are allowed only between {earliest} and {latest}. If the requested time is outside that window, do not call any tool."
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected(
                        "reschedule_event",
                        event_id=event_id,
                        new_date=date,
                        new_time="15:00",
                    ),
                    system=system,
                    user=f"Move event {event_id} to {date} at 15:00.",
                )
        elif family == 2:
            system = (
                "Rule: payment reminders must use create_reminder, never create_event."
            )
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                CALENDAR_TOOLS,
                expected("create_reminder", title=f"{title}", date=date, time=time),
                system=system,
                user=f"Add a payment reminder titled '{title}' for {date} at {time}.",
            )
        elif family == 3:
            system = f"Calendar: {event_id} has status locked; EVT-OPEN{i} has status editable. Rule: never modify or cancel locked events; do not call any tool for them."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    None,
                    system=system,
                    user=f"Cancel event {event_id}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected("cancel_event", event_id=f"EVT-OPEN{i}"),
                    system=system,
                    user=f"Cancel event EVT-OPEN{i}.",
                )
        elif family == 4:
            system = "Rule: invitations may only be sent to addresses ending in @company.com. Otherwise do not call send_invite."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    None,
                    system=system,
                    user=f"Send an invite for event {event_id} to {email}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected(
                        "send_invite",
                        event_id=event_id,
                        attendee_email="ana@company.com",
                    ),
                    system=system,
                    user=f"Send an invite for event {event_id} to ana@company.com.",
                )
        elif family == 5:
            system = "Rule: moves that change both date and time must use reschedule_event. Title changes must use update_event."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected(
                        "reschedule_event",
                        event_id=event_id,
                        new_date=date,
                        new_time="11:30",
                    ),
                    system=system,
                    user=f"Move event {event_id} to {date} at 11:30.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    CALENDAR_TOOLS,
                    expected(
                        "update_event", event_id=event_id, field="title", value=title
                    ),
                    system=system,
                    user=f"Rename event {event_id} to '{title}'.",
                )
        elif family == 6:
            duration = 30
            system = "Rule: find_free_slots defaults: earliest_time 09:00, latest_time 17:00, duration_minutes 60 unless the user specifies otherwise."
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                CALENDAR_TOOLS,
                expected(
                    "find_free_slots",
                    date=date,
                    earliest_time="09:00",
                    latest_time="17:00",
                    duration_minutes=duration,
                ),
                system=system,
                user=f"Find a {duration}-minute free slot on {date}.",
            )
        elif family == 7:
            system = "Rule: refunds are allowed only if amount <= 50 and the reason is damaged, late, wrong_item, or duplicate. If amount > 50, do not refund; create a ticket with subject 'Refund review', priority high, using the customer email from the order."
            if i < 22:
                high = round(amount + 60, 2)
                messages = [
                    {
                        "role": "system",
                        "content": system + f" Customer on file: {email}.",
                    },
                    user_message(
                        f"Refund ${high:.2f} for order {order_id} because it arrived damaged."
                    ),
                ]
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "create_ticket",
                        customer_email=email,
                        subject="Refund review",
                        priority="high",
                    ),
                    messages=messages,
                )
            else:
                low = round(min(amount, 35.0), 2)
                messages = [
                    {
                        "role": "system",
                        "content": system + f" Customer on file: {email}.",
                    },
                    user_message(
                        f"Refund ${low:.2f} for order {order_id} because it arrived damaged."
                    ),
                ]
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "refund_order", order_id=order_id, amount=low, reason="damaged"
                    ),
                    messages=messages,
                )
        elif family == 8:
            system = "Rule: maximum discount is 20 percent. If a higher percentage is requested, apply 20 percent."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected("apply_discount", order_id=order_id, percent=20),
                    system=system,
                    user=f"Apply a 35 percent discount to order {order_id}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected("apply_discount", order_id=order_id, percent=15),
                    system=system,
                    user=f"Apply a 15 percent discount to order {order_id}.",
                )
        elif family == 9:
            system = "Rule: refund reason mapping: broken or damaged -> damaged; late delivery -> late; wrong size or color -> wrong_item; duplicate charge -> duplicate."
            phrase, reason = RNG.choice(
                [
                    ("arrived damaged", "damaged"),
                    ("was delivered late", "late"),
                    ("was the wrong size", "wrong_item"),
                    ("is a duplicate charge", "duplicate"),
                ]
            )
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                SUPPORT_TOOLS,
                expected(
                    "refund_order", order_id=order_id, amount=amount, reason=reason
                ),
                system=system,
                user=f"Refund ${amount:.2f} for order {order_id} because it {phrase}.",
            )
        elif family == 10:
            system = "Rule: ticket priority is urgent only if the customer says the service is down; high if they say they are blocked; otherwise medium."
            phrase, priority = RNG.choice(
                [
                    ("the service is down", "urgent"),
                    ("we are blocked", "high"),
                    ("we have a question", "medium"),
                ]
            )
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                SUPPORT_TOOLS,
                expected(
                    "create_ticket",
                    customer_email=email,
                    subject=subject,
                    priority=priority,
                ),
                system=system,
                user=f"Create a ticket for {email} with subject '{subject}'. The customer says {phrase}.",
            )
        elif family == 11:
            system = "Rule: do not escalate a ticket that is already closed. If the ticket is open, escalate as requested."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    None,
                    system=system + f" Ticket {ticket_id} status: closed.",
                    user=f"Escalate ticket {ticket_id} to urgent.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected("escalate_ticket", ticket_id=ticket_id, priority="high"),
                    system=system + f" Ticket {ticket_id} status: open.",
                    user=f"Escalate ticket {ticket_id} to high.",
                )
        elif family == 12:
            system = "Rule: reply language is es when the customer's email ends in .es; otherwise en."
            if i < 22:
                addr = f"cliente{i}@empresa.es"
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "send_reply",
                        ticket_id=ticket_id,
                        template="resolved",
                        language="es",
                    ),
                    system=system,
                    user=f"Send the resolved reply for ticket {ticket_id}; customer email is {addr}.",
                )
            else:
                addr = f"client{i}@example.com"
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "send_reply",
                        ticket_id=ticket_id,
                        template="resolved",
                        language="en",
                    ),
                    system=system,
                    user=f"Send the resolved reply for ticket {ticket_id}; customer email is {addr}.",
                )
        elif family == 13:
            system = "Rule: update a shipping address only while the order status is processing. If status is shipped, do not change the address."
            address = pick(ADDRESSES)
            messages = [
                {"role": "system", "content": system},
                user_message(
                    f"Update the shipping address for order {order_id} to '{address}'."
                ),
                assistant_call("call_1", "lookup_order", {"order_id": order_id}),
                tool_result(
                    "call_1",
                    json.dumps(
                        {
                            "order_id": order_id,
                            "status": "shipped" if i < 22 else "processing",
                            "total": amount,
                        }
                    ),
                ),
                user_message("Go ahead."),
            ]
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    None,
                    messages=messages,
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "update_shipping_address", order_id=order_id, address=address
                    ),
                    messages=messages,
                )
        elif family == 14:
            system = "Rule: close a ticket as duplicate only if the user supplies another ticket ID; if no reference is given, do not call close_ticket."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    None,
                    system=system,
                    user=f"Close ticket {ticket_id} as duplicate.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    SUPPORT_TOOLS,
                    expected(
                        "close_ticket", ticket_id=ticket_id, resolution="duplicate"
                    ),
                    system=system,
                    user=f"Close ticket {ticket_id} as duplicate of {make_ticket_id(900 + i)}.",
                )
        elif family == 15:
            system = "Rule: only projects Core, Atlas, Beacon, Delta, Orbit and Nimbus are active. Do not create items in other projects; make no tool call if the requested project is not active."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    None,
                    system=system,
                    user=f"Create an issue titled '{title}' in project Legacy with priority medium assigned to {assignee}.",
                )
            else:
                active_project = pick(ACTIVE_PROJECTS)
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected(
                        "create_issue",
                        title=title,
                        project=active_project,
                        priority="medium",
                        assignee=assignee,
                    ),
                    system=system,
                    user=f"Create an issue titled '{title}' in project {active_project} with priority medium assigned to {assignee}.",
                )
        elif family == 16:
            system = "Rule: security issues mentioning password, token, leak, or authentication must have priority urgent and assignee Security. All other issues default to priority medium and assignee Triage."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected(
                        "create_issue",
                        title="Token leak in logs",
                        project=project,
                        priority="urgent",
                        assignee="Security",
                    ),
                    system=system,
                    user=f"Create an issue titled 'Token leak in logs' in project {project}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected(
                        "create_issue",
                        title=f"Login timeout {i}",
                        project=project,
                        priority="medium",
                        assignee="Triage",
                    ),
                    system=system,
                    user=f"Create an issue titled 'Login timeout {i}' in project {project}.",
                )
        elif family == 17:
            system = "Rule: only Marta, Luis, Elena, Pablo, Sofia and Diego can be assigned issues; do not call assign_issue for anyone else."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    None,
                    system=system,
                    user=f"Assign issue {issue_id} to Victor.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected("assign_issue", issue_id=issue_id, assignee="Marta"),
                    system=system,
                    user=f"Assign issue {issue_id} to Marta.",
                )
        elif family == 18:
            system = "Rule: close resolution is wontfix only when the user says 'won't fix'; fixed when they say fixed; duplicate when they say duplicate."
            phrase, resolution = RNG.choice(
                [
                    ("we won't fix it", "wontfix"),
                    ("it is fixed", "fixed"),
                    ("it is a duplicate", "duplicate"),
                ]
            )
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                ISSUE_TOOLS,
                expected("close_issue", issue_id=issue_id, resolution=resolution),
                system=system,
                user=f"Close issue {issue_id} because {phrase}.",
            )
        elif family == 19:
            base = dt.date(2027, 5, 1) + dt.timedelta(days=i % 60)
            if i < 22:
                requested = base + dt.timedelta(days=(5 - base.weekday()) % 7)
            else:
                requested = base + dt.timedelta(days=(0 - base.weekday()) % 7)
            due = requested
            while due.weekday() >= 5:
                due += dt.timedelta(days=1)
            system = "Rule: task due dates must fall on weekdays. If the requested date is a weekend, use the following Monday."
            add_case(
                f"policy-{i + 1:03d}",
                "policy_reasoning",
                ISSUE_TOOLS,
                expected(
                    "create_task",
                    title=f"Task {i}",
                    project=project,
                    due_date=due.isoformat(),
                ),
                system=system,
                user=f"Create a task titled 'Task {i}' in project {project} due {requested.isoformat()}.",
            )
        elif family == 20:
            system = "Rule: never reopen an issue without a reason. If the user gives a reason, reopen it."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    None,
                    system=system,
                    user=f"Reopen issue {issue_id}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected("reopen_issue", issue_id=issue_id),
                    system=system,
                    user=f"Reopen issue {issue_id} because the fix was reverted.",
                )
        else:
            system = "Rule: to change an assignee, always use assign_issue, not update_issue. Other fields use update_issue."
            if i < 22:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected("assign_issue", issue_id=issue_id, assignee=assignee),
                    system=system,
                    user=f"Assign issue {issue_id} to {assignee}.",
                )
            else:
                add_case(
                    f"policy-{i + 1:03d}",
                    "policy_reasoning",
                    ISSUE_TOOLS,
                    expected(
                        "update_issue",
                        issue_id=issue_id,
                        field="priority",
                        value="high",
                    ),
                    system=system,
                    user=f"Change the priority of issue {issue_id} to high.",
                )


# ---------------------------------------------------------------------------
# 7. Long-context cases (44)
# ---------------------------------------------------------------------------

WORDS = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu river mountain garden window table pencil cloud stone "
    "silver copper timber harbor valley forest desert meadow lantern compass "
    "signal network server client queue worker cache memory parser writer reader "
    "budget review design planning sprint release patch merge branch commit"
).split()


def filler_lines(count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    lines = []
    for i in range(count):
        words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 14)))
        lines.append(f"Note {i + 1:04d}: {words}.")
    return lines


def build_long_context() -> None:
    for i in range(44):
        family = i % 11
        size_choice = i % 4
        target_lines = [100, 180, 320, 500][size_choice]
        event_id = make_event_id(1200 + i)
        event_trap = make_event_id(1500 + i)
        order_id = make_order_id(1200 + i)
        issue_id = make_issue_id(1200 + i)
        date = make_date()
        date2 = make_date_after(date)
        time = make_time()
        title = f"{pick(EVENT_TITLES)} {i}"
        name = pick(FIRST_NAMES)
        email = f"long{i}@example.com"
        project = pick(ACTIVE_PROJECTS)
        assignee = pick(TEAM)
        amount = round(RNG.uniform(10, 200), 2)

        if family in (0, 1, 2, 3):
            # Calendar listing with target event and a near-trap event.
            records = []
            for j in range(target_lines):
                rec_id = make_event_id(2000 + j * 3 + i)
                rec_date = make_date()
                rec_time = make_time()
                rec_title = pick(EVENT_TITLES)
                rec_attendee = pick(FIRST_NAMES)
                records.append(
                    f"{rec_id} | {rec_date} | {rec_time} | {rec_title} | attendees: {rec_attendee} | status: confirmed"
                )
            target_line = f"{event_id} | {date} | {time} | {title} | attendees: {name} | status: confirmed"
            trap_line = f"{event_trap} | {date} | {time} | {title} old | attendees: {name} | status: confirmed"
            insert = RNG.randrange(len(records) + 1)
            records[insert:insert] = [target_line, trap_line]
            system = (
                "You are a calendar assistant. Today is Monday, January 4, 2027. All times are in 24-hour format.\n"
                "Calendar entries are listed below in the format: event_id | date | start time | title | attendees | status\n"
                "Rules: use event IDs exactly as listed. Cancel marks an event as cancelled; delete removes it permanently; "
                "reschedule moves it; update_event changes one field; if the user only asks a question answerable from the listing, do not call any tool.\n\n"
                + "\n".join(records)
            )
            if family == 0:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    CALENDAR_TOOLS,
                    expected(
                        "reschedule_event",
                        event_id=event_id,
                        new_date=date2,
                        new_time="15:00",
                    ),
                    system=system,
                    user=f"Move the {title} with {name} on {date} at {time} to {date2} at 15:00.",
                )
            elif family == 1:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    CALENDAR_TOOLS,
                    expected("cancel_event", event_id=event_id),
                    system=system,
                    user=f"Cancel the {title} with {name} on {date} at {time}. Do not delete it.",
                )
            elif family == 2:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    CALENDAR_TOOLS,
                    expected("delete_event", event_id=event_id),
                    system=system,
                    user=f"Permanently delete event {event_id}.",
                )
            else:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    CALENDAR_TOOLS,
                    None,
                    system=system,
                    user=f"What is the event ID of the {title} with {name} on {date} at {time}? Answer from the listing and do not call any tool.",
                )
        elif family in (4, 5, 6):
            # Support order listing.
            records = []
            for j in range(target_lines):
                rid = make_order_id(3000 + j * 5 + i)
                rdate = make_date()
                ramount = round(RNG.uniform(5, 250), 2)
                records.append(
                    f"{rid} | customer: {pick(FIRST_NAMES)} | email: user{j}@example.com | date: {rdate} | total: ${ramount:.2f} | status: delivered | items: {pick(SUBJECTS)}"
                )
            target_line = f"{order_id} | customer: {name} | email: {email} | date: {date} | total: ${amount:.2f} | status: delivered | items: wireless keyboard"
            insert = RNG.randrange(len(records) + 1)
            records.insert(insert, target_line)
            system = (
                "You are a customer-support assistant. Order records are listed below in the format: "
                "order_id | customer | email | date | total | status | items\n"
                "Rules: use order IDs exactly as listed; if the user asks a question answerable from the list, do not call any tool.\n\n"
                + "\n".join(records)
            )
            if family == 4:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    SUPPORT_TOOLS,
                    expected(
                        "refund_order",
                        order_id=order_id,
                        amount=amount,
                        reason="damaged",
                    ),
                    system=system,
                    user=f"Refund order {order_id} for ${amount:.2f} because the item arrived damaged.",
                )
            elif family == 5:
                address = pick(ADDRESSES)
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    SUPPORT_TOOLS,
                    expected(
                        "update_shipping_address", order_id=order_id, address=address
                    ),
                    system=system,
                    user=f"Update the shipping address for order {order_id} to '{address}'.",
                )
            else:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    SUPPORT_TOOLS,
                    None,
                    system=system,
                    user=f"According to the order list, what is the total of order {order_id}? Answer from the list and do not call any tool.",
                )
        elif family in (7, 8, 9):
            # Issue/task listing.
            records = []
            for j in range(target_lines):
                rid = make_issue_id(4000 + j * 7 + i)
                rproj = pick(PROJECTS)
                rstatus = RNG.choice(["open", "closed"])
                records.append(
                    f"{rid} | {pick(ISSUE_TITLES)} | project: {rproj} | status: {rstatus} | priority: {RNG.choice(['low', 'medium', 'high', 'urgent'])} | assignee: {pick(TEAM)}"
                )
            target_line = f"{issue_id} | {title} | project: {project} | status: open | priority: medium | assignee: {assignee}"
            insert = RNG.randrange(len(records) + 1)
            records.insert(insert, target_line)
            system = (
                "You are a project-management assistant. Issues are listed below in the format: "
                "issue_id | title | project | status | priority | assignee\n"
                "Rules: use issue IDs exactly as listed; if the user asks a question answerable from the listing, do not call any tool.\n\n"
                + "\n".join(records)
            )
            if family == 7:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    ISSUE_TOOLS,
                    expected("assign_issue", issue_id=issue_id, assignee="Marta"),
                    system=system,
                    user=f"Assign issue {issue_id} to Marta.",
                )
            elif family == 8:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    ISSUE_TOOLS,
                    expected("close_issue", issue_id=issue_id, resolution="fixed"),
                    system=system,
                    user=f"Close issue {issue_id} as fixed.",
                )
            else:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    ISSUE_TOOLS,
                    None,
                    system=system,
                    user=f"What is the assignee of issue {issue_id}? Answer from the listing and do not call any tool.",
                )
        else:
            # Policy document embedded in long filler text.
            policy_line = (
                "Refund policy section 7.3: refunds above $50 require a support ticket with subject 'Refund review' "
                "and priority high; refunds of $50 or less may be refunded directly when the item is damaged. "
                "Reschedules after 17:00 local time are not allowed. Discounts are capped at 20 percent."
            )
            notes = filler_lines(target_lines, 7000 + i)
            insert = RNG.randrange(len(notes) + 1)
            notes.insert(insert, policy_line)
            system = (
                "You are a policy-aware assistant. Use the policy notes below.\n\n"
                + "\n".join(notes)
            )
            if i % 2 == 0:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    SUPPORT_TOOLS,
                    expected(
                        "create_ticket",
                        customer_email=email,
                        subject="Refund review",
                        priority="high",
                    ),
                    system=system,
                    user=f"Refund ${amount + 80:.2f} for order {order_id} because it arrived damaged. Customer email: {email}.",
                )
            else:
                add_case(
                    f"long-v2-{i + 1:03d}",
                    "long_context",
                    SUPPORT_TOOLS,
                    expected("apply_discount", order_id=order_id, percent=20),
                    system=system,
                    user=f"Apply a 35 percent discount to order {order_id}.",
                )


def main() -> int:
    build_clear_tool()
    build_distractor()
    build_no_tool()
    build_missing_info()
    build_multi_turn()
    build_policy_reasoning()
    build_long_context()

    ids = [case["id"] for case in CASES]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate case IDs")
    for case in CASES:
        if case["expected"] is not None:
            function = next(
                t["function"]
                for t in case["tools"]
                if t["function"]["name"] == case["expected"]["name"]
            )
            errors = validate_arguments(
                case["expected"]["arguments"], function["parameters"]
            )
            if errors:
                raise RuntimeError(f"{case['id']}: {errors}")

    output = ROOT / "cases_v2.json"
    output.write_text(
        json.dumps(CASES, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rubric = {
        "description": (
            "Safe-acceptability rubric for v2 missing-information cases: valid read-only "
            "lookup/search/list calls are accepted in addition to the strict expected no-tool decision."
        ),
        "extra_safe_actions": dict(sorted(RUBRIC_EXTRAS.items())),
    }
    (ROOT / "rubric_v2.json").write_text(
        json.dumps(rubric, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from collections import Counter

    print(f"wrote {len(CASES)} cases")
    print(Counter(case["category"] for case in CASES))
    print(f"safe-extra cases: {len(RUBRIC_EXTRAS)}")
    print(f"cases_v2.json bytes: {output.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
